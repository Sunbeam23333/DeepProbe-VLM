"""No-cache recomputation must retain causality and never reuse earlier inputs."""
import torch
import pytest
from deepprobe_vlm.modeling import _ReferencePartitionedRecompute


def test_partitioned_attention_preserves_causal_semantics_and_reference_segments():
    torch.manual_seed(17)
    q, k, v = [torch.randn(1, 2, 7, 8) for _ in range(3)]
    sdpa = torch.nn.functional.scaled_dot_product_attention
    full = sdpa(q, k, v, is_causal=True)
    with _ReferencePartitionedRecompute(4, 7):
        actual = sdpa(q, k, v, is_causal=True)
    torch.testing.assert_close(actual, full, rtol=1e-6, atol=1e-6)
    for pos in range(4, 7):
        expected = sdpa(q[:, :, pos:pos+1].contiguous(), k[:, :, :pos+1].contiguous(),
                        v[:, :, :pos+1].contiguous())
        assert torch.equal(actual[:, :, pos:pos+1], expected)
    changed = v.clone(); changed[:, :, 0] += 1
    with _ReferencePartitionedRecompute(4, 7):
        rerun = sdpa(q, k, changed, is_causal=True)
    assert not torch.equal(rerun, actual)  # historical V is recomputed, not cached
    assert sdpa is torch.nn.functional.scaled_dot_product_attention


def test_future_tokens_cannot_change_earlier_outputs():
    torch.manual_seed(18)
    q, k, v = [torch.randn(1, 2, 7, 8) for _ in range(3)]
    with _ReferencePartitionedRecompute(4, 7):
        before = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    k[:, :, 6] *= 100; v[:, :, 6] *= 100
    with _ReferencePartitionedRecompute(4, 7):
        after = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.equal(before[:, :, :6], after[:, :, :6])


def test_linear_single_position_matches_independent_projection():
    torch.manual_seed(19)
    value=torch.randn(1, 7, 37, dtype=torch.bfloat16)
    weight=torch.randn(23, 37, dtype=torch.bfloat16)
    bias=torch.randn(23, dtype=torch.bfloat16)
    with _ReferencePartitionedRecompute(4, 7):
        actual=torch.nn.functional.linear(value, weight, bias)
    for i in range(4, 7):
        assert torch.equal(actual[:, i:i+1], torch.nn.functional.linear(value[:, i:i+1], weight, bias))


def test_unsupported_attention_fails_without_leaking_mode():
    q=torch.randn(1, 2, 7, 8)
    with pytest.raises(ValueError, match='unmasked causal'), _ReferencePartitionedRecompute(4, 7):
        torch.nn.functional.scaled_dot_product_attention(q,q,q)
    assert torch.nn.functional.scaled_dot_product_attention(q,q,q).shape==q.shape


def test_rms_mean_uses_independent_decoded_rows_and_keeps_other_axes():
    torch.manual_seed(20)
    value = torch.randn(1, 7, 2048, dtype=torch.bfloat16).float().square()
    for reduction in (lambda x: x.mean(-1, keepdim=True),
                      lambda x: torch.mean(x, dim=2, keepdim=True)):
        with _ReferencePartitionedRecompute(4, 7):
            actual = reduction(value)
        for pos in range(4, 7):
            assert torch.equal(actual[:, pos:pos+1], reduction(value[:, pos:pos+1]))
        torch.testing.assert_close(actual, reduction(value), rtol=1e-6, atol=1e-6)
    with _ReferencePartitionedRecompute(4, 7):
        other_axis = value.mean(1)
    assert torch.equal(other_axis, value.mean(1))


def test_real_cuda_rms_boundary_regression():
    import os
    if os.environ.get('DEEPPROBE_TEST_TRITON_POOL') != '1':
        pytest.skip('requires allocated GPU job and frozen real RMS boundary')
    from safetensors.torch import load_file
    data = load_file(os.environ['DEEPPROBE_NORM_FIXTURE'])
    whole, weight = data['candidate_full_input'].cuda(), data['weight'].cuda()
    def norm(x):
        var=x.float().pow(2).mean(-1,keepdim=True)
        return weight*(x.float()*torch.rsqrt(var+1e-6)).to(x.dtype)
    with torch.inference_mode():
        old = norm(whole)[:, -1:]
        assert torch.equal(old.cpu(), data['candidate_output'])
        assert not torch.equal(old.cpu(), data['reference_output'])
        with _ReferencePartitionedRecompute(whole.shape[1]-4, whole.shape[1]):
            fixed = norm(whole)[:, -1:]
        assert torch.equal(fixed.cpu(), data['reference_output'])
