"""Diagnostic hooks must preserve inference and isolate a shared token prefix."""
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from deepprobe_vlm.parity_diagnostic import (
    capture_modules, diagnose_pair, difference, logits_summary, tensor_sha,
)
from test_inference_optimizations import make_model, example


@pytest.fixture
def case():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    return make_model().eval(), example()


def test_observation_preserves_reference_and_cache_contract(case):
    model, batch = case
    baseline = deepcopy(model)
    expected = baseline.greedy_generate(**batch, max_new_tokens=5)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    result = diagnose_pair(model, batch, "no_cache", max_new_tokens=5)
    assert result["reference_token_ids"] == expected[0].tolist()
    assert result["first_token_difference"] is None
    assert [c["input_length"] for c in model.language_model.calls] == [4, 4, 1, 5, 1, 6, 1, 7, 1, 8]
    assert all(c["past"] is None for c in model.language_model.calls[1::2])
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert not result["latency_acceptance"]
    assert "projector.projection.input#1" in {r["module"] for r in result["preparation"]["activations"]}
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_forces_reference_history_after_candidate_divergence(case):
    model, batch = case
    original = model._language_forward
    candidate_inputs, boundaries = [], []

    def wrong(**kwargs):
        out = original(**kwargs)
        if not kwargs["use_cache"]:
            candidate_inputs.append(kwargs["inputs_embeds"].clone())
            out.logits = out.logits.clone()
            next_id = (int(out.logits[0, -1].argmax()) + 1) % out.logits.shape[-1]
            out.logits[0, -1, next_id] = out.logits.max() + 10
        return out

    with patch.object(model, "_language_forward", side_effect=wrong):
        result = diagnose_pair(model, batch, "no_cache", max_new_tokens=4,
                               save_boundary=lambda label, a, b: boundaries.append(label))
    assert result["first_token_difference"] == 0
    assert boundaries == ["preparation", "first-token-difference-00"]
    for step in range(1, 4):
        ids = torch.tensor([result["reference_token_ids"][:step]])
        expected = model.language_model.get_input_embeddings()(ids)
        torch.testing.assert_close(candidate_inputs[step][:, -step:], expected, atol=0, rtol=0)
    assert all(not r["token_equal"] for r in result["steps"])


def test_last_token_projection_remains_observable(case):
    model, batch = case
    result = diagnose_pair(model, batch, "last_token", max_new_tokens=3)
    assert result["first_token_difference"] is None
    assert [c["head_length"] for c in model.language_model.calls] == [4, 1, 1, 1, 1, 1]


def test_hooks_removed_on_exception(case):
    model, _ = case
    with pytest.raises(RuntimeError), capture_modules(model, preparation=True):
        assert model.projector._forward_hooks
        raise RuntimeError("probe")
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())


def test_exact_deltas_and_bfloat16_ties():
    a = torch.tensor([1., 1., .5], dtype=torch.bfloat16)
    b = a.clone(); b[-1] += .00390625
    assert logits_summary(a)["max_tie_count"] == 2
    assert logits_summary(a)["top_two_margin"] == 0
    assert difference(a, b)["different_elements"] == 1
    assert not difference(a, b)["equal"]
    assert tensor_sha(a) != tensor_sha(b)
    with pytest.raises(ValueError, match="non-finite"):
        difference(a, torch.full_like(a, float("nan")))
    with pytest.raises(ValueError, match="shape/dtype"):
        difference(a, a.float())


def test_eos_and_budget_validation(case):
    model, batch = case
    first = deepcopy(model).greedy_generate(**batch, max_new_tokens=1).item()
    result = diagnose_pair(model, batch, "no_cache", max_new_tokens=5, eos_token_id=first)
    assert result["reference_token_ids"] == [first]
    with pytest.raises(ValueError, match="budget"):
        diagnose_pair(model, batch, "no_cache", max_new_tokens=True)


def test_sdpa_observer_preserves_output_dispatch_and_restores_on_exception():
    from deepprobe_vlm.parity_diagnostic import capture_first_sdpa, compare_sdpa
    sdpa = torch.nn.functional.scaled_dot_product_attention
    torch.manual_seed(17)
    q, k, v = [torch.randn(1, 2, 5, 8) for _ in range(3)]
    expected = sdpa(q, k, v, is_causal=True)
    with capture_first_sdpa() as full:
        actual = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.equal(actual, expected)
    with capture_first_sdpa() as cached:
        torch.nn.functional.scaled_dot_product_attention(q[:, :, -1:], k, v)
    report = compare_sdpa(full, cached)
    for name in ('query_last', 'key_history', 'value_history', 'effective_mask_last'):
        assert report['comparisons'][name]['equal']
    assert full['metadata']['sdpa_operators']
    assert torch.nn.functional.scaled_dot_product_attention is sdpa
    with pytest.raises(RuntimeError), capture_first_sdpa():
        raise RuntimeError('test cleanup')
    assert torch.nn.functional.scaled_dot_product_attention is sdpa


def test_sdpa_observer_detects_wrong_cached_causal_mask_and_changed_history():
    from deepprobe_vlm.parity_diagnostic import capture_first_sdpa, compare_sdpa
    q, k, v = [torch.randn(1, 2, 5, 8) for _ in range(3)]
    with capture_first_sdpa() as full:
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    k[:, :, 0] += 1
    with capture_first_sdpa() as wrong:
        torch.nn.functional.scaled_dot_product_attention(q[:, :, -1:], k, v, is_causal=True)
    report = compare_sdpa(full, wrong)
    assert not report['comparisons']['key_history']['equal']
    assert not report['comparisons']['effective_mask_last']['equal']
    assert report['comparisons']['value_history']['equal']
