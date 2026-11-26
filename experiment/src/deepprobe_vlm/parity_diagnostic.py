"""Paired, teacher-forced inference diagnostics, never a latency acceptance.

Both paths consume the same reference token history. Forward hooks observe
outputs without replacing them; only the final token of language activations
is compared (prefill/full-prefix and incremental decode have different shapes).
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import hashlib
from unittest.mock import patch

import torch


MODES = {
    "reference": dict(use_cache=True, last_token_logits=False, pool_backend="reference"),
    "no_cache": dict(use_cache=False, last_token_logits=False, pool_backend="reference"),
    "last_token": dict(use_cache=True, last_token_logits=True, pool_backend="reference"),
    "triton_pool": dict(use_cache=True, last_token_logits=False, pool_backend="triton"),
    "both": dict(use_cache=True, last_token_logits=True, pool_backend="triton"),
}


def tensor_sha(value):
    value = value.detach().cpu().contiguous()
    header = f"{value.dtype}:{tuple(value.shape)}:".encode()
    return hashlib.sha256(header + value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def difference(reference, candidate):
    """Exact equality plus descriptive errors; no tolerance-based pass/fail."""
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise ValueError("paired activation shape/dtype mismatch")
    a, b = reference.float(), candidate.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("non-finite paired activation")
    error = (a - b).abs()
    return {"shape": list(reference.shape), "dtype": str(reference.dtype),
            "equal": torch.equal(reference, candidate),
            "different_elements": int(torch.count_nonzero(reference != candidate)),
            "max_abs": float(error.max()) if error.numel() else 0.0,
            "mean_abs": float(error.mean()) if error.numel() else 0.0,
            "reference_sha256": tensor_sha(reference), "candidate_sha256": tensor_sha(candidate)}


def logits_summary(value):
    value = value.reshape(-1).float()
    if value.numel() < 2 or not torch.isfinite(value).all():
        raise ValueError("finite vocabulary logits required")
    top = torch.topk(value, min(5, value.numel()))
    return {"argmax": int(value.argmax()), "top_ids": top.indices.tolist(),
            "top_logits": top.values.tolist(), "top_two_margin": float(top.values[0] - top.values[1]),
            "max_tie_count": int(torch.count_nonzero(value == value.max()))}


@contextmanager
def capture_modules(model, *, preparation):
    """CPU snapshots indexed by invocation, including every recurrent depth."""
    snapshots, handles, counts = {}, [], defaultdict(int)

    def hook(name):
        def capture(_module, _args, output):
            if hasattr(output, "last_hidden_state"):
                output = output.last_hidden_state
            elif isinstance(output, tuple):
                output = output[0]
            if not isinstance(output, torch.Tensor):
                return
            counts[name] += 1
            # All language hooks below expose [batch, sequence, channels].
            selected = output if preparation else output[:, -1:]
            snapshots[f"{name}#{counts[name]}"] = selected.detach().cpu().clone()
        return capture

    for name, module in model.named_modules():
        if preparation:
            selected = name in {"vision_model", "projector.gate", "projector.projection", "projector"}
        else:
            selected = name.startswith("language_model.") and (
                name.endswith(("q_proj", "k_proj", "v_proj", "o_proj", "input_layernorm",
                               "input_layernorm_2", "post_attention_layernorm",
                               "post_attention_layernorm_2", "mlp", "norm", "lm_head"))
                or ".layers." in name and name.rsplit(".", 1)[-1].isdigit())
        if selected:
            handles.append(module.register_forward_hook(hook(name)))
        if (preparation and name == "projector.projection") or (
                not preparation and name.startswith("language_model.") and name.endswith("o_proj")):
            # Observe the BF16 pooled values before the projection can amplify
            # them. This separates pooling arithmetic from GEMM differences.
            # For attention this separates SDPA output differences from the
            # final attention projection's own sequence-shape-dependent GEMM.
            capture = hook(name + ".input")
            def capture_input(module, args, capture=capture):
                capture(module, args, args[0])
            handles.append(module.register_forward_pre_hook(capture_input))
    try:
        yield snapshots
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def capture_first_sdpa(*, enabled=True):
    """Observe actual post-RoPE/cache SDPA tensors without changing dispatch.

    Diagnostic-only, single-thread runner. Capture the first call (layer 0,
    recurrence 0), including complete K/V history. Profile CPU operator names
    around that call to identify the selected SDPA backend, not its latency.
    """
    observation = {}
    if not enabled:
        yield observation
        return
    original = torch.nn.functional.scaled_dot_product_attention

    def observe(query, key, value, attn_mask=None, dropout_p=0.0,
                is_causal=False, *, scale=None, enable_gqa=False):
        if observation:
            return original(query, key, value, attn_mask, dropout_p, is_causal,
                            scale=scale, enable_gqa=enable_gqa)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            output = original(query, key, value, attn_mask, dropout_p, is_causal,
                              scale=scale, enable_gqa=enable_gqa)
        # SDPA uses an upper-left causal mask. Compare the exact final query's
        # effective additive mask, even when one path supplies no mask at all.
        shape = (*query.shape[:-2], 1, key.shape[-2])
        mask = torch.zeros(shape, dtype=torch.float64, device=query.device)
        if attn_mask is not None:
            selected = attn_mask if attn_mask.shape[-2] == 1 else attn_mask[..., -1:, :]
            if selected.dtype == torch.bool:
                mask = mask.masked_fill(~selected, float('-inf'))
            else:
                mask = mask + selected.double()
        if is_causal:
            allowed = torch.arange(key.shape[-2], device=query.device) <= query.shape[-2] - 1
            mask = mask.masked_fill(~allowed, float('-inf'))
        tensors = dict(query_last=query[..., -1:, :], key_history=key,
                       value_history=value, output_last=output[..., -1:, :],
                       effective_mask_last=mask)
        observation['tensors'] = {k: v.detach().cpu().clone() for k, v in tensors.items()}
        observation['metadata'] = {
            'query_shape': list(query.shape), 'key_shape': list(key.shape),
            'query_stride': list(query.stride()), 'key_stride': list(key.stride()),
            'value_stride': list(value.stride()), 'is_causal': bool(is_causal),
            'dropout_p': dropout_p, 'scale': scale, 'enable_gqa': enable_gqa,
            'mask_shape': None if attn_mask is None else list(attn_mask.shape),
            'mask_dtype': None if attn_mask is None else str(attn_mask.dtype),
            'sdpa_operators': sorted({e.key for e in prof.key_averages()
                                     if 'attention' in e.key}),
        }
        return output

    with patch.object(torch.nn.functional, 'scaled_dot_product_attention', observe):
        yield observation


def compare_sdpa(reference, candidate):
    if not reference or not candidate:
        raise RuntimeError('expected native SDPA call was not observed')
    rows = {}
    for key, value in reference['tensors'].items():
        other = candidate['tensors'][key]
        if key == 'effective_mask_last':
            # Additive masks may legitimately contain infinities.
            rows[key] = {'equal': torch.equal(value, other), 'shape': list(value.shape),
                         'reference_sha256': tensor_sha(value), 'candidate_sha256': tensor_sha(other)}
        else:
            rows[key] = difference(value, other)
    return {'reference': reference['metadata'], 'candidate': candidate['metadata'],
            'comparisons': rows, 'scope': 'layer0_recurrence0_first_decode'}


def compare_activations(reference, candidate):
    if list(reference) != list(candidate):
        raise ValueError("paired module invocation order differs")
    rows = [{"module": name, **difference(value, candidate[name])} for name, value in reference.items()]
    return {"first_unequal_module": next((r["module"] for r in rows if not r["equal"]), None),
            "activations": rows}


@torch.inference_mode()
def diagnose_pair(model, batch, mode, *, max_new_tokens=16, eos_token_id=None,
                  save_boundary=None, observe_attention=False):
    """Diagnose one fixed input; return exact token comparisons on shared history.

    This is not a new free-running benchmark. After a mismatch the candidate
    still receives the reference token, so later errors are not confused with
    the effects of a different prefix. Optional boundary callback receives
    lossless CPU tensors for preparation and the first differing token.
    """
    if mode not in MODES or mode == "reference":
        raise ValueError("unknown diagnostic candidate")
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError("positive token budget required")
    if batch["input_ids"].shape[0] != 1 or not torch.all(batch["attention_mask"] == 1):
        raise ValueError("one unpadded example required")
    if batch["input_ids"].shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("diagnostic exceeds context limit")
    model.eval()
    candidate = MODES[mode]
    if candidate["last_token_logits"]:
        model._require_last_token_logits_support()
    inputs = {k: batch[k] for k in ("input_ids", "visual_mask", "pixel_values")}
    with capture_modules(model, preparation=True) as prep_ref:
        reference_embeds = model.prepare_embeddings(**inputs)
    with capture_modules(model, preparation=True) as prep_candidate:
        candidate_embeds = model.prepare_embeddings(**inputs, pool_backend=candidate["pool_backend"])
    prep_ref["inputs_embeds"] = reference_embeds.cpu().clone()
    prep_candidate["inputs_embeds"] = candidate_embeds.cpu().clone()
    preparation = compare_activations(prep_ref, prep_candidate)
    if save_boundary:
        save_boundary("preparation", prep_ref, prep_candidate)
    del prep_ref, prep_candidate
    reference_current, candidate_current = reference_embeds, candidate_embeds
    reference_past = candidate_past = None
    mask = batch["attention_mask"]
    rows, reference_ids, first = [], [], None
    for step in range(max_new_tokens):
        attention_enabled = observe_attention and mode == 'no_cache' and step == 1
        with capture_modules(model, preparation=False) as ref_trace, \
                capture_first_sdpa(enabled=attention_enabled) as ref_attention:
            ref = model._language_forward(inputs_embeds=reference_current, attention_mask=mask,
                                          use_cache=True, past_key_values=reference_past)
        with capture_modules(model, preparation=False) as candidate_trace, \
                capture_first_sdpa(enabled=attention_enabled) as other_attention:
            other = model._language_forward(inputs_embeds=candidate_current, attention_mask=mask,
                                            use_cache=candidate["use_cache"], past_key_values=candidate_past,
                                            last_token_logits=candidate["last_token_logits"],
                                            no_cache_prompt_length=None if candidate["use_cache"] else reference_embeds.shape[1])
        ref_trace["logits"] = ref.logits[:, -1:].cpu().clone()
        candidate_trace["logits"] = other.logits[:, -1:].cpu().clone()
        ref_info, other_info = logits_summary(ref_trace["logits"]), logits_summary(candidate_trace["logits"])
        token_equal = ref_info["argmax"] == other_info["argmax"]
        rows.append({"step": step, "reference_prefix_token_ids": list(reference_ids),
                     "token_equal": token_equal, "reference": ref_info, "candidate": other_info,
                     **compare_activations(ref_trace, candidate_trace)})
        if attention_enabled:
            rows[-1]['sdpa_boundary'] = compare_sdpa(ref_attention, other_attention)
            if save_boundary:
                save_boundary('sdpa-first-decode', ref_attention['tensors'], other_attention['tensors'])
        if not token_equal and first is None:
            first = step
            if save_boundary:
                save_boundary(f"first-token-difference-{step:02d}", ref_trace, candidate_trace)
        token = ref.logits[:, -1].argmax(-1, keepdim=True)
        reference_ids.append(ref_info["argmax"])
        if eos_token_id is not None and reference_ids[-1] == eos_token_id:
            break
        reference_past = ref.past_key_values
        candidate_past = other.past_key_values if candidate["use_cache"] else None
        if reference_past is None or candidate["use_cache"] and candidate_past is None:
            raise RuntimeError("native cache missing")
        if step + 1 == max_new_tokens:
            break
        embedding = model.language_model.get_input_embeddings()(token)
        reference_current = embedding
        if candidate["use_cache"]:
            candidate_current = embedding
        else:
            candidate_embeds = torch.cat((candidate_embeds, embedding), dim=1)
            candidate_current = candidate_embeds
        mask = torch.cat((mask, mask.new_ones((1, 1))), dim=1)
    return {"status": "PAIRED_DIAGNOSTIC_COMPLETE", "mode": mode, "teacher_forced": True,
            "latency_acceptance": False, "root_cause_proven": False,
            "reference_token_ids": reference_ids, "first_token_difference": first,
            "preparation": preparation, "steps": rows}
