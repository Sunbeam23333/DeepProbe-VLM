"""Native recurrent LM with bounded SigLIP visual prefix and final-loop SFT.

The backbone performs its own shared-weight recurrence. This wrapper never
approximates recurrence with repeated whole-language-model forward calls.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from contextlib import nullcontext
import inspect
import json
import math
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F


OURO_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"
SIGLIP_REVISION = "9fdffc58afc957d1a03a25b10dba0329ab15c2a3"


# Preserve callable identity even when diagnostic observers wrap F.sdpa.
_NATIVE_SDPA = F.scaled_dot_product_attention
_NATIVE_LINEAR = F.linear


class _ReferencePartitionedRecompute(torch.overrides.TorchFunctionMode):
    """Recompute every prefix without KV reuse, preserving decode partitions.

    BF16 cuDNN full-query and one-query attention differ in rounding. Linear
    dispatch and FP32 RMSNorm reductions also depend on row count. Keep the original prompt together,
    then compute each generated position with the reference's single-row
    kernels. The scope is thread-local; no global function patch or KV cache
    is installed. This intentionally changes the uncached algorithm and cost.
    """
    def __init__(self, prompt_length, sequence_length):
        self.prompt_length = prompt_length
        self.sequence_length = sequence_length

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if func in (torch.mean, torch.Tensor.mean):
            value = args[0]
            dimension = kwargs.get("dim", args[1] if len(args) > 1 else None)
            if (value.ndim == 3 and value.shape[1] == self.sequence_length
                    and dimension in (-1, 2, (-1,), (2,))):
                # RMSNorm's FP32 reduction also selects a different CUDA
                # accumulation tree for one row versus many rows. Preserve
                # that reference partition before BF16 normalization rounds.
                chunks = [value[:, :self.prompt_length]] + [
                    value[:, i:i+1] for i in range(self.prompt_length, self.sequence_length)]
                return torch.cat([func(chunk, *args[1:], **kwargs) for chunk in chunks], dim=1)
        if func is _NATIVE_LINEAR:
            value = args[0]
            if value.ndim == 3 and value.shape[1] == self.sequence_length:
                chunks = [value[:, :self.prompt_length]] + [
                    value[:, i:i+1] for i in range(self.prompt_length, self.sequence_length)]
                return torch.cat([func(chunk, *args[1:], **kwargs) for chunk in chunks], dim=1)
        if func is _NATIVE_SDPA:
            query, key, value = args[:3]
            options = dict(kwargs)
            for name, val in zip(('attn_mask', 'dropout_p', 'is_causal'), args[3:]):
                options[name] = val
            if query.shape[-2] != self.sequence_length or key.shape[-2] != self.sequence_length:
                raise ValueError('partitioned recompute requires complete square attention')
            if options.get('attn_mask') is not None or options.get('dropout_p', 0.0) != 0.0 or not options.get('is_causal', False):
                raise ValueError('partitioned recompute requires unmasked causal inference')
            def prefill_layout(t):
                return t[..., :self.prompt_length, :].transpose(1, 2).clone(
                    memory_format=torch.contiguous_format).transpose(1, 2)
            parts = [func(prefill_layout(query), prefill_layout(key), prefill_layout(value), **options)]
            options['is_causal'] = False
            for i in range(self.prompt_length, self.sequence_length):
                parts.append(func(query[..., i:i+1, :].contiguous(),
                                  key[..., :i+1, :].contiguous(),
                                  value[..., :i+1, :].contiguous(), **options))
            return torch.cat(parts, dim=-2)
        return func(*args, **kwargs)


@dataclass
class DeepProbeConfig:
    language_model: str = "ByteDance/Ouro-1.4B"
    language_revision: str = OURO_REVISION
    language_backend: str = "ouro"
    vision_model: str = "google/siglip-so400m-patch14-384"
    vision_revision: str = SIGLIP_REVISION
    num_loops: int = 4
    num_frames: int = 8
    pool_grid: int = 4
    freeze_vision: bool = True
    max_text_tokens: int = 512
    attn_implementation: str = "sdpa"

    def __post_init__(self):
        if self.language_backend not in {"ouro", "causal_lm"}:
            raise ValueError("language_backend must be ouro or causal_lm")
        for key in ("num_loops", "num_frames", "pool_grid", "max_text_tokens"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.language_backend == "causal_lm" and self.num_loops != 1:
            raise ValueError("Ordinary causal_lm comparison must use num_loops=1")
        if self.num_frames > 64 or self.pool_grid > 16:
            raise ValueError("Safety bound: num_frames <=64 and pool_grid <=16")
        if not isinstance(self.freeze_vision, bool):
            raise ValueError("freeze_vision must be Boolean")
        for key in ("language_revision", "vision_revision"):
            if not re.fullmatch(r"[0-9a-f]{40}", getattr(self, key)):
                raise ValueError(f"{key} must be an immutable 40-character commit SHA")

    @classmethod
    def from_dict(cls, value):
        value = value.get("model", value)
        unknown = set(value) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown model settings: {sorted(unknown)}")
        return cls(**value)

    @property
    def num_visual_tokens(self):
        return self.num_frames * self.pool_grid ** 2


def _adaptive_bin_weights(side: int, grid: int, reference: torch.Tensor) -> torch.Tensor:
    """Rows encode adaptive-pooling bins, including overlap at uneven edges."""
    bins = reference.new_zeros((grid, side))
    for index in range(grid):
        start = index * side // grid
        end = ((index + 1) * side + grid - 1) // grid
        bins[index, start:end] = 1.0 / (end - start)
    return bins


def _pool_with_bin_weights(values: torch.Tensor, bins: torch.Tensor) -> torch.Tensor:
    """Separable FP32 pooling with deterministic matmul backward."""
    # Matmul is autocast-eligible; the former adaptive_avg_pool2d path pooled
    # FP32 values under BF16 training autocast.
    with torch.autocast(device_type=values.device.type, enabled=False):
        return torch.matmul(torch.matmul(bins, values), bins.T)


class SpatialPoolProjector(nn.Module):
    """Learned positive within-bin weights; output retains spatial bin order."""
    def __init__(self, vision_dim, language_dim, grid):
        super().__init__()
        self.grid = grid
        self.gate = nn.Linear(vision_dim, 1)
        self.projection = nn.Sequential(nn.Linear(vision_dim, language_dim), nn.GELU(),
                                        nn.Linear(language_dim, language_dim))

    def forward(self, states, *, backend="reference"):
        if backend not in {"reference", "triton"}:
            raise ValueError("pool backend must be reference or triton")
        if backend == "triton" and (self.training or torch.is_grad_enabled()):
            raise ValueError("Triton pooling requires eval mode with gradients disabled")
        # SigLIP patch tokens have no CLS token and form a square spatial grid.
        side = math.isqrt(states.shape[1])
        if side * side != states.shape[1] or self.grid > side:
            raise ValueError("Expected square SigLIP patch grid with pool_grid <= patch grid")
        weights = torch.sigmoid(self.gate(states)).float().clamp_min(1e-6)
        if backend == "triton":
            from .cuda_pool import weighted_spatial_pool
            pooled = weighted_spatial_pool(states, weights, self.grid)
            return self.projection(pooled.to(self.projection[0].weight.dtype))
        values = (states.float() * weights).transpose(1, 2).reshape(states.shape[0], -1, side, side)
        weights = weights.transpose(1, 2).reshape(states.shape[0], 1, side, side)
        # Fixed bin weights preserve adaptive pooling's floor/ceil boundaries
        # while matmul avoids its nondeterministic CUDA backward.
        bins = _adaptive_bin_weights(side, self.grid, values)
        pooled = _pool_with_bin_weights(values, bins) / _pool_with_bin_weights(weights, bins)
        pooled = pooled.flatten(2).transpose(1, 2).to(self.projection[0].weight.dtype)
        return self.projection(pooled)


class DeepProbeVLM(nn.Module):
    def __init__(self, config: DeepProbeConfig, language_model, vision_model):
        super().__init__()
        self.deep_config = config
        self.language_model = language_model
        self.vision_model = vision_model
        self.config = language_model.config  # HF Trainer introspection only.
        self.projector = SpatialPoolProjector(vision_model.config.hidden_size,
                                              language_model.config.hidden_size, config.pool_grid)
        self.stage = "sft"
        if config.language_backend == "ouro":
            core = getattr(language_model, "model", None)
            if core is None or not hasattr(core, "total_ut_steps"):
                raise TypeError("Expected native Ouro with model.total_ut_steps; refusing fake recurrence")
            embedding = language_model.get_input_embeddings()
            if not isinstance(embedding, nn.Embedding):
                raise TypeError("Expected native Ouro input embedding to be torch.nn.Embedding")
            # Ouro's token 0 is BOS/EOS. Trainer also uses it as the tokenizer's
            # PAD ID and writes pad_token_id=0 to checkpoint config. Reloading
            # that config would otherwise construct nn.Embedding(padding_idx=0)
            # and silently suppress token-0 gradients on resumed training.
            # Preserve the fresh Ouro embedding semantics on both load paths;
            # keep the config/tokenizer PAD ID unchanged for collation.
            embedding.padding_idx = None
            core.padding_idx = None
            language_model.config.total_ut_steps = config.num_loops
            core.total_ut_steps = config.num_loops
        self.set_stage("sft")

    def set_stage(self, stage):
        if stage not in {"alignment", "sft"}:
            raise ValueError("stage must be alignment or sft")
        self.stage = stage
        self.language_model.requires_grad_(stage == "sft")
        self.vision_model.requires_grad_(stage == "sft" and not self.deep_config.freeze_vision)
        self.projector.requires_grad_(True)
        # Fixed-depth loss never uses Ouro's adaptive exit gate. Keep these
        # explicitly frozen, avoiding a falsely advertised gate-training path.
        gate = getattr(getattr(self.language_model, "model", None), "early_exit_gate", None)
        if gate is not None:
            gate.requires_grad_(False)
        # SigLIP's contrastive global-pooling head is not used by patch-token
        # SFT. Freeze it explicitly so DDP has no untracked unused parameters.
        vision_head = getattr(getattr(self.vision_model, "vision_model", None), "head", None)
        if vision_head is not None:
            vision_head.requires_grad_(False)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if not any(p.requires_grad for p in self.vision_model.parameters()):
            self.vision_model.eval()
        if self.stage == "alignment":
            self.language_model.eval()
        return self

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        kwargs = gradient_checkpointing_kwargs or {"use_reentrant": False}
        self.language_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)
        if any(p.requires_grad for p in self.vision_model.parameters()):
            self.vision_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=kwargs)

    def parameter_counts(self):
        return {name: {"total": sum(p.numel() for p in module.parameters()),
                       "trainable": sum(p.numel() for p in module.parameters() if p.requires_grad)}
                for name, module in (("language", self.language_model), ("vision", self.vision_model),
                                     ("pool_projector", self.projector))}

    def encode_visual(self, pixel_values, *, pool_backend="reference", profile_ranges=False):
        if pixel_values.ndim != 5 or pixel_values.shape[1] != self.deep_config.num_frames:
            raise ValueError("pixel_values must be [batch, configured_frames, C, H, W]")
        batch, frames = pixel_values.shape[:2]
        pixels = pixel_values.flatten(0, 1).to(next(self.vision_model.parameters()).dtype)
        # Frozen vision allows detaching vision only, never the recurrent LM.
        with torch.profiler.record_function("deepprobe.vision") if profile_ranges else nullcontext():
            with torch.set_grad_enabled(self.training and any(p.requires_grad for p in self.vision_model.parameters())):
                states = self.vision_model(pixel_values=pixels, return_dict=True).last_hidden_state
        with torch.profiler.record_function("deepprobe.pool_projector") if profile_ranges else nullcontext():
            visual = self.projector(states, backend=pool_backend)
        return visual.reshape(batch, frames * self.deep_config.pool_grid ** 2, -1)

    def prepare_embeddings(self, input_ids, visual_mask, pixel_values, *,
                           pool_backend="reference", profile_ranges=False):
        if visual_mask.shape != input_ids.shape:
            raise ValueError("visual_mask must match input_ids")
        if not torch.all(visual_mask.sum(-1) == self.deep_config.num_visual_tokens):
            raise ValueError("Exactly configured visual tokens are required per example")
        embeds = self.language_model.get_input_embeddings()(input_ids)
        gradient_tap = getattr(self, "_deepprobe_step_embedding_gradient_tap", None)
        if gradient_tap is not None:
            gradient_tap.capture_activation("lookup_output", embeds)
        visual = self.encode_visual(pixel_values, pool_backend=pool_backend,
                                    profile_ranges=profile_ranges).to(embeds.dtype)
        # CopySlices preserves gradients into both the projector and text embeddings.
        embeds = embeds.clone()
        embeds[visual_mask] = visual.flatten(0, 1)
        if gradient_tap is not None:
            gradient_tap.capture_activation("multimodal_output", embeds)
        return embeds

    def _language_forward(self, *, inputs_embeds, attention_mask, use_cache=False,
                          past_key_values=None, last_token_logits=False, no_cache_prompt_length=None):
        kwargs = dict(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=None,
                      use_cache=use_cache, past_key_values=past_key_values, return_dict=True)
        if self.deep_config.language_backend == "ouro":
            kwargs.update(exit_at_step=self.deep_config.num_loops - 1, use_weighted_exit=False)
        if last_token_logits:
            kwargs["logits_to_keep"] = 1
        scope = nullcontext()
        if no_cache_prompt_length is not None:
            length = inputs_embeds.shape[1]
            if use_cache or past_key_values is not None or type(no_cache_prompt_length) is not int or not 0 < no_cache_prompt_length <= length:
                raise ValueError("invalid stateless prefix recomputation request")
            if torch.is_grad_enabled():
                raise ValueError("partitioned recompute is inference-only")
            if length > no_cache_prompt_length:
                scope = _ReferencePartitionedRecompute(no_cache_prompt_length, length)
        with scope:
            return self.language_model(**kwargs)

    def _require_last_token_logits_support(self):
        """A generic **kwargs parameter is not proof that the head supports slicing."""
        try:
            parameter = inspect.signature(self.language_model.forward).parameters.get("logits_to_keep")
        except (TypeError, ValueError) as error:
            raise ValueError("Cannot verify explicit logits_to_keep support on this backbone") from error
        if parameter is None or parameter.kind not in {
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
        }:
            raise ValueError("last_token_logits requires explicit backbone logits_to_keep support")

    def forward(self, input_ids, attention_mask, visual_mask, pixel_values, labels=None, **kwargs):
        from transformers.modeling_outputs import CausalLMOutputWithPast
        embeds = self.prepare_embeddings(input_ids, visual_mask, pixel_values)
        if embeds.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Visual + text sequence exceeds backbone context limit")
        outputs = self._language_forward(inputs_embeds=embeds, attention_mask=attention_mask)
        loss = None
        if labels is not None:
            if not torch.any(labels[:, 1:] != -100):
                raise ValueError("No supervised answer tokens in batch")
            loss = F.cross_entropy(outputs.logits[:, :-1].float().reshape(-1, outputs.logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return CausalLMOutputWithPast(loss=loss, logits=outputs.logits)

    @torch.no_grad()
    def greedy_generate(self, input_ids, attention_mask, visual_mask, pixel_values,
                        *, max_new_tokens=64, eos_token_id=None, use_cache=True,
                        last_token_logits: bool = False, pool_backend="reference",
                        profile_ranges: bool = False):
        """Reference single-example decoding with untouched native per-loop KV.

        Cache reuse is across decoded tokens, never across recurrence depths.
        No-cache mode recomputes the full prefix with prompt/decode partitions
        matching reference operation shapes. It stores no KV between steps;
        its changed cost requires a fresh benchmark, not the old latency data.
        Last-token projection and Triton pooling are opt-in inference paths;
        neither changes the training forward or historical reference defaults.
        """
        if type(last_token_logits) is not bool or type(profile_ranges) is not bool:
            raise ValueError("last_token_logits and profile_ranges must be Boolean")
        if pool_backend not in {"reference", "triton"}:
            raise ValueError("pool_backend must be reference or triton")
        if last_token_logits:
            self._require_last_token_logits_support()
        if input_ids.shape[0] != 1 or not torch.all(attention_mask == 1):
            raise ValueError("Reference generation supports one unpadded example")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be positive")
        self.eval()
        embeds = self.prepare_embeddings(input_ids, visual_mask, pixel_values,
                                         pool_backend=pool_backend, profile_ranges=profile_ranges)
        if embeds.shape[1] + max_new_tokens > self.config.max_position_embeddings:
            raise ValueError("Requested generation exceeds context limit")
        all_embeds, generated, past = embeds, [], None
        current = embeds
        for index in range(max_new_tokens):
            # Uncached generation recomputes the full prefix at every iteration.
            phase = "prefill" if index == 0 or not use_cache else "decode"
            with torch.profiler.record_function("deepprobe." + phase) if profile_ranges else nullcontext():
                outputs = self._language_forward(inputs_embeds=current, attention_mask=attention_mask,
                                                 use_cache=use_cache, past_key_values=past,
                                                 last_token_logits=last_token_logits,
                                                 no_cache_prompt_length=None if use_cache else embeds.shape[1])
            token = outputs.logits[:, -1].argmax(-1, keepdim=True)
            generated.append(token)
            if eos_token_id is not None and token.item() == eos_token_id:
                break
            if use_cache:
                past = outputs.past_key_values
                if past is None:
                    raise RuntimeError("Backbone did not return a native KV cache")
            # Preserve the native-cache check even when the token budget ends.
            if index + 1 == max_new_tokens:
                break
            embedding = self.language_model.get_input_embeddings()(token)
            attention_mask = torch.cat((attention_mask, attention_mask.new_ones((1, 1))), dim=1)
            if use_cache:
                current = embedding
            else:
                all_embeds = torch.cat((all_embeds, embedding), dim=1)
                current = all_embeds
        return torch.cat(generated, dim=1)

    @classmethod
    def from_backbones(cls, config, *, torch_dtype=torch.float32, checkpoint=None):
        from transformers import AutoModelForCausalLM, SiglipVisionModel
        root = Path(checkpoint) if checkpoint else None
        language = AutoModelForCausalLM.from_pretrained(
            str(root / "language_model") if root else config.language_model,
            revision=None if root else config.language_revision,
            trust_remote_code=config.language_backend == "ouro", torch_dtype=torch_dtype,
            attn_implementation=config.attn_implementation)
        vision = SiglipVisionModel.from_pretrained(
            str(root / "vision_model") if root else config.vision_model,
            revision=None if root else config.vision_revision, torch_dtype=torch_dtype)
        model = cls(config, language, vision)
        model.projector.to(dtype=torch_dtype)
        if root:
            from safetensors.torch import load_file
            model.projector.load_state_dict(load_file(str(root / "projector.safetensors")))
        return model

    def save_pretrained(self, output_dir, **kwargs):
        from safetensors.torch import save_file
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        self.language_model.save_pretrained(output / "language_model", safe_serialization=True)
        self.vision_model.save_pretrained(output / "vision_model", safe_serialization=True)
        save_file({k: v.detach().cpu().contiguous() for k, v in self.projector.state_dict().items()},
                  str(output / "projector.safetensors"))
        (output / "deepprobe_config.json").write_text(json.dumps(asdict(self.deep_config), indent=2) + "\n")

    @classmethod
    def from_pretrained(cls, path, *, torch_dtype=torch.float32):
        config = DeepProbeConfig.from_dict(json.loads((Path(path) / "deepprobe_config.json").read_text()))
        return cls.from_backbones(config, checkpoint=path, torch_dtype=torch_dtype)

    def load_checkpoint_weights(self, path):
        restored = type(self).from_pretrained(path, torch_dtype=next(self.parameters()).dtype)
        if restored.deep_config != self.deep_config:
            raise ValueError("Resume configuration differs from saved checkpoint")
        self.load_state_dict(restored.state_dict(), strict=True)
