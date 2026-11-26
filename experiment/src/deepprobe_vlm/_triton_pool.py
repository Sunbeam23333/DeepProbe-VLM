"""Explicit hybrid: Triton FP32 multiplication, PyTorch reference-order pooling.

This replaces the numerically incompatible fused tree reduction. It is not a
fully fused Triton pool and does not claim the old kernel's performance.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from .cuda_pool import _reference_order_reduction


@triton.jit
def _weight_states_kernel(states, weights, output, ELEMENTS: tl.constexpr,
                          CHANNELS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(states + index, mask=index < ELEMENTS, other=0.0).to(tl.float32)
    w = tl.load(weights + index // CHANNELS, mask=index < ELEMENTS, other=0.0).to(tl.float32)
    tl.store(output + index, x * w, mask=index < ELEMENTS)


def launch(states, weights, grid, side):
    block = 1024
    launch_grid = (triton.cdiv(states.numel(), block),)
    # The intermediate must keep the reference N,S,C contiguous storage before
    # transpose/reshape; matmul dispatch depends on both strides and values.
    weighted = torch.empty(states.shape, device=states.device, dtype=torch.float32)
    with torch.cuda.device(states.device), torch.autocast(device_type="cuda", enabled=False):
        compiled = _weight_states_kernel[launch_grid](
            states, weights, weighted, states.numel(), states.shape[-1], block,
            num_warps=4, enable_fp_fusion=False,
        )
        output = _reference_order_reduction(weighted, weights, grid, side)
    metadata = {
        "backend": "triton", "algorithm": "hybrid_triton_pointwise_torch_separable_matmul",
        "fully_fused": False, "reference_reduction_order_preserved": True,
        "status": "kernel_launch_enqueued", "kernel_function": "_weight_states_kernel",
        "compiled_kernel_name": getattr(compiled, "name", None),
        "triton_version": triton.__version__, "device": str(states.device),
        "launch_grid": list(launch_grid), "block_elements": block, "num_warps": 4,
        "accumulation_dtype": "float32", "output_dtype": "float32",
        "output_strides": list(output.stride()), "reference_layout_preserved": True,
        "enable_fp_fusion": False, "fallback_used": False,
    }
    return output, metadata
