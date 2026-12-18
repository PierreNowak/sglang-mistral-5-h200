# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Fused Triton split + decay clamp for Nemotron Shortcut GDP ``in_proj``.

Reads ``A_log`` and ``dt_bias`` directly (no cached weight state; CUDA-graph
and weight-reload safe) and writes contiguous ``(z, mixed_vkq, b, a)`` in one
kernel launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_FP32_TINY = float(torch.finfo(torch.float32).tiny)


@triton.jit
def _gdp_split_in_proj_kernel(
    proj_ptr,
    z_ptr,
    vkq_ptr,
    b_ptr,
    a_ptr,
    a_log_ptr,
    dt_bias_ptr,
    g_clamp_value,
    stride_p: tl.int64,
    stride_z: tl.int64,
    stride_vkq: tl.int64,
    stride_b: tl.int64,
    stride_a: tl.int64,
    Z_DIM: tl.constexpr,
    VKQ_DIM: tl.constexpr,
    B_DIM: tl.constexpr,
    A_DIM: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    FP32_TINY: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    total_dim = Z_DIM + VKQ_DIM + B_DIM + A_DIM
    offs = tile * BLOCK + tl.arange(0, BLOCK)
    in_bounds = offs < total_dim

    vals = tl.load(proj_ptr + row * stride_p + offs, mask=in_bounds, other=0.0)

    m_z = offs < Z_DIM
    tl.store(z_ptr + row * stride_z + offs, vals, mask=m_z)

    vkq_off = offs - Z_DIM
    m_vkq = (offs >= Z_DIM) & (offs < Z_DIM + VKQ_DIM)
    tl.store(vkq_ptr + row * stride_vkq + vkq_off, vals, mask=m_vkq)

    b_start = Z_DIM + VKQ_DIM
    b_off = offs - b_start
    m_b = (offs >= b_start) & (offs < b_start + B_DIM)
    tl.store(b_ptr + row * stride_b + b_off, vals, mask=m_b)

    a_start = b_start + B_DIM
    a_off = offs - a_start
    m_a = (offs >= a_start) & in_bounds
    if HAS_CLAMP:
        a_log = tl.load(a_log_ptr + a_off, mask=m_a, other=0.0).to(tl.float32)
        dt_bias = tl.load(dt_bias_ptr + a_off, mask=m_a, other=0.0).to(tl.float32)
        bound = libdevice.expm1(g_clamp_value * libdevice.exp(-a_log))
        upper = libdevice.log(tl.maximum(bound, FP32_TINY)) - dt_bias
        a_f32 = vals.to(tl.float32)
        # Preserve NaN propagation semantics of torch.minimum(a.float(), upper).
        clamped = tl.where(a_f32 == a_f32, tl.minimum(a_f32, upper), a_f32)
        a_out = clamped.to(vals.dtype)
    else:
        a_out = vals
    tl.store(a_ptr + row * stride_a + a_off, a_out, mask=m_a)


def gdp_split_in_proj_triton(
    projected: torch.Tensor,
    *,
    value_dim: int,
    conv_dim: int,
    b_dim: int,
    a_dim: int,
    a_log: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    g_clamp_value: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-launch split of ``projected`` into contiguous ``(z, mixed_vkq, b, a)``."""
    num_tokens = projected.shape[0]
    dtype = projected.dtype
    device = projected.device
    z = torch.empty((num_tokens, value_dim), dtype=dtype, device=device)
    mixed_vkq = torch.empty((num_tokens, conv_dim), dtype=dtype, device=device)
    b = torch.empty((num_tokens, b_dim), dtype=dtype, device=device)
    a = torch.empty((num_tokens, a_dim), dtype=dtype, device=device)
    if num_tokens == 0:
        return z, mixed_vkq, b, a
    if projected.stride(-1) != 1:
        projected = projected.contiguous()
    total_dim = value_dim + conv_dim + b_dim + a_dim
    block = 512
    grid = (num_tokens, triton.cdiv(total_dim, block))
    has_clamp = g_clamp_value is not None and a_log is not None and dt_bias is not None
    _gdp_split_in_proj_kernel[grid](
        projected,
        z,
        mixed_vkq,
        b,
        a,
        a_log if has_clamp else a,
        dt_bias if has_clamp else a,
        float(g_clamp_value) if has_clamp else 0.0,
        projected.stride(0),
        z.stride(0),
        mixed_vkq.stride(0),
        b.stride(0),
        a.stride(0),
        Z_DIM=value_dim,
        VKQ_DIM=conv_dim,
        B_DIM=b_dim,
        A_DIM=a_dim,
        HAS_CLAMP=has_clamp,
        FP32_TINY=_FP32_TINY,
        BLOCK=block,
        num_warps=4,
    )
    return z, mixed_vkq, b, a
