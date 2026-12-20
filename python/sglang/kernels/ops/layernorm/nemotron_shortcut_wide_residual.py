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
"""Fused Triton kernels for Nemotron Shortcut / Mistral 5 WideResidual streams.

Fuses multi-stream residual read + RMSNorm, dual-read + dual-RMSNorm, in-place
stream write, and combined write + read + RMSNorm into single memory passes
while preserving the exact model-dtype rounding boundary before RMSNorm.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _wide_read_rmsnorm_kernel(
    streams_ptr,
    r1_logit_ptr,
    w1_ptr,
    out1_ptr,
    r2_logit_ptr,
    w2_ptr,
    out2_ptr,
    stride_s,
    stride_o1,
    stride_o2,
    eps1,
    eps2,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    HAS_SECOND: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < HIDDEN_SIZE
    base = streams_ptr + row * stride_s

    mix1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        x_s = tl.load(base + s * HIDDEN_SIZE + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        l1 = tl.load(r1_logit_ptr + s).to(tl.float32)
        mix1 += tl.sigmoid(l1) * x_s
        if HAS_SECOND:
            l2 = tl.load(r2_logit_ptr + s).to(tl.float32)
            mix2 += tl.sigmoid(l2) * x_s

    w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0)
    x1 = mix1.to(w1.dtype).to(tl.float32)
    var1 = tl.sum(x1 * x1, axis=0) / HIDDEN_SIZE
    y1 = (x1 * tl.rsqrt(var1 + eps1) * w1.to(tl.float32)).to(w1.dtype)
    tl.store(out1_ptr + row * stride_o1 + cols, y1, mask=mask)

    if HAS_SECOND:
        w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0)
        x2 = mix2.to(w2.dtype).to(tl.float32)
        var2 = tl.sum(x2 * x2, axis=0) / HIDDEN_SIZE
        y2 = (x2 * tl.rsqrt(var2 + eps2) * w2.to(tl.float32)).to(w2.dtype)
        tl.store(out2_ptr + row * stride_o2 + cols, y2, mask=mask)


@triton.jit
def _wide_write_and_read_rmsnorm_kernel(
    streams_ptr,
    update_ptr,
    write_logit_ptr,
    ret_logit_ptr,
    max_forget,
    r1_logit_ptr,
    w1_ptr,
    out1_ptr,
    r2_logit_ptr,
    w2_ptr,
    out2_ptr,
    stride_s,
    stride_u,
    stride_o1,
    stride_o2,
    eps1,
    eps2,
    HIDDEN_SIZE: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    NUM_READS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    mask = cols < HIDDEN_SIZE
    s_base = streams_ptr + row * stride_s
    u = tl.load(update_ptr + row * stride_u + cols, mask=mask, other=0.0).to(tl.float32)

    mix1 = tl.zeros([BLOCK_D], dtype=tl.float32)
    mix2 = tl.zeros([BLOCK_D], dtype=tl.float32)
    for s in tl.static_range(NUM_STREAMS):
        s_ptr = s_base + s * HIDDEN_SIZE + cols
        x_s = tl.load(s_ptr, mask=mask, other=0.0).to(tl.float32)
        wl = tl.load(write_logit_ptr + s).to(tl.float32)
        rl = tl.load(ret_logit_ptr + s).to(tl.float32)
        w_fac = 2.0 * tl.sigmoid(wl)
        r_fac = 1.0 - max_forget * tl.sigmoid(-rl)
        new_s_stored = (x_s * r_fac + u * w_fac).to(streams_ptr.dtype.element_ty)
        tl.store(s_ptr, new_s_stored, mask=mask)
        if NUM_READS >= 1:
            new_s_f32 = new_s_stored.to(tl.float32)
            l1 = tl.load(r1_logit_ptr + s).to(tl.float32)
            mix1 += tl.sigmoid(l1) * new_s_f32
            if NUM_READS >= 2:
                l2 = tl.load(r2_logit_ptr + s).to(tl.float32)
                mix2 += tl.sigmoid(l2) * new_s_f32

    if NUM_READS >= 1:
        w1 = tl.load(w1_ptr + cols, mask=mask, other=0.0)
        x1 = mix1.to(w1.dtype).to(tl.float32)
        var1 = tl.sum(x1 * x1, axis=0) / HIDDEN_SIZE
        y1 = (x1 * tl.rsqrt(var1 + eps1) * w1.to(tl.float32)).to(w1.dtype)
        tl.store(out1_ptr + row * stride_o1 + cols, y1, mask=mask)

    if NUM_READS >= 2:
        w2 = tl.load(w2_ptr + cols, mask=mask, other=0.0)
        x2 = mix2.to(w2.dtype).to(tl.float32)
        var2 = tl.sum(x2 * x2, axis=0) / HIDDEN_SIZE
        y2 = (x2 * tl.rsqrt(var2 + eps2) * w2.to(tl.float32)).to(w2.dtype)
        tl.store(out2_ptr + row * stride_o2 + cols, y2, mask=mask)


def wide_residual_read_rmsnorm_triton(
    *,
    streams: torch.Tensor,
    num_streams: int,
    read_logit: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused WideResidual read + RMSNorm (``[T, S*H]`` -> ``[T, H]``)."""
    num_tokens = streams.shape[0]
    hidden_size = streams.shape[1] // num_streams
    out = torch.empty(
        (num_tokens, hidden_size), dtype=norm_weight.dtype, device=streams.device
    )
    if num_tokens == 0:
        return out
    if streams.stride(-1) != 1:
        streams = streams.contiguous()
    block_d = triton.next_power_of_2(hidden_size)
    _wide_read_rmsnorm_kernel[(num_tokens,)](
        streams,
        read_logit,
        norm_weight,
        out,
        read_logit,
        norm_weight,
        out,
        streams.stride(0),
        out.stride(0),
        out.stride(0),
        float(eps),
        float(eps),
        HIDDEN_SIZE=hidden_size,
        NUM_STREAMS=num_streams,
        HAS_SECOND=False,
        BLOCK_D=block_d,
        num_warps=8,
    )
    return out


def wide_residual_dual_read_rmsnorm_triton(
    *,
    streams: torch.Tensor,
    num_streams: int,
    r1_logit: torch.Tensor,
    w1: torch.Tensor,
    eps1: float,
    r2_logit: torch.Tensor,
    w2: torch.Tensor,
    eps2: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass WideResidual dual read + dual RMSNorm."""
    num_tokens = streams.shape[0]
    hidden_size = streams.shape[1] // num_streams
    out1 = torch.empty((num_tokens, hidden_size), dtype=w1.dtype, device=streams.device)
    out2 = torch.empty((num_tokens, hidden_size), dtype=w2.dtype, device=streams.device)
    if num_tokens == 0:
        return out1, out2
    if streams.stride(-1) != 1:
        streams = streams.contiguous()
    block_d = triton.next_power_of_2(hidden_size)
    _wide_read_rmsnorm_kernel[(num_tokens,)](
        streams,
        r1_logit,
        w1,
        out1,
        r2_logit,
        w2,
        out2,
        streams.stride(0),
        out1.stride(0),
        out2.stride(0),
        float(eps1),
        float(eps2),
        HIDDEN_SIZE=hidden_size,
        NUM_STREAMS=num_streams,
        HAS_SECOND=True,
        BLOCK_D=block_d,
        num_warps=8,
    )
    return out1, out2


def wide_residual_write_and_read_rmsnorm_triton(
    *,
    streams: torch.Tensor,
    update: torch.Tensor,
    num_streams: int,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
    r1_logit: Optional[torch.Tensor] = None,
    w1: Optional[torch.Tensor] = None,
    eps1: float = 1e-6,
    r2_logit: Optional[torch.Tensor] = None,
    w2: Optional[torch.Tensor] = None,
    eps2: float = 1e-6,
) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """In-place WideResidual stream update fused with 0, 1, or 2 RMSNormed reads."""
    num_tokens = streams.shape[0]
    hidden_size = streams.shape[1] // num_streams
    num_reads = 0
    out1: Optional[torch.Tensor] = None
    out2: Optional[torch.Tensor] = None
    if r1_logit is not None and w1 is not None:
        num_reads = 1
        out1 = torch.empty(
            (num_tokens, hidden_size), dtype=w1.dtype, device=streams.device
        )
        if r2_logit is not None and w2 is not None:
            num_reads = 2
            out2 = torch.empty(
                (num_tokens, hidden_size), dtype=w2.dtype, device=streams.device
            )
    if num_tokens == 0:
        return streams, out1, out2
    if streams.stride(-1) != 1:
        streams = streams.contiguous()
    if update.stride(-1) != 1:
        update = update.contiguous()

    block_d = triton.next_power_of_2(hidden_size)
    dummy_l = write_logit
    dummy_t = update
    _wide_write_and_read_rmsnorm_kernel[(num_tokens,)](
        streams,
        update,
        write_logit,
        retention_logit,
        float(max_forget),
        r1_logit if num_reads >= 1 else dummy_l,
        w1 if num_reads >= 1 else dummy_t,
        out1 if num_reads >= 1 else dummy_t,
        r2_logit if num_reads >= 2 else dummy_l,
        w2 if num_reads >= 2 else dummy_t,
        out2 if num_reads >= 2 else dummy_t,
        streams.stride(0),
        update.stride(0),
        out1.stride(0) if out1 is not None else 0,
        out2.stride(0) if out2 is not None else 0,
        float(eps1),
        float(eps2),
        HIDDEN_SIZE=hidden_size,
        NUM_STREAMS=num_streams,
        NUM_READS=num_reads,
        BLOCK_D=block_d,
        num_warps=8,
    )
    return streams, out1, out2


def wide_residual_write_triton(
    *,
    streams: torch.Tensor,
    update: torch.Tensor,
    num_streams: int,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float,
) -> torch.Tensor:
    """In-place WideResidual stream update without a fused read."""
    streams, _, _ = wide_residual_write_and_read_rmsnorm_triton(
        streams=streams,
        update=update,
        num_streams=num_streams,
        write_logit=write_logit,
        retention_logit=retention_logit,
        max_forget=max_forget,
    )
    return streams
