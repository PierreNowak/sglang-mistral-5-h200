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
"""Fused Triton kernels for Sparse-MQA FP8 indexer quantization and KV store.

- ``store_fp8_index_k_triton``: block-128 E4M3 + UE8M0 quantization of
  ``index_k`` ``[N, 128]`` directly into the paged FP8 index-key buffer
  ``[num_pages, 64 * 132]``.
- ``quant_and_pad_index_q_triton``: block-128 E4M3 + UE8M0 quantization of
  ``q`` ``[T, H, 128]``, head-weight scaling ``w * q_scale * weights_scale``,
  and zero-padding from ``H`` to ``padded_heads`` (32 or 64).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_INDEX_HEAD_DIM = 128
_INDEX_PAGE = 64


@triton.jit
def _store_fp8_index_k_kernel(
    index_k_ptr,
    loc_ptr,
    buf_fp8_ptr,
    buf_f32_ptr,
    stride_k_row: tl.int64,
    page_stride_bytes: tl.int64,
    page_stride_f32: tl.int64,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, HEAD_DIM)

    x = tl.load(index_k_ptr + row * stride_k_row + offs).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=0), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(amax * (1.0 / 448.0))))
    y = tl.minimum(tl.maximum(x / scale, -448.0), 448.0).to(tl.float8e4nv)

    loc = tl.load(loc_ptr + row).to(tl.int64)
    page = loc // PAGE_SIZE
    slot = loc % PAGE_SIZE

    val_offset = page * page_stride_bytes + slot * HEAD_DIM + offs
    tl.store(buf_fp8_ptr + val_offset, y)

    scale_offset = page * page_stride_f32 + (PAGE_SIZE * HEAD_DIM) // 4 + slot
    tl.store(buf_f32_ptr + scale_offset, scale)


def store_fp8_index_k_triton(
    buffer: torch.Tensor, loc: torch.Tensor, index_k: torch.Tensor
) -> None:
    """Quantize ``[N, 128]`` keys to E4M3 + UE8M0 and scatter into ``buffer``."""
    num_tokens = index_k.shape[0]
    if num_tokens == 0:
        return
    assert index_k.shape[1] == _INDEX_HEAD_DIM
    if index_k.stride(-1) != 1:
        index_k = index_k.contiguous()
    if loc.stride(0) != 1:
        loc = loc.contiguous()
    page_stride_bytes = buffer.shape[1]
    assert page_stride_bytes % 4 == 0
    buf_fp8 = buffer.view(torch.float8_e4m3fn).view(-1)
    buf_f32 = buffer.view(torch.float32).view(-1)
    _store_fp8_index_k_kernel[(num_tokens,)](
        index_k,
        loc,
        buf_fp8,
        buf_f32,
        index_k.stride(0),
        page_stride_bytes,
        page_stride_bytes // 4,
        HEAD_DIM=_INDEX_HEAD_DIM,
        PAGE_SIZE=_INDEX_PAGE,
        num_warps=4,
    )


@triton.jit
def _layernorm_row_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    out_ptr,
    stride_x: tl.int64,
    stride_o: tl.int64,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x_raw = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0)
    x = x_raw.to(tl.float32)
    mean = tl.sum(x, axis=0) / D
    diff = tl.where(mask, x - mean, 0.0)
    var = tl.sum(diff * diff, axis=0) / D
    y = diff * tl.rsqrt(var + eps)
    if HAS_WEIGHT:
        w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = y * w
    if HAS_BIAS:
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        y = y + b
    tl.store(out_ptr + row * stride_o + offs, y.to(x_raw.dtype), mask=mask)


def layernorm_triton(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """High-warp FP32-accumulated LayerNorm for wide rows (e.g. H=5632) at small M."""
    num_tokens, d = x.shape
    out = torch.empty_like(x)
    if num_tokens == 0:
        return out
    if x.stride(-1) != 1:
        x = x.contiguous()
    block_d = triton.next_power_of_2(d)
    num_warps = 16 if block_d >= 4096 else 4
    has_w = weight is not None
    has_b = bias is not None
    _layernorm_row_kernel[(num_tokens,)](
        x,
        weight if has_w else x,
        bias if has_b else x,
        out,
        x.stride(0),
        out.stride(0),
        float(eps),
        D=d,
        BLOCK_D=block_d,
        HAS_WEIGHT=has_w,
        HAS_BIAS=has_b,
        num_warps=num_warps,
    )
    return out


@triton.jit
def _quant_and_pad_index_q_kernel(
    q_ptr,
    w_ptr,
    out_q_ptr,
    out_w_ptr,
    k_in_ptr,
    k_w_ptr,
    k_b_ptr,
    k_out_ptr,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_w_t: tl.int64,
    stride_oq_t: tl.int64,
    stride_oq_h: tl.int64,
    stride_ow_t: tl.int64,
    stride_ki_t: tl.int64,
    stride_ko_t: tl.int64,
    weights_scale,
    k_eps,
    N_HEADS: tl.constexpr,
    PADDED_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BH: tl.constexpr,
    FUSE_K_NORM: tl.constexpr,
    K_HAS_WEIGHT: tl.constexpr,
    K_HAS_BIAS: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    h_offs = hb * BH + tl.arange(0, BH)
    d_offs = tl.arange(0, HEAD_DIM)
    h_in = h_offs < PADDED_HEADS
    h_valid = h_offs < N_HEADS

    x = tl.load(
        q_ptr + t * stride_q_t + h_offs[:, None] * stride_q_h + d_offs[None, :],
        mask=h_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-4)
    scale = tl.exp2(tl.ceil(tl.log2(amax * (1.0 / 448.0))))
    y = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0).to(tl.float8e4nv)
    y = tl.where(h_valid[:, None], y, tl.zeros([BH, HEAD_DIM], dtype=tl.float8e4nv))
    tl.store(
        out_q_ptr + t * stride_oq_t + h_offs[:, None] * stride_oq_h + d_offs[None, :],
        y,
        mask=h_in[:, None],
    )
    w = tl.load(w_ptr + t * stride_w_t + h_offs, mask=h_valid, other=0.0).to(tl.float32)
    ow = tl.where(h_valid, w * scale * weights_scale, 0.0)
    tl.store(out_w_ptr + t * stride_ow_t + h_offs, ow, mask=h_in)

    if FUSE_K_NORM and hb == 0:
        k_raw = tl.load(k_in_ptr + t * stride_ki_t + d_offs)
        k_f32 = k_raw.to(tl.float32)
        mean = tl.sum(k_f32, axis=0) / HEAD_DIM
        diff = k_f32 - mean
        var = tl.sum(diff * diff, axis=0) / HEAD_DIM
        ky = diff * tl.rsqrt(var + k_eps)
        if K_HAS_WEIGHT:
            ky = ky * tl.load(k_w_ptr + d_offs).to(tl.float32)
        if K_HAS_BIAS:
            ky = ky + tl.load(k_b_ptr + d_offs).to(tl.float32)
        tl.store(k_out_ptr + t * stride_ko_t + d_offs, ky.to(k_raw.dtype))


def _select_index_q_bh(num_tokens: int, padded_heads: int) -> int:
    # Batch 16 heads/CTA for large prefill (4.9x-5.3x faster than 1 head/CTA);
    # keep finer parallelism for small decode batches so all 132 SMs stay busy.
    if num_tokens >= 256 and padded_heads >= 16:
        return 16
    if num_tokens >= 64 and padded_heads >= 4:
        return 4
    return 1


def quant_and_pad_index_q_triton(
    q: torch.Tensor,
    weights: torch.Tensor,
    *,
    weights_scale: float,
    padded_heads: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``q [T, H, 128]`` to E4M3+UE8M0, scale ``weights [T, H]``, and
    zero-pad heads to ``padded_heads`` in one Triton launch."""
    num_tokens, n_heads, head_dim = q.shape
    assert head_dim == _INDEX_HEAD_DIM
    out_q = torch.empty(
        (num_tokens, padded_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=q.device,
    )
    out_w = torch.empty(
        (num_tokens, padded_heads),
        dtype=torch.float32,
        device=q.device,
    )
    if num_tokens == 0:
        return out_q, out_w
    if q.stride(-1) != 1:
        q = q.contiguous()
    if weights.stride(-1) != 1:
        weights = weights.contiguous()
    bh = _select_index_q_bh(num_tokens, padded_heads)
    grid_h = triton.cdiv(padded_heads, bh)
    _quant_and_pad_index_q_kernel[(num_tokens, grid_h)](
        q,
        weights,
        out_q,
        out_w,
        q,
        q,
        q,
        q,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        out_q.stride(0),
        out_q.stride(1),
        out_w.stride(0),
        0,
        0,
        float(weights_scale),
        1e-5,
        N_HEADS=n_heads,
        PADDED_HEADS=padded_heads,
        HEAD_DIM=_INDEX_HEAD_DIM,
        BH=bh,
        FUSE_K_NORM=False,
        K_HAS_WEIGHT=False,
        K_HAS_BIAS=False,
        num_warps=4,
    )
    return out_q, out_w


def quant_and_pad_index_q_and_k_norm_triton(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_in: torch.Tensor,
    *,
    k_weight: torch.Tensor | None,
    k_bias: torch.Tensor | None,
    k_eps: float,
    weights_scale: float,
    padded_heads: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse ``quant_and_pad_index_q`` and ``k_norm`` LayerNorm(128) in one launch."""
    num_tokens, n_heads, head_dim = q.shape
    assert head_dim == _INDEX_HEAD_DIM
    out_q = torch.empty(
        (num_tokens, padded_heads, head_dim),
        dtype=torch.float8_e4m3fn,
        device=q.device,
    )
    out_w = torch.empty(
        (num_tokens, padded_heads),
        dtype=torch.float32,
        device=q.device,
    )
    k_out = torch.empty(
        (num_tokens, head_dim),
        dtype=k_in.dtype,
        device=k_in.device,
    )
    if num_tokens == 0:
        return out_q, out_w, k_out
    if q.stride(-1) != 1:
        q = q.contiguous()
    if weights.stride(-1) != 1:
        weights = weights.contiguous()
    if k_in.stride(-1) != 1:
        k_in = k_in.contiguous()
    has_kw = k_weight is not None
    has_kb = k_bias is not None
    bh = _select_index_q_bh(num_tokens, padded_heads)
    grid_h = triton.cdiv(padded_heads, bh)
    _quant_and_pad_index_q_kernel[(num_tokens, grid_h)](
        q,
        weights,
        out_q,
        out_w,
        k_in,
        k_weight if has_kw else k_in,
        k_bias if has_kb else k_in,
        k_out,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        out_q.stride(0),
        out_q.stride(1),
        out_w.stride(0),
        k_in.stride(0),
        k_out.stride(0),
        float(weights_scale),
        float(k_eps),
        N_HEADS=n_heads,
        PADDED_HEADS=padded_heads,
        HEAD_DIM=_INDEX_HEAD_DIM,
        BH=bh,
        FUSE_K_NORM=True,
        K_HAS_WEIGHT=has_kw,
        K_HAS_BIAS=has_kb,
        num_warps=4,
    )
    return out_q, out_w, k_out
