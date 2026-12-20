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
"""Fused Triton prefill preparation kernels for Gated DeltaProduct (GDP) on SM90.

- ``gdp_unpack_and_l2norm_triton``: unpacks ``mixed [T, conv_dim]`` into dense
  TMA-ready ``(q_norm [T, H, K], k_norm [T, n, H, K], v [T, n, H, V])`` with
  FP32 L2 normalization (``eps = 1e-6``, matching FlashInfer Cake's ``_l2norm``).
- ``gdp_gates_triton``: computes FP32 ``alpha = exp(-exp(A_log) * softplus(a + dt_bias))``
  (using ``log1p(exp(x))`` for ``x <= 20``) and ``beta = sigmoid(b)`` in one launch.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.jit.utils import cache_once, load_jit

_L2NORM_EPS = 1e-6
_FP32_TINY = float(torch.finfo(torch.float32).tiny)
_EMPTY_BF16_BY_DEV: dict[torch.device, torch.Tensor] = {}
_EMPTY_I32_BY_DEV: dict[torch.device, torch.Tensor] = {}


@cache_once
def _jit_sm90_gdp_conv_prefill():
    return load_jit(
        "sm90_gdp_conv_prefill",
        cuda_files=["attention/sm90_gdp_conv_prefill.cuh"],
        cuda_wrappers=[
            (
                "run",
                "sglang::sm90_gdp_conv_prefill::gdp_conv1d_unpack_l2norm_prefill_sm90",
            ),
        ],
    )


def can_use_gdp_conv_prefill_sm90(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | bool | None,
    conv_states: torch.Tensor | None,
    cache_indices: torch.Tensor | None,
    seq_lens_cpu: list[int] | None,
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> bool:
    if (
        not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or x.stride(1) != 1
        or (x.stride(0) & 3) != 0
        or (x.data_ptr() & 7) != 0
        or head_k_dim != 128
        or conv_states is None
        or cache_indices is None
        or not seq_lens_cpu
        or len(seq_lens_cpu) != cache_indices.shape[0]
    ):
        return False
    if activation not in ("silu", "swish", True):
        return False
    v_total = num_householder * num_heads * head_v_dim
    conv_dim = (
        v_total + num_householder * num_heads * head_k_dim + num_heads * head_k_dim
    )
    if (v_total & 3) != 0 or x.shape[1] != conv_dim:
        return False
    if (
        not weight.is_cuda
        or weight.dtype not in (torch.float32, torch.bfloat16)
        or not weight.is_contiguous()
        or weight.shape != (conv_dim, 4)
    ):
        return False
    if bias is not None and (
        not bias.is_cuda
        or bias.dtype not in (torch.bfloat16, torch.float32)
        or not bias.is_contiguous()
        or bias.shape != (conv_dim,)
    ):
        return False
    if (
        not conv_states.is_cuda
        or conv_states.dtype != torch.bfloat16
        or conv_states.ndim != 3
        or conv_states.shape[1] != conv_dim
        or conv_states.shape[2] < 3
    ):
        return False
    return torch.cuda.get_device_capability(x.device)[0] >= 9


def gdp_conv1d_unpack_l2norm_prefill_sm90(
    *,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    has_initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens_cpu: list[int],
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    inv_token_order: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused SM90 CUDA causal_conv1d + SiLU + FP32 L2-norm(Q, K) + unpack(V, K, Q)."""
    num_tokens = x.shape[0]
    device = x.device
    dtype = x.dtype
    q_out = torch.empty((num_tokens, num_heads, head_k_dim), dtype=dtype, device=device)
    k_out = torch.empty(
        (num_tokens, num_householder, num_heads, head_k_dim),
        dtype=dtype,
        device=device,
    )
    v_out = torch.empty(
        (num_tokens, num_householder, num_heads, head_v_dim),
        dtype=dtype,
        device=device,
    )
    if num_tokens == 0:
        return q_out, k_out, v_out
    if bias is None:
        bias_t = _EMPTY_BF16_BY_DEV.get(device)
        if bias_t is None:
            bias_t = torch.empty((0,), dtype=torch.bfloat16, device=device)
            _EMPTY_BF16_BY_DEV[device] = bias_t
    else:
        bias_t = bias
    if inv_token_order is None:
        inv_t = _EMPTY_I32_BY_DEV.get(device)
        if inv_t is None:
            inv_t = torch.empty((0,), dtype=torch.int32, device=device)
            _EMPTY_I32_BY_DEV[device] = inv_t
    else:
        inv_t = (
            inv_token_order
            if inv_token_order.dtype == torch.int32 and inv_token_order.is_contiguous()
            else inv_token_order.to(torch.int32).contiguous()
        )
    cache_i32 = (
        cache_indices
        if cache_indices.dtype == torch.int32 and cache_indices.is_contiguous()
        else cache_indices.to(torch.int32).contiguous()
    )
    qsl_i32 = (
        query_start_loc
        if query_start_loc.dtype == torch.int32 and query_start_loc.is_contiguous()
        else query_start_loc.to(torch.int32).contiguous()
    )
    has_init_u8 = (
        has_initial_state.view(torch.uint8)
        if has_initial_state.dtype == torch.bool and has_initial_state.is_contiguous()
        else has_initial_state.to(torch.uint8).contiguous()
    )
    _jit_sm90_gdp_conv_prefill().run(
        x,
        weight,
        bias_t,
        conv_states,
        cache_i32,
        has_init_u8,
        qsl_i32,
        inv_t,
        q_out,
        k_out,
        v_out,
        int(max(seq_lens_cpu)),
    )
    return q_out, k_out, v_out


@triton.jit
def _gdp_unpack_and_l2norm_kernel(
    mixed_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    token_order_ptr,
    num_tokens: tl.int64,
    stride_m: tl.int64,
    NUM_HOUSEHOLDER: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    HAS_PERM: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    row_mask_2d = row_mask[:, None]
    if HAS_PERM:
        src_rows = tl.load(token_order_ptr + rows, mask=row_mask, other=0).to(tl.int64)
    else:
        src_rows = rows

    v_total = NUM_HOUSEHOLDER * NUM_HEADS * HEAD_V
    k_total = NUM_HOUSEHOLDER * NUM_HEADS * HEAD_K
    m_base = mixed_ptr + src_rows[:, None] * stride_m

    offs_v = tl.arange(0, HEAD_V)[None, :]
    for slot in tl.static_range(NUM_HOUSEHOLDER):
        src_v = m_base + (slot * NUM_HEADS + h) * HEAD_V + offs_v
        dst_v = (
            v_out_ptr
            + ((rows[:, None] * NUM_HOUSEHOLDER + slot) * NUM_HEADS + h) * HEAD_V
            + offs_v
        )
        v_val = tl.load(src_v, mask=row_mask_2d, other=0.0)
        tl.store(dst_v, v_val, mask=row_mask_2d)

    offs_k = tl.arange(0, HEAD_K)[None, :]
    for slot in tl.static_range(NUM_HOUSEHOLDER):
        src_k = m_base + v_total + (slot * NUM_HEADS + h) * HEAD_K + offs_k
        dst_k = (
            k_out_ptr
            + ((rows[:, None] * NUM_HOUSEHOLDER + slot) * NUM_HEADS + h) * HEAD_K
            + offs_k
        )
        k_raw = tl.load(src_k, mask=row_mask_2d, other=0.0)
        k_f32 = k_raw.to(tl.float32)
        k_inv = tl.rsqrt(tl.sum(k_f32 * k_f32, axis=1)[:, None] + EPS)
        tl.store(dst_k, (k_f32 * k_inv).to(k_raw.dtype), mask=row_mask_2d)

    src_q = m_base + v_total + k_total + h * HEAD_K + offs_k
    dst_q = q_out_ptr + (rows[:, None] * NUM_HEADS + h) * HEAD_K + offs_k
    q_raw = tl.load(src_q, mask=row_mask_2d, other=0.0)
    q_f32 = q_raw.to(tl.float32)
    q_inv = tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1)[:, None] + EPS)
    tl.store(dst_q, (q_f32 * q_inv).to(q_raw.dtype), mask=row_mask_2d)


def gdp_unpack_and_l2norm_triton(
    mixed: torch.Tensor,
    *,
    num_householder: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    token_order: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack ``mixed [T, conv_dim]`` into dense L2-normalized Q/K and dense V.

    When ``token_order [T]`` is provided, rows are gathered into contiguous
    output order ``out[i] = unpack(mixed[token_order[i]])`` with zero extra
    HBM traffic (eliminating multi-request ``index_select`` copies).
    """
    num_tokens = mixed.shape[0]
    dtype = mixed.dtype
    device = mixed.device
    q_out = torch.empty((num_tokens, num_heads, head_k_dim), dtype=dtype, device=device)
    k_out = torch.empty(
        (num_tokens, num_householder, num_heads, head_k_dim),
        dtype=dtype,
        device=device,
    )
    v_out = torch.empty(
        (num_tokens, num_householder, num_heads, head_v_dim),
        dtype=dtype,
        device=device,
    )
    if num_tokens == 0:
        return q_out, k_out, v_out
    if mixed.stride(-1) != 1:
        mixed = mixed.contiguous()
    block_t = 16 if num_tokens >= 64 else 1
    num_warps = 8 if block_t >= 16 else 4
    grid = (triton.cdiv(num_tokens, block_t), num_heads)
    has_perm = token_order is not None
    _gdp_unpack_and_l2norm_kernel[grid](
        mixed,
        q_out,
        k_out,
        v_out,
        token_order if has_perm else mixed,
        num_tokens,
        mixed.stride(0),
        NUM_HOUSEHOLDER=num_householder,
        NUM_HEADS=num_heads,
        HEAD_K=head_k_dim,
        HEAD_V=head_v_dim,
        EPS=_L2NORM_EPS,
        BLOCK_T=block_t,
        HAS_PERM=has_perm,
        num_warps=num_warps,
    )
    return q_out, k_out, v_out


@triton.jit
def _gdp_gates_kernel(
    a_log_ptr,
    dt_bias_ptr,
    a_ptr,
    b_ptr,
    alpha_out_ptr,
    beta_out_ptr,
    token_order_ptr,
    g_clamp_value,
    stride_a: tl.int64,
    stride_b: tl.int64,
    num_tokens: tl.int64,
    NUM_HEADS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_PERM: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    FP32_TINY: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_H)
    row_mask = rows < num_tokens
    col_mask = cols < NUM_HEADS
    mask = row_mask[:, None] & col_mask[None, :]
    if HAS_PERM:
        src_rows = tl.load(token_order_ptr + rows, mask=row_mask, other=0).to(tl.int64)
    else:
        src_rows = rows

    a_log = tl.load(a_log_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    neg_exp_a_log = -libdevice.exp(a_log)

    a_raw = tl.load(
        a_ptr + src_rows[:, None] * stride_a + cols[None, :], mask=mask, other=0.0
    )
    a_val = a_raw.to(tl.float32)
    if HAS_CLAMP:
        bound = libdevice.expm1(g_clamp_value * libdevice.exp(-a_log))
        upper = libdevice.log(tl.maximum(bound, FP32_TINY)) - dt_bias
        clamped = tl.where(a_val == a_val, tl.minimum(a_val, upper[None, :]), a_val)
        a_val = clamped.to(a_raw.dtype).to(tl.float32)
    x = a_val + dt_bias[None, :]
    sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
    alpha = libdevice.exp(neg_exp_a_log[None, :] * sp)
    tl.store(
        alpha_out_ptr + rows[:, None] * NUM_HEADS + cols[None, :],
        alpha,
        mask=mask,
    )

    for slot in tl.static_range(NUM_HOUSEHOLDER):
        b_val = tl.load(
            b_ptr + src_rows[:, None] * stride_b + (slot * NUM_HEADS + cols)[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        beta = 1.0 / (1.0 + libdevice.exp(-b_val))
        out_rows = rows * NUM_HOUSEHOLDER + slot
        tl.store(
            beta_out_ptr + out_rows[:, None] * NUM_HEADS + cols[None, :],
            beta,
            mask=mask,
        )


def gdp_gates_triton(
    *,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    num_householder: int,
    token_order: torch.Tensor | None = None,
    g_clamp_value: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 ``alpha`` ``[T, H]`` and ``beta`` ``[T * n, H]``."""
    num_tokens = a.shape[0]
    num_heads = A_log.shape[0]
    alpha = torch.empty((num_tokens, num_heads), dtype=torch.float32, device=a.device)
    beta = torch.empty(
        (num_tokens * num_householder, num_heads),
        dtype=torch.float32,
        device=a.device,
    )
    if num_tokens == 0:
        return alpha, beta
    if a.stride(-1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    block_h = triton.next_power_of_2(num_heads)
    block_t = 16
    has_perm = token_order is not None
    has_clamp = g_clamp_value is not None
    _gdp_gates_kernel[(triton.cdiv(num_tokens, block_t),)](
        A_log,
        dt_bias,
        a,
        b,
        alpha,
        beta,
        token_order if has_perm else a,
        float(g_clamp_value) if has_clamp else 0.0,
        a.stride(0),
        b.stride(0),
        num_tokens,
        NUM_HEADS=num_heads,
        NUM_HOUSEHOLDER=num_householder,
        BLOCK_T=block_t,
        BLOCK_H=block_h,
        HAS_PERM=has_perm,
        HAS_CLAMP=has_clamp,
        FP32_TINY=_FP32_TINY,
        num_warps=4,
    )
    return alpha, beta


@triton.jit
def _gdp_scatter_split_output_kernel(
    first_ptr,
    second_ptr,
    token_order_ptr,
    out_ptr,
    cut: tl.int64,
    num_tokens: tl.int64,
    stride_first: tl.int64,
    stride_second: tl.int64,
    stride_out: tl.int64,
    NUM_HEADS: tl.constexpr,
    HEAD_V: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    dst_rows = tl.load(token_order_ptr + rows, mask=row_mask, other=0).to(tl.int64)
    offs_v = tl.arange(0, HEAD_V)[None, :]
    mask_2d = row_mask[:, None]
    is_first = rows < cut
    src_first = first_ptr + rows[:, None] * stride_first + h * HEAD_V + offs_v
    src_second = (
        second_ptr + (rows - cut)[:, None] * stride_second + h * HEAD_V + offs_v
    )
    v_first = tl.load(src_first, mask=(row_mask & is_first)[:, None], other=0.0)
    v_second = tl.load(src_second, mask=(row_mask & (~is_first))[:, None], other=0.0)
    val = tl.where(is_first[:, None], v_first, v_second)
    dst = out_ptr + dst_rows[:, None] * stride_out + h * HEAD_V + offs_v
    tl.store(dst, val, mask=mask_2d)


def gdp_scatter_split_output_triton(
    first: torch.Tensor,
    second: torch.Tensor,
    token_order: torch.Tensor,
) -> torch.Tensor:
    """Scatter split prefill outputs ``first [cut, H, V]`` and ``second [T-cut, H, V]``
    back to original token order ``out[token_order[i]] = cat(first, second)[i]`` in one launch.
    """
    cut = first.shape[0]
    num_tokens = cut + second.shape[0]
    num_heads, head_v = first.shape[1], first.shape[2]
    out = first.new_empty((num_tokens, num_heads, head_v))
    if num_tokens == 0:
        return out
    first_2d = first.reshape(cut, num_heads * head_v)
    second_2d = second.reshape(num_tokens - cut, num_heads * head_v)
    if first_2d.stride(-1) != 1:
        first_2d = first_2d.contiguous()
    if second_2d.stride(-1) != 1:
        second_2d = second_2d.contiguous()
    out_2d = out.view(num_tokens, num_heads * head_v)
    block_t = 16 if num_tokens >= 64 else 1
    grid = (triton.cdiv(num_tokens, block_t), num_heads)
    _gdp_scatter_split_output_kernel[grid](
        first_2d,
        second_2d,
        token_order,
        out_2d,
        cut,
        num_tokens,
        first_2d.stride(0),
        second_2d.stride(0),
        out_2d.stride(0),
        NUM_HEADS=num_heads,
        HEAD_V=head_v,
        BLOCK_T=block_t,
        num_warps=4,
    )
    return out
