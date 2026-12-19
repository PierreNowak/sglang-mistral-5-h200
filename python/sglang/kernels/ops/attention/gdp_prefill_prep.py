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

_L2NORM_EPS = 1e-6


@triton.jit
def _gdp_unpack_and_l2norm_kernel(
    mixed_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    num_tokens: tl.int64,
    stride_m: tl.int64,
    NUM_HOUSEHOLDER: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_K: tl.constexpr,
    HEAD_V: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = rows < num_tokens
    row_mask_2d = row_mask[:, None]

    v_total = NUM_HOUSEHOLDER * NUM_HEADS * HEAD_V
    k_total = NUM_HOUSEHOLDER * NUM_HEADS * HEAD_K
    m_base = mixed_ptr + rows[:, None] * stride_m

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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack ``mixed [T, conv_dim]`` into dense L2-normalized Q/K and dense V."""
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
    _gdp_unpack_and_l2norm_kernel[grid](
        mixed,
        q_out,
        k_out,
        v_out,
        num_tokens,
        mixed.stride(0),
        NUM_HOUSEHOLDER=num_householder,
        NUM_HEADS=num_heads,
        HEAD_K=head_k_dim,
        HEAD_V=head_v_dim,
        EPS=_L2NORM_EPS,
        BLOCK_T=block_t,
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
    stride_a: tl.int64,
    stride_b: tl.int64,
    num_tokens: tl.int64,
    NUM_HEADS: tl.constexpr,
    NUM_HOUSEHOLDER: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_t = tl.program_id(0).to(tl.int64)
    rows = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_H)
    row_mask = rows < num_tokens
    col_mask = cols < NUM_HEADS
    mask = row_mask[:, None] & col_mask[None, :]

    a_log = tl.load(a_log_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + cols, mask=col_mask, other=0.0).to(tl.float32)
    neg_exp_a_log = -libdevice.exp(a_log)

    a_val = tl.load(
        a_ptr + rows[:, None] * stride_a + cols[None, :], mask=mask, other=0.0
    ).to(tl.float32)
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
            b_ptr + rows[:, None] * stride_b + (slot * NUM_HEADS + cols)[None, :],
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
    _gdp_gates_kernel[(triton.cdiv(num_tokens, block_t),)](
        A_log,
        dt_bias,
        a,
        b,
        alpha,
        beta,
        a.stride(0),
        b.stride(0),
        num_tokens,
        NUM_HEADS=num_heads,
        NUM_HOUSEHOLDER=num_householder,
        BLOCK_T=block_t,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return alpha, beta
