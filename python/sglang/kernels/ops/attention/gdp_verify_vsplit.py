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
"""SM90 V-split Triton kernel for small-batch Gated DeltaProduct (GDP) target verify.

FlashInfer's ``cake_gated_delta_product_mtp`` launches one CTA per ``(batch, head)``,
leaving H200's 132 SMs starved at low concurrency (e.g. 10 CTAs at C=1 TP=4 or 5 CTAs
at C=1 TP=8). Because each value column of the FP32 delta-rule state ``S[V, K]``
evolves independently, splitting ``V`` across ``V // BV`` CTAs increases SM occupancy
by 8x while preserving the exact per-column FP32 ``K`` reduction order.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_L2NORM_EPS = 1e-6
_VSPLIT_BV = 8
# Measured crossover on H200 (132 SMs) across H in {5, 10, 24}:
# V-split beats Cake by 1.44x-1.83x inside CUDA graphs for B * H <= 100.
_VSPLIT_MAX_BATCH_HEADS = 100


@triton.jit
def _gdp_verify_vsplit_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    b_ptr,
    a_log_ptr,
    dt_bias_ptr,
    pool_ptr,
    init_idx_ptr,
    ssm_idx_ptr,
    out_ptr,
    stride_q_b: tl.int64,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_k_b: tl.int64,
    stride_k_t: tl.int64,
    stride_k_n: tl.int64,
    stride_k_h: tl.int64,
    stride_v_b: tl.int64,
    stride_v_t: tl.int64,
    stride_v_n: tl.int64,
    stride_v_h: tl.int64,
    stride_a_b: tl.int64,
    stride_a_t: tl.int64,
    stride_b_b: tl.int64,
    stride_b_t: tl.int64,
    stride_b_n: tl.int64,
    stride_p_s: tl.int64,
    stride_p_h: tl.int64,
    stride_p_v: tl.int64,
    stride_idx_b: tl.int64,
    stride_o_b: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    scale,
    T_STEPS: tl.constexpr,
    N_HH: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    EPS: tl.constexpr,
):
    bid = tl.program_id(0).to(tl.int64)
    hid = tl.program_id(1).to(tl.int64)
    vid = tl.program_id(2).to(tl.int64)

    offs_v = vid * BV + tl.arange(0, BV)
    offs_k = tl.arange(0, K)

    init_slot = tl.load(init_idx_ptr + bid).to(tl.int64)
    if init_slot < 0:
        zeros = tl.zeros([BV], dtype=out_ptr.dtype.element_ty)
        for t in tl.static_range(T_STEPS):
            tl.store(
                out_ptr + bid * stride_o_b + t * stride_o_t + hid * stride_o_h + offs_v,
                zeros,
            )
        return

    s_ptrs = (
        pool_ptr
        + init_slot * stride_p_s
        + hid * stride_p_h
        + offs_v[:, None] * stride_p_v
        + offs_k[None, :]
    )
    state = tl.load(s_ptrs).to(tl.float32)

    neg_exp_a = -libdevice.exp(tl.load(a_log_ptr + hid).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + hid).to(tl.float32)

    for t in tl.static_range(T_STEPS):
        a_val = tl.load(a_ptr + bid * stride_a_b + t * stride_a_t + hid).to(tl.float32)
        x = a_val + dt_b
        sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        alpha = libdevice.exp(neg_exp_a * sp)
        state = state * alpha

        for s in tl.static_range(N_HH):
            k_raw = tl.load(
                k_ptr
                + bid * stride_k_b
                + t * stride_k_t
                + s * stride_k_n
                + hid * stride_k_h
                + offs_k
            ).to(tl.float32)
            k_vec = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + EPS)
            v_vec = tl.load(
                v_ptr
                + bid * stride_v_b
                + t * stride_v_t
                + s * stride_v_n
                + hid * stride_v_h
                + offs_v
            ).to(tl.float32)
            b_val = tl.load(
                b_ptr + bid * stride_b_b + t * stride_b_t + s * stride_b_n + hid
            ).to(tl.float32)
            beta = tl.sigmoid(b_val)
            kv_mem = tl.sum(state * k_vec[None, :], axis=1)
            delta = (v_vec - kv_mem) * beta
            state = state + delta[:, None] * k_vec[None, :]

        dst_slot = tl.load(ssm_idx_ptr + bid * stride_idx_b + t).to(tl.int64)
        if dst_slot >= 0:
            d_ptrs = (
                pool_ptr
                + dst_slot * stride_p_s
                + hid * stride_p_h
                + offs_v[:, None] * stride_p_v
                + offs_k[None, :]
            )
            tl.store(d_ptrs, state.to(pool_ptr.dtype.element_ty))

        q_raw = tl.load(
            q_ptr + bid * stride_q_b + t * stride_q_t + hid * stride_q_h + offs_k
        ).to(tl.float32)
        q_vec = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + EPS) * scale
        o_vec = tl.sum(state * q_vec[None, :], axis=1)
        tl.store(
            out_ptr + bid * stride_o_b + t * stride_o_t + hid * stride_o_h + offs_v,
            o_vec.to(out_ptr.dtype.element_ty),
        )


def can_use_gdp_verify_vsplit(
    *,
    batch: int,
    num_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    num_draft_tokens: int,
    pool: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
) -> bool:
    """Whether the SM90 V-split Triton kernel beats FlashInfer Cake for this shape."""
    return (
        query.is_cuda
        and batch > 0
        and batch * num_heads <= _VSPLIT_MAX_BATCH_HEADS
        and num_draft_tokens >= 1
        and head_k_dim in (64, 128)
        and head_v_dim % _VSPLIT_BV == 0
        and pool.ndim == 4
        and pool.stride(-1) == 1
        and query.stride(-1) == 1
        and key.stride(-1) == 1
        and value.stride(-1) == 1
    )


def gdp_verify_vsplit_triton(
    *,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    pool: torch.Tensor,
    initial_state_indices: torch.Tensor,
    ssm_state_indices: torch.Tensor,
) -> torch.Tensor:
    """Small-batch V-split GDP target verify matching ``cake_gated_delta_product_mtp``."""
    batch, num_draft_tokens, num_heads, head_k_dim = q.shape
    num_householder = k.shape[2]
    head_v_dim = v.shape[-1]
    out = torch.empty(
        (batch, num_draft_tokens, num_heads, head_v_dim),
        dtype=q.dtype,
        device=q.device,
    )
    if batch == 0:
        return out
    if a.stride(-1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    if ssm_state_indices.stride(-1) != 1:
        ssm_state_indices = ssm_state_indices.contiguous()
    if initial_state_indices.stride(0) != 1:
        initial_state_indices = initial_state_indices.contiguous()
    grid = (batch, num_heads, head_v_dim // _VSPLIT_BV)
    _gdp_verify_vsplit_kernel[grid](
        q,
        k,
        v,
        a,
        b,
        a_log,
        dt_bias,
        pool,
        initial_state_indices,
        ssm_state_indices,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        pool.stride(0),
        pool.stride(1),
        pool.stride(2),
        ssm_state_indices.stride(0),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        float(head_k_dim**-0.5),
        T_STEPS=num_draft_tokens,
        N_HH=num_householder,
        K=head_k_dim,
        BV=_VSPLIT_BV,
        EPS=_L2NORM_EPS,
        num_warps=4,
    )
    return out
