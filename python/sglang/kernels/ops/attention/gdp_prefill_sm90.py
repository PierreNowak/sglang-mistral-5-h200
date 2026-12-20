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
# ==============================================================================
# Chunked recurrence & output Triton kernels adapted from flash-linear-attention
# (https://github.com/fla-org/flash-linear-attention, MIT License,
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang) and specialized for SM90 n=3 GDP.
"""SM90 chunked FLA-based Gated Delta Product (n=3) prefill kernels.

For slow-decay heads (alpha >= 0.995, present in 39/40 Mistral 5 Flash GDP
layers), FlashInfer's Cake backend falls back to a long serial recurrence
(~1.2 ms per 8K chunk). This 4-kernel chunked pipeline reduces the recurrence
to chunk-level state updates with BV=16 SM90 tiling (~607 us per 8K chunk,
~2.0x faster) while keeping exact varlen / non-zero initial state semantics.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import load_jit


@functools.lru_cache(maxsize=1)
def _jit_sm90_gdp_intra():
    return load_jit(
        "sm90_gdp_intra_n3",
        cuda_files=["attention/sm90_gdp_intra.cuh"],
        cuda_wrappers=[("run", "sglang::sm90_gdp_intra::run_intra_n3")],
        cuda_arch_policy="specific",
    )


@triton.jit
def _min_combine(a, b):
    return tl.minimum(a, b)


@triton.jit
def _gdp_fused_g_cumsum_varlen_kernel(
    alpha_ptr,
    g_cs_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    H: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    T_seq = eos - bos
    o = i_c * BT + tl.arange(0, BT)
    m = o < T_seq
    exp_pos = bos + o
    is_slot0 = (exp_pos % 3) == 0
    a = tl.load(alpha_ptr + (exp_pos // 3) * H + i_h, mask=m & is_slot0, other=1.0).to(
        tl.float32
    )
    a = tl.minimum(tl.maximum(a, 1e-38), 1.0)
    la = tl.where(m & is_slot0, tl.log(a), 0.0)
    g = tl.cumsum(la, axis=0)
    # Enforce exact IEEE-754 non-increasing monotonicity so g[i] - g[j] <= 0 for
    # all i > j (prevents parallel cumsum +1 ULP drift across zero-padded slots
    # from triggering safe_exp(x > 0) -> 0.0 in kkt_solve).
    g = tl.associative_scan(g, axis=0, combine_fn=_min_combine)
    tl.store(g_cs_ptr + exp_pos * H + i_h, g, mask=m)


@triton.jit(do_not_specialize=["T", "stride_init_state"])
def _sm90_chunk_h_bv16_kernel(
    k,
    v,
    w,
    v_new,
    g,
    h,
    initial_state,
    initial_state_indices,
    stride_init_state,
    cu_seqlens,
    chunk_offsets,
    T,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
):
    i_nh = tl.program_id(0)
    i_v = tl.program_id(1)
    i_n = i_nh // H
    i_h = i_nh % H
    bos = tl.load(cu_seqlens + i_n).to(tl.int32)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int32)
    T_seq = eos - bos
    if T_seq <= 0:
        return
    NT = tl.cdiv(T_seq, BT)
    boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    bos64 = bos.to(tl.int64)
    boh64 = boh.to(tl.int64)
    h += (boh64 * H + i_h) * (V * K)
    v += (bos64 * H + i_h) * V
    k += (bos64 * H + i_h) * K
    w += (bos64 * H + i_h) * K
    v_new += (bos64 * H + i_h) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = H * K
    stride_w = H * K
    idx = tl.load(initial_state_indices + i_n).to(tl.int64)
    valid = idx >= 0
    o_v = i_v * BV + tl.arange(0, BV)
    o_k = tl.arange(0, K)
    b_h = tl.zeros([BV, K], dtype=tl.float32)
    if valid:
        h0 = initial_state + idx * stride_init_state + i_h * (V * K)
        b_h = tl.load(h0 + o_v[:, None] * K + o_k[None, :]).to(tl.float32)
    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T_seq
        b_h_bf16 = b_h.to(tl.bfloat16)
        tl.store(
            h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k[None, :],
            b_h_bf16,
        )
        b_w = tl.load(
            w + o_t[:, None] * stride_w + o_k[None, :], mask=m_t[:, None], other=0.0
        )
        b_v = tl.load(
            v + o_t[:, None] * stride_v + o_v[None, :], mask=m_t[:, None], other=0.0
        ).to(tl.float32)
        b_v = b_v - tl.dot(b_w, tl.trans(b_h_bf16))
        tl.store(
            v_new + o_t[:, None] * stride_v + o_v[None, :],
            b_v.to(tl.bfloat16),
            mask=m_t[:, None],
        )
        last_idx = tl.minimum((i_t + 1) * BT, T_seq) - 1
        b_g_last = tl.load(g + (bos64 + last_idx) * H + i_h)
        b_g = tl.load(g + (bos64 + o_t) * H + i_h, mask=m_t, other=0.0)
        b_v_scaled = (b_v * tl.where(m_t, tl.exp(b_g_last - b_g), 0.0)[:, None]).to(
            tl.bfloat16
        )
        b_h = b_h * tl.exp(b_g_last)
        b_k = tl.load(
            k + o_t[:, None] * stride_k + o_k[None, :], mask=m_t[:, None], other=0.0
        )
        b_h = tl.dot(tl.trans(b_v_scaled), b_k, acc=b_h)
    if valid:
        ht = initial_state + idx * stride_init_state + i_h * (V * K)
        tl.store(ht + o_v[:, None] * K + o_k[None, :], b_h)


@triton.jit(do_not_specialize=["scale"])
def _gdp_n3_chunk_o_varlen_kernel(
    q_ptr,
    k_ptr,
    vn_ptr,
    h_ptr,
    g_ptr,
    o_ptr,
    cu_seqlens_ptr,
    chunk_indices_ptr,
    scale,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
):
    i_t = tl.program_id(0).to(tl.int64)
    i_h = tl.program_id(1).to(tl.int64)
    i_n = tl.load(chunk_indices_ptr + i_t * 2).to(tl.int64)
    i_c = tl.load(chunk_indices_ptr + i_t * 2 + 1).to(tl.int64)
    bos = tl.load(cu_seqlens_ptr + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens_ptr + i_n + 1).to(tl.int64)
    T_seq = eos - bos
    c_start = i_c * BT
    # bos is always a multiple of 3 (3 expanded steps per original token).
    first_off = (2 - (c_start % 3) + 3) % 3
    o_q_idx = tl.arange(0, 32)
    pos_in_c = first_off + o_q_idx * 3
    seq_pos = c_start + pos_in_c
    m_q = (pos_in_c < BT) & (seq_pos < T_seq)
    exp_q = bos + seq_pos
    orig_tok = exp_q // 3
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    o_c = tl.arange(0, BT)
    seq_c = c_start + o_c
    m_c = seq_c < T_seq
    exp_c = bos + seq_c
    b_q = tl.load(
        q_ptr + (orig_tok[:, None] * H + i_h) * K + o_k[None, :],
        mask=m_q[:, None],
        other=0.0,
    )
    b_h = tl.load(h_ptr + (i_t * H + i_h) * (V * K) + o_v[:, None] * K + o_k[None, :])
    b_k = tl.load(
        k_ptr + (exp_c[:, None] * H + i_h) * K + o_k[None, :],
        mask=m_c[:, None],
        other=0.0,
    )
    b_v = tl.load(
        vn_ptr + (exp_c[:, None] * H + i_h) * V + o_v[None, :],
        mask=m_c[:, None],
        other=0.0,
    )
    b_gq = tl.load(g_ptr + exp_q * H + i_h, mask=m_q, other=0.0)
    b_gc = tl.load(g_ptr + exp_c * H + i_h, mask=m_c, other=0.0)
    b_o = tl.dot(b_q, tl.trans(b_h)) * tl.exp(b_gq)[:, None]
    b_A = tl.dot(b_q, tl.trans(b_k))
    causal = (pos_in_c[:, None] >= o_c[None, :]) & m_q[:, None] & m_c[None, :]
    b_A = tl.where(
        causal, b_A * tl.exp(tl.where(causal, b_gq[:, None] - b_gc[None, :], -1e9)), 0.0
    )
    b_o = (b_o + tl.dot(b_A.to(b_v.dtype), b_v)) * scale
    tl.store(
        o_ptr + (orig_tok[:, None] * H + i_h) * V + o_v[None, :],
        b_o.to(o_ptr.dtype.element_ty),
        mask=m_q[:, None],
    )


def can_use_sm90_gdp_prefill(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor | None,
    use_qk_l2norm_in_kernel: bool,
    min_max_seqlen: int = 256,
) -> bool:
    if (
        use_qk_l2norm_in_kernel
        or cu_seqlens_cpu is None
        or not query.is_cuda
        or query.dtype != torch.bfloat16
        or key.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or alpha.dtype != torch.float32
        or beta.dtype != torch.float32
        or ssm_states.dtype != torch.float32
        or torch.cuda.is_current_stream_capturing()
    ):
        return False
    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    if n != 3 or head_k_dim != 128 or head_v_dim != 64 or num_tokens < min_max_seqlen:
        return False
    cu_list = cu_seqlens_cpu.tolist()
    if len(cu_list) < 2 or cu_list[-1] != num_tokens:
        return False
    max_len = 0
    for i in range(len(cu_list) - 1):
        sl = cu_list[i + 1] - cu_list[i]
        if sl > max_len:
            max_len = sl
    return max_len >= min_max_seqlen


def gdp_prefill_sm90_fla(
    *,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    cu_seqlens_cpu: torch.Tensor,
    on_before_chunk_h=None,
    on_after_chunk_h=None,
) -> torch.Tensor:
    """SM90 chunked FLA-based GDP prefill (n=3, K=128, V=64).

    Reads and writes ``ssm_states[cache_indices]`` in place and returns
    ``[num_tokens, num_heads, head_v_dim]`` BF16 output.
    """
    from sglang.kernels.ops.attention.fla.chunk_fwd import (
        chunk_gated_delta_rule_fwd_intra,
    )
    from sglang.srt.utils.device import async_h2d

    num_tokens, n, num_heads, head_k_dim = key.shape
    head_v_dim = value.shape[-1]
    assert n == 3 and head_k_dim == 128 and head_v_dim == 64
    dev = query.device
    BT = 64

    cu_list = cu_seqlens_cpu.tolist()
    num_seqs = len(cu_list) - 1
    cu_exp_list = [int(x) * 3 for x in cu_list]
    chunk_indices_flat: list[int] = []
    chunk_offsets_list = [0]
    for i_n in range(num_seqs):
        t_exp = cu_exp_list[i_n + 1] - cu_exp_list[i_n]
        nc = (t_exp + BT - 1) // BT
        for i_c in range(nc):
            chunk_indices_flat.append(i_n)
            chunk_indices_flat.append(i_c)
        chunk_offsets_list.append(chunk_offsets_list[-1] + nc)
    NT = chunk_offsets_list[-1]
    if NT == 0:
        return torch.empty(
            (num_tokens, num_heads, head_v_dim), dtype=query.dtype, device=dev
        )

    packed = async_h2d(
        cu_exp_list + chunk_offsets_list + chunk_indices_flat,
        dtype=torch.long,
        device=dev,
    )
    cu_exp = packed[: num_seqs + 1].contiguous()
    chunk_offsets = packed[num_seqs + 1 : 2 * (num_seqs + 1)].contiguous()
    chunk_indices = packed[2 * (num_seqs + 1) :].view(NT, 2).contiguous()

    Te = num_tokens * 3
    q_c = query.contiguous()
    k_c = key.reshape(Te, num_heads, head_k_dim).contiguous()
    v_c = value.reshape(Te, num_heads, head_v_dim).contiguous()
    a_c = alpha.contiguous()
    b_c = beta.reshape(Te, num_heads).contiguous()
    idx_c = cache_indices.to(torch.int32).contiguous()

    g_cs = torch.empty((Te, num_heads), dtype=torch.float32, device=dev)
    w = torch.empty_like(k_c)
    u = torch.empty_like(v_c)
    if (
        k_c.data_ptr() % 16 == 0
        and v_c.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
        and u.data_ptr() % 16 == 0
    ):
        _jit_sm90_gdp_intra().run(k_c, v_c, a_c, b_c, g_cs, w, u, cu_exp, chunk_indices)
    else:
        _gdp_fused_g_cumsum_varlen_kernel[(NT, num_heads)](
            a_c, g_cs, cu_exp, chunk_indices, H=num_heads, BT=BT, num_warps=2
        )
        w_t, u_t, _ = chunk_gated_delta_rule_fwd_intra(
            k=k_c.unsqueeze(0),
            v=v_c.unsqueeze(0),
            beta=b_c.unsqueeze(0),
            g=g_cs.unsqueeze(0),
            cu_seqlens=cu_exp,
            chunk_indices=chunk_indices,
            chunk_size=BT,
        )
        w = w_t.squeeze(0)
        u = u_t.squeeze(0)

    h = torch.empty(
        (NT, num_heads, head_v_dim, head_k_dim), dtype=torch.bfloat16, device=dev
    )
    v_new = torch.empty_like(v_c)
    if on_before_chunk_h is not None:
        on_before_chunk_h()
    _sm90_chunk_h_bv16_kernel[(num_seqs * num_heads, head_v_dim // 16)](
        k_c,
        u,
        w,
        v_new,
        g_cs,
        h,
        ssm_states,
        idx_c,
        ssm_states.stride(0),
        cu_exp,
        chunk_offsets,
        Te,
        H=num_heads,
        K=head_k_dim,
        V=head_v_dim,
        BT=BT,
        BV=16,
        num_warps=4,
        num_stages=4,
    )
    if on_after_chunk_h is not None:
        on_after_chunk_h()

    out = torch.empty(
        (num_tokens, num_heads, head_v_dim), dtype=query.dtype, device=dev
    )
    _gdp_n3_chunk_o_varlen_kernel[(NT, num_heads)](
        q_c,
        k_c,
        v_new,
        h,
        g_cs,
        out,
        cu_exp,
        chunk_indices,
        head_k_dim**-0.5,
        H=num_heads,
        K=head_k_dim,
        V=head_v_dim,
        BT=BT,
        num_warps=4,
        num_stages=3,
    )
    return out
