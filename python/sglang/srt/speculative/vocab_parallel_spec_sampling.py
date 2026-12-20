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
"""Cross-architecture (SM90/SM100+) exact vocab-parallel sharded draft sampling
and speculative target-verify rejection sampling (T >= 0, min_p >= 0, mixed greedy).

Eliminates all four 262K-vocab LM-head AllGathers per speculative decode step
(draft-extend, 2x draft steps, and target verify) and replaces them with tiny
fixed-size per-chunk reduction payloads (KB/rank instead of 10s of MB/rank)
exchanged via NVSwitch ``multimem.st`` (``triton_symm_mem_ag``) or NCCL fallback.

Bitwise cross-rank invariance (zero broadcast):
- All randomness comes from deterministic Philox-4x32-7 keyed solely by
  ``(req_seed[b], abs_pos[b] + slot, tag)`` and counter ``global_vocab_id``.
- Every cross-rank reduction merges chunks in fixed ``(rank, chunk)`` order
  with lowest-id tie-breaking and zero atomics.
- Stashes ``draft_shard`` of shape ``[B, K-1, V_s]`` instead of full-vocab
  FP32 ``draft_probs`` (4x-8x memory reduction per rank).
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TAG_DRAFT = 1
TAG_COIN = 2
TAG_RESID = 3
TAG_PFALLBACK = 4

# Trailing stats columns packed right after the v_pad shard logits in packed_shard layout:
# [m_q, z_q, a_xq, inv_t_q] (4 fp32 floats -> 16B aligned).
PACKED_DRAFT_STATS_COLS = 4
PACKED_DRAFT_LAYOUT_NAME = "packed_shard"

_PHILOX_M0 = tl.constexpr(0xD2511F53)
_PHILOX_M1 = tl.constexpr(0xCD9E8D57)
_PHILOX_W0 = tl.constexpr(0x9E3779B9)
_PHILOX_W1 = tl.constexpr(0xBB67AE85)


@triton.jit
def _philox4x32_7(c0, c1, k0, k1):
    """7-round Philox-4x32 returning 32-bit uniform word c0 (uint32)."""
    c0 = c0.to(tl.uint32)
    c1 = c1.to(tl.uint32)
    c2 = tl.zeros_like(c0)
    c3 = tl.zeros_like(c0)
    k0 = k0.to(tl.uint32)
    k1 = k1.to(tl.uint32)
    m0 = tl.full([], _PHILOX_M0, dtype=tl.uint32)
    m1 = tl.full([], _PHILOX_M1, dtype=tl.uint32)
    w0 = tl.full([], _PHILOX_W0, dtype=tl.uint32)
    w1 = tl.full([], _PHILOX_W1, dtype=tl.uint32)
    for _ in tl.static_range(7):
        p0 = c0.to(tl.uint64) * m0.to(tl.uint64)
        p1 = c2.to(tl.uint64) * m1.to(tl.uint64)
        lo0 = (p0 & 0xFFFFFFFF).to(tl.uint32)
        hi0 = (p0 >> 32).to(tl.uint32)
        lo1 = (p1 & 0xFFFFFFFF).to(tl.uint32)
        hi1 = (p1 >> 32).to(tl.uint32)
        c0 = hi1 ^ c1 ^ k0
        c1 = lo1
        c2 = hi0 ^ c3 ^ k1
        c3 = lo0
        k0 = k0 + w0
        k1 = k1 + w1
    return c0


@triton.jit
def _splitmix64(x):
    """Full-avalanche 64-bit SplitMix64 bijective mixer."""
    x = (x ^ (x >> 30)) * tl.full([], 0xBF58476D1CE4E5B9, dtype=tl.uint64)
    x = (x ^ (x >> 27)) * tl.full([], 0x94D049BB133111EB, dtype=tl.uint64)
    return x ^ (x >> 31)


@triton.jit
def _make_philox_key(seed_i64, pos_i64, tag_i32):
    """Chained non-commuting SplitMix64 key derivation from (seed, pos, tag).

    Distinct per-field additions + full avalanche prevent linear XOR cancellation
    (e.g. step == pos or swapping fields).
    """
    h = _splitmix64(
        seed_i64.to(tl.uint64) + tl.full([], 0x9E3779B97F4A7C15, dtype=tl.uint64)
    )
    h = _splitmix64(
        h ^ (pos_i64.to(tl.uint64) + tl.full([], 0xD1B54A32D192ED03, dtype=tl.uint64))
    )
    h = _splitmix64(
        h ^ (tag_i32.to(tl.uint64) + tl.full([], 0x94D049BB133111EB, dtype=tl.uint64))
    )
    k0 = (h & 0xFFFFFFFF).to(tl.uint32)
    k1 = (h >> 32).to(tl.uint32)
    return k0, k1


@triton.jit
def _u32_to_uniform_f32(u32):
    """Map uint32 -> float32 strictly inside [1e-7, 1 - 1e-7]."""
    u = (u32.to(tl.float32) + 0.5) * 2.3283064365386963e-10
    return tl.minimum(tl.maximum(u, 1e-7), 1.0 - 1e-7)


@triton.jit
def _philox_gumbel(k0, k1, gid):
    u32 = _philox4x32_7(gid, tl.zeros_like(gid), k0, k1)
    u = _u32_to_uniform_f32(u32)
    return -tl.log(-tl.log(u))


@triton.jit
def _philox_coin(seed_i64, pos_i64, tag_i32):
    k0, k1 = _make_philox_key(seed_i64, pos_i64, tag_i32)
    z = tl.full([], 0, dtype=tl.uint32)
    u32 = _philox4x32_7(z, z, k0, k1)
    return _u32_to_uniform_f32(u32)


@triton.jit
def _best_pair_reduce(scores, gids, BLOCK: tl.constexpr):
    """Argmax with deterministic lowest-gid tie-breaking over a 1D BLOCK tensor."""
    # Pack (ordered_f32_bits << 32) | (0xFFFFFFFF - gid) as int64 for exact tie-left max!
    s_clean = tl.where(scores == scores, scores, -float("inf")) + 0.0
    bits = s_clean.to(tl.int32, bitcast=True)
    ordered = tl.where(bits < 0, bits ^ 0x7FFFFFFF, bits).to(tl.int64)
    key = (ordered << 32) | (4294967295 - gids.to(tl.int64))
    key = tl.where(
        s_clean == -float("inf"),
        tl.full([BLOCK], -2139095041 << 32, dtype=tl.int64),
        key,
    )
    best_key = tl.max(key, axis=0)
    best_gid = (4294967295 - (best_key & 4294967295)).to(tl.int32)
    hi_bits = ((best_key >> 32) & 0xFFFFFFFF).to(tl.int32)
    best_bits = tl.where(hi_bits < 0, hi_bits ^ 0x7FFFFFFF, hi_bits)
    best_score = best_bits.to(tl.float32, bitcast=True)
    return best_score, best_gid


@triton.jit
def _load_eff_draft_seed(
    b,
    seeds_ptr,
    step_counter_ptr,
    draft_step,
    HAS_SEEDS: tl.constexpr,
):
    """Domain-separated draft seed (independent of verify's _load_eff_seed)."""
    if HAS_SEEDS:
        raw_seed = tl.load(seeds_ptr + b).to(tl.int64)
        is_seeded = raw_seed >= 0
    else:
        raw_seed = tl.full([], -1, dtype=tl.int64)
        is_seeded = tl.full([], False, dtype=tl.int1)
    step = tl.load(step_counter_ptr).to(tl.uint64)
    ds_u64 = tl.full([], 0, dtype=tl.uint64) + draft_step
    h = _splitmix64(step + tl.full([], 0x9E3779B97F4A7C15, dtype=tl.uint64))
    h = _splitmix64(
        h
        ^ (b.to(tl.uint64) + tl.full([], 0xBF58476D1CE4E5B9, dtype=tl.uint64))
        ^ (ds_u64 * tl.full([], 0x94D049BB133111EB, dtype=tl.uint64))
    )
    unseeded = h.to(tl.int64)
    return tl.where(is_seeded, raw_seed, unseeded), is_seeded


@triton.jit(
    do_not_specialize=[
        "stride_l_row",
        "stride_po_row",
        "v_valid",
        "v_pad",
        "v_start",
        "v_real",
        "slot_offset",
    ]
)
def _sharded_draft_sample_chunk_kernel(
    logits_ptr,
    stride_l_row,
    temps_ptr,
    top_ks_ptr,
    seeds_ptr,
    step_counter_ptr,
    pos_ptr,
    out_ptr,  # [B, C, 8] float32: (m, z, best_score, bitcast_f32(best_gid), best_a, 0, 0, 0)
    packed_out_ptr,  # [B, v_pad + 4] float32 (written when WRITE_PACKED=True)
    stride_po_row,
    v_valid,
    v_pad,
    v_start,
    v_real,
    slot_offset,
    C: tl.constexpr,
    CHUNK_SPAN: tl.constexpr,
    BLOCK: tl.constexpr,
    TAG_DRAFT_VAL: tl.constexpr,
    HAS_SEEDS: tl.constexpr = True,
    WRITE_PACKED: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    lo = c * CHUNK_SPAN
    hi_pad = tl.minimum(lo + CHUNK_SPAN, v_pad)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    top_k = tl.load(top_ks_ptr + b).to(tl.int32)
    is_greedy = (temp <= 1e-6) | (top_k == 1)
    inv_t = tl.where(is_greedy, 1.0, 1.0 / tl.where(temp > 1e-6, temp, 1.0))

    seed, is_seeded = _load_eff_draft_seed(
        b, seeds_ptr, step_counter_ptr, slot_offset, HAS_SEEDS=HAS_SEEDS
    )
    pos_val = tl.load(pos_ptr + b).to(tl.int64)
    slot_i64 = tl.full([], 0, dtype=tl.int64) + slot_offset
    eff_pos = tl.where(is_seeded, pos_val + slot_i64, slot_i64)
    k0, k1 = _make_philox_key(seed, eff_pos, tl.full([], TAG_DRAFT_VAL, dtype=tl.int32))

    m_acc = tl.full([], -float("inf"), dtype=tl.float32)
    z_acc = tl.full([], 0.0, dtype=tl.float32)
    best_s = tl.full([], -float("inf"), dtype=tl.float32)
    best_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)
    best_a = tl.full([], -float("inf"), dtype=tl.float32)

    row_ptr = logits_ptr + b * stride_l_row
    po_row_ptr = packed_out_ptr + b * stride_po_row
    for off in range(lo, hi_pad, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        gid = v_start + cols
        pad_mask = cols < hi_pad
        valid_mask = pad_mask & (cols < v_valid) & (gid < v_real)
        raw = tl.load(row_ptr + cols, mask=valid_mask, other=-float("inf")).to(
            tl.float32
        )
        raw = tl.where(raw == raw, raw, -float("inf"))
        if WRITE_PACKED:
            tl.store(
                po_row_ptr + cols,
                tl.where(valid_mask, raw, -float("inf")),
                mask=pad_mask,
            )
        a = tl.where(valid_mask, raw * inv_t, -float("inf"))

        t_max = tl.max(a, axis=0)
        m_new = tl.maximum(m_acc, t_max)
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        z_acc = z_acc * tl.exp(m_acc - m_safe) + tl.sum(
            tl.where(valid_mask, tl.exp(a - m_safe), 0.0), axis=0
        )
        m_acc = m_new

        gumbel = tl.where(is_greedy, 0.0, _philox_gumbel(k0, k1, gid))
        s = tl.where(valid_mask, a + gumbel, -float("inf"))
        ts, tgid = _best_pair_reduce(s, gid, BLOCK=BLOCK)
        better = (ts > best_s) | ((ts == best_s) & (tgid < best_gid))
        if better:
            best_s = ts
            best_gid = tgid
            # Fetch raw `a` of tgid directly from this tile (exact!)
            ta = tl.sum(tl.where(gid == tgid, a, 0.0), axis=0)
            best_a = ta

    out_base = out_ptr + (b * C + c) * 8
    tl.store(out_base + 0, m_acc)
    tl.store(out_base + 1, z_acc)
    tl.store(out_base + 2, best_s)
    tl.store(out_base + 3, best_gid.to(tl.float32, bitcast=True))
    tl.store(out_base + 4, best_a)
    tl.store(out_base + 5, 0.0)
    tl.store(out_base + 6, 0.0)
    tl.store(out_base + 7, 0.0)


@triton.jit(do_not_specialize=["stride_rank", "stride_b", "stride_qs_b"])
def _sharded_draft_merge_kernel(
    gathered_ptr,  # [TP, B, C, 8] float32 (rank-major)
    stride_rank,
    stride_b,
    temps_ptr,
    top_ks_ptr,
    out_token_ptr,  # [B] int64
    out_topk_p_ptr,  # [B] float32 (optional, written when WRITE_TOPK_P=True)
    out_q_stats_ptr,  # [B, >=3] float32: (M_q, Z_q, a_x[, inv_t])
    stride_qs_b,
    TP: tl.constexpr,
    C: tl.constexpr,
    WRITE_TOPK_P: tl.constexpr = False,
    WRITE_INV_T: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    m_g = tl.full([], -float("inf"), dtype=tl.float32)
    z_g = tl.full([], 0.0, dtype=tl.float32)
    best_s = tl.full([], -float("inf"), dtype=tl.float32)
    best_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)
    best_a = tl.full([], -float("inf"), dtype=tl.float32)

    for r in tl.static_range(TP):
        for c in tl.static_range(C):
            base = gathered_ptr + r * stride_rank + b * stride_b + c * 8
            mc = tl.load(base + 0)
            zc = tl.load(base + 1)
            sc = tl.load(base + 2)
            gid_f = tl.load(base + 3)
            ac = tl.load(base + 4)
            gidc = gid_f.to(tl.int32, bitcast=True)

            m_new = tl.maximum(m_g, mc)
            m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
            z_g = z_g * tl.exp(m_g - m_safe) + zc * tl.exp(mc - m_safe)
            m_g = m_new

            better = (sc > best_s) | ((sc == best_s) & (gidc < best_gid))
            best_s = tl.where(better, sc, best_s)
            best_gid = tl.where(better, gidc, best_gid)
            best_a = tl.where(better, ac, best_a)

    # Guard against all-inf degenerate row (clamp to valid token 0).
    safe_gid = tl.where(best_gid == 0x7FFFFFFF, 0, best_gid)
    tl.store(out_token_ptr + b, safe_gid.to(tl.int64))
    qs = out_q_stats_ptr + b * stride_qs_b
    tl.store(qs + 0, m_g)
    tl.store(qs + 1, z_g)
    tl.store(qs + 2, best_a)
    if WRITE_TOPK_P:
        # Exact op sequence matching _compute_accept_pos.
        q_x = tl.where(
            z_g > 0.0,
            tl.exp(best_a - m_g) / tl.where(z_g > 0.0, z_g, 1.0),
            0.0,
        )
        tl.store(out_topk_p_ptr + b, q_x)
    if WRITE_INV_T:
        temp = tl.load(temps_ptr + b).to(tl.float32)
        top_k = tl.load(top_ks_ptr + b).to(tl.int32)
        is_greedy = (temp <= 1e-6) | (top_k == 1)
        inv_t = tl.where(is_greedy, 1.0, 1.0 / tl.where(temp > 1e-6, temp, 1.0))
        tl.store(qs + 3, inv_t)


@triton.jit(
    do_not_specialize=["stride_tl_row", "stride_dt_b", "v_shard", "v_start", "v_real"]
)
def _verify_r1_chunk_kernel(
    target_logits_ptr,  # [B*K, V_s]
    stride_tl_row,
    draft_tokens_ptr,  # [B, K-1] int64 or int32
    stride_dt_b,
    temps_ptr,  # [B]
    top_ks_ptr,  # [B]
    out_ptr,  # [B*K, C1, 4] f32: (m_p, argmax_val, bitcast_f32(argmax_gid), a_x)
    v_shard,
    v_start,
    v_real,
    K: tl.constexpr,
    C1: tl.constexpr,
    CHUNK_SPAN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    b = row // K
    slot = row % K

    temp = tl.load(temps_ptr + b).to(tl.float32)
    top_k = tl.load(top_ks_ptr + b).to(tl.int32)
    is_greedy = (temp <= 1e-6) | (top_k == 1)
    inv_t = tl.where(is_greedy, 1.0, 1.0 / tl.where(temp > 1e-6, temp, 1.0))

    lo = c * CHUNK_SPAN
    hi = tl.minimum(lo + CHUNK_SPAN, v_shard)
    row_ptr = target_logits_ptr + row * stride_tl_row

    m_acc = tl.full([], -float("inf"), dtype=tl.float32)
    best_v = tl.full([], -float("inf"), dtype=tl.float32)
    best_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)

    for off in range(lo, hi, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        gid = v_start + cols
        mask = (cols < hi) & (gid < v_real)
        raw = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        raw = tl.where(raw == raw, raw, -float("inf"))
        a = tl.where(mask, raw * inv_t, -float("inf"))
        m_acc = tl.maximum(m_acc, tl.max(a, axis=0))
        tv, tgid = _best_pair_reduce(a, gid, BLOCK=BLOCK)
        better = (tv > best_v) | ((tv == best_v) & (tgid < best_gid))
        best_v = tl.where(better, tv, best_v)
        best_gid = tl.where(better, tgid, best_gid)

    a_x = tl.full([], -float("inf"), dtype=tl.float32)
    if slot < K - 1:
        x_id = tl.load(draft_tokens_ptr + b * stride_dt_b + slot).to(tl.int32)
        x_loc = x_id - v_start
        if (x_id >= 0) & (x_loc >= lo) & (x_loc < hi) & (x_id < v_real):
            rx = tl.load(row_ptr + x_loc).to(tl.float32)
            rx = tl.where(rx == rx, rx, -float("inf"))
            a_x = rx * inv_t

    out_base = out_ptr + (row * C1 + c) * 4
    tl.store(out_base + 0, m_acc)
    tl.store(out_base + 1, best_v)
    tl.store(out_base + 2, best_gid.to(tl.float32, bitcast=True))
    tl.store(out_base + 3, a_x)


@triton.jit
def _merge_r1_row(
    g1_ptr, stride_rank, stride_row, row, TP: tl.constexpr, C1: tl.constexpr
):
    m_p = tl.full([], -float("inf"), dtype=tl.float32)
    best_v = tl.full([], -float("inf"), dtype=tl.float32)
    best_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)
    a_x = tl.full([], -float("inf"), dtype=tl.float32)
    for r in tl.static_range(TP):
        for c in tl.static_range(C1):
            base = g1_ptr + r * stride_rank + row * stride_row + c * 4
            mc = tl.load(base + 0)
            vc = tl.load(base + 1)
            gidc = tl.load(base + 2).to(tl.int32, bitcast=True)
            axc = tl.load(base + 3)
            m_p = tl.maximum(m_p, mc)
            better = (vc > best_v) | ((vc == best_v) & (gidc < best_gid))
            best_v = tl.where(better, vc, best_v)
            best_gid = tl.where(better, gidc, best_gid)
            a_x = tl.maximum(a_x, axc)
    return m_p, best_gid, a_x


@triton.jit(
    do_not_specialize=[
        "stride_tl_row",
        "stride_g1_rank",
        "stride_g1_row",
        "v_shard",
        "v_start",
        "v_real",
    ]
)
def _verify_r2_chunk_kernel(
    target_logits_ptr,  # [B*K, V_s]
    stride_tl_row,
    g1_ptr,  # [TP, B*K, C1, 4]
    stride_g1_rank,
    stride_g1_row,
    temps_ptr,
    top_ks_ptr,
    min_ps_ptr,
    out_z_ptr,  # [B*(K-1), C2] f32
    v_shard,
    v_start,
    v_real,
    K: tl.constexpr,
    TP: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    CHUNK_SPAN: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_MIN_P: tl.constexpr = True,
):
    idx = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)
    b = idx // (K - 1)
    slot = idx % (K - 1)
    row = b * K + slot

    temp = tl.load(temps_ptr + b).to(tl.float32)
    top_k = tl.load(top_ks_ptr + b).to(tl.int32)
    is_greedy = (temp <= 1e-6) | (top_k == 1)
    if is_greedy:
        tl.store(out_z_ptr + idx * C2 + c, 1.0)
        return

    inv_t = 1.0 / temp
    if HAS_MIN_P:
        min_p = tl.load(min_ps_ptr + b).to(tl.float32)
    else:
        min_p = tl.full([], 0.0, dtype=tl.float32)
    m_p, _, _ = _merge_r1_row(g1_ptr, stride_g1_rank, stride_g1_row, row, TP=TP, C1=C1)
    thr = tl.where(
        min_p > 0.0, m_p + tl.log(tl.where(min_p > 0.0, min_p, 1.0)), -float("inf")
    )

    lo = c * CHUNK_SPAN
    hi = tl.minimum(lo + CHUNK_SPAN, v_shard)
    row_ptr = target_logits_ptr + row * stride_tl_row

    z_acc = tl.full([], 0.0, dtype=tl.float32)
    for off in range(lo, hi, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        gid = v_start + cols
        mask = (cols < hi) & (gid < v_real)
        raw = tl.load(row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        raw = tl.where(raw == raw, raw, -float("inf"))
        a = tl.where(mask, raw * inv_t, -float("inf"))
        keep = mask & (a >= thr)
        z_acc += tl.sum(tl.where(keep, tl.exp(a - m_p), 0.0), axis=0)

    tl.store(out_z_ptr + idx * C2 + c, z_acc)


@triton.jit
def _compute_accept_pos(
    b,
    g1_ptr,
    stride_g1_rank,
    stride_g1_row,
    g2_ptr,
    stride_g2_rank,
    stride_g2_row,
    q_stats_ptr,  # [B, K-1, 3] (when DRAFT_IS_PROBS=False)
    stride_qs_b,
    stride_qs_s,
    draft_probs_ptr,  # [B, K-1, V] (when DRAFT_IS_PROBS=True)
    stride_dp_b,
    stride_dp_s,
    draft_tokens_ptr,  # [B, K-1]
    stride_dt_b,
    v_real,
    is_greedy,
    min_p,
    seed,
    pos,
    K: tl.constexpr,
    TP: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    TAG_COIN_VAL: tl.constexpr,
    DRAFT_IS_PROBS: tl.constexpr = False,
):
    """Deterministically compute first rejection slot j in 0..K-1, plus row-j stats."""
    j = tl.full([], K - 1, dtype=tl.int32)
    still_acc = tl.full([], True, dtype=tl.int1)
    j_mp = tl.full([], -float("inf"), dtype=tl.float32)
    j_zp = tl.full([], 1.0, dtype=tl.float32)
    j_mq = tl.full([], -float("inf"), dtype=tl.float32)
    j_zq = tl.full([], 1.0, dtype=tl.float32)
    j_argmax = tl.full([], 0, dtype=tl.int32)

    for s in tl.static_range(K - 1):
        row = b * K + s
        m_p, argmax_gid, a_xp = _merge_r1_row(
            g1_ptr, stride_g1_rank, stride_g1_row, row, TP=TP, C1=C1
        )
        # Sum Z_p over fixed (rank, chunk) order
        idx = b * (K - 1) + s
        z_p = tl.full([], 0.0, dtype=tl.float32)
        for r in tl.static_range(TP):
            for c in tl.static_range(C2):
                z_p += tl.load(g2_ptr + r * stride_g2_rank + idx * stride_g2_row + c)

        x_id = tl.load(draft_tokens_ptr + b * stride_dt_b + s).to(tl.int32)
        if DRAFT_IS_PROBS:
            m_q = tl.full([], 0.0, dtype=tl.float32)
            z_q = tl.full([], 1.0, dtype=tl.float32)
            a_xq = tl.full([], 0.0, dtype=tl.float32)
        else:
            qs = q_stats_ptr + b * stride_qs_b + s * stride_qs_s
            m_q = tl.load(qs + 0)
            z_q = tl.load(qs + 1)
            a_xq = tl.load(qs + 2)

        if is_greedy:
            acc_s = x_id == argmax_gid
        else:
            thr = tl.where(
                min_p > 0.0,
                m_p + tl.log(tl.where(min_p > 0.0, min_p, 1.0)),
                -float("inf"),
            )
            p_x = tl.where(
                (a_xp >= thr) & (z_p > 0.0),
                tl.exp(a_xp - m_p) / tl.where(z_p > 0.0, z_p, 1.0),
                0.0,
            )
            if DRAFT_IS_PROBS:
                x_valid = (x_id >= 0) & (x_id < v_real)
                x_safe = tl.where(x_valid, x_id, 0)
                q_x = tl.where(
                    x_valid,
                    tl.load(
                        draft_probs_ptr + b * stride_dp_b + s * stride_dp_s + x_safe
                    ).to(tl.float32),
                    0.0,
                )
                q_is_prob = (q_x > 0.0) & (q_x <= 1.0)
                u = _philox_coin(
                    seed, pos + s, tl.full([], TAG_COIN_VAL, dtype=tl.int32)
                )
                acc_s = q_is_prob & ((u * q_x) < p_x)
            else:
                q_x = tl.where(
                    z_q > 0.0,
                    tl.exp(a_xq - m_q) / tl.where(z_q > 0.0, z_q, 1.0),
                    0.0,
                )
                u = _philox_coin(
                    seed, pos + s, tl.full([], TAG_COIN_VAL, dtype=tl.int32)
                )
                acc_s = (u * q_x) < p_x

        first_rej = still_acc & (~acc_s)
        j = tl.where(first_rej, tl.full([], s, dtype=tl.int32), j)
        j_mp = tl.where(first_rej, m_p, j_mp)
        j_zp = tl.where(first_rej, z_p, j_zp)
        j_mq = tl.where(first_rej, m_q, j_mq)
        j_zq = tl.where(first_rej, z_q, j_zq)
        j_argmax = tl.where(first_rej, argmax_gid, j_argmax)
        still_acc = still_acc & acc_s

    # Bonus slot K-1 if all K-1 drafts accepted
    row_b = b * K + (K - 1)
    mp_b, argmax_b, _ = _merge_r1_row(
        g1_ptr, stride_g1_rank, stride_g1_row, row_b, TP=TP, C1=C1
    )
    j_mp = tl.where(still_acc, mp_b, j_mp)
    j_argmax = tl.where(still_acc, argmax_b, j_argmax)
    return j, j_mp, j_zp, j_mq, j_zq, j_argmax


@triton.jit
def _load_eff_seed(
    b, seeds_ptr, step_counter_ptr, req_ids_ptr, HAS_SEEDS: tl.constexpr
):
    if HAS_SEEDS:
        return tl.load(seeds_ptr + b).to(tl.int64)
    step = tl.load(step_counter_ptr).to(tl.uint64)
    rid = tl.load(req_ids_ptr + b).to(tl.uint64)
    h = _splitmix64(step + tl.full([], 0x517CC1B727220A95, dtype=tl.uint64))
    h = _splitmix64(h ^ (rid + tl.full([], 0x2545F4914F6CDD1D, dtype=tl.uint64)))
    return h.to(tl.int64)


@triton.jit(
    do_not_specialize=[
        "stride_tl_row",
        "stride_ds_b",
        "stride_ds_s",
        "stride_g1_rank",
        "stride_g1_row",
        "stride_g2_rank",
        "stride_g2_row",
        "stride_qs_b",
        "stride_qs_s",
        "stride_dt_b",
        "v_shard",
        "v_start",
        "v_real",
    ]
)
def _verify_r3_chunk_kernel(
    target_logits_ptr,  # [B*K, V_s]
    stride_tl_row,
    draft_shards_ptr,  # [B, K-1, V_s] (or [B, K-1, V] when DRAFT_IS_PROBS=True)
    stride_ds_b,
    stride_ds_s,
    g1_ptr,
    stride_g1_rank,
    stride_g1_row,
    g2_ptr,
    stride_g2_rank,
    stride_g2_row,
    q_stats_ptr,
    stride_qs_b,
    stride_qs_s,
    draft_tokens_ptr,
    stride_dt_b,
    temps_ptr,
    top_ks_ptr,
    min_ps_ptr,
    seeds_ptr,
    step_counter_ptr,
    req_ids_ptr,
    pos_ptr,
    out_r3_ptr,  # [B, C3, 4] f32: (res_s, bitcast(res_id), pf_s, bitcast(pf_id))
    v_shard,
    v_start,
    v_real,
    K: tl.constexpr,
    TP: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    C3: tl.constexpr,
    CHUNK_SPAN: tl.constexpr,
    BLOCK: tl.constexpr,
    TAG_COIN_VAL: tl.constexpr,
    TAG_RESID_VAL: tl.constexpr,
    TAG_PF_VAL: tl.constexpr,
    HAS_MIN_P: tl.constexpr = True,
    HAS_SEEDS: tl.constexpr = True,
    DRAFT_IS_PROBS: tl.constexpr = False,
    USE_Q_INV_T: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1)

    temp = tl.load(temps_ptr + b).to(tl.float32)
    top_k = tl.load(top_ks_ptr + b).to(tl.int32)
    if HAS_MIN_P:
        min_p = tl.load(min_ps_ptr + b).to(tl.float32)
    else:
        min_p = tl.full([], 0.0, dtype=tl.float32)
    seed = _load_eff_seed(
        b, seeds_ptr, step_counter_ptr, req_ids_ptr, HAS_SEEDS=HAS_SEEDS
    )
    pos = tl.load(pos_ptr + b).to(tl.int64)
    is_greedy = (temp <= 1e-6) | (top_k == 1)

    j, j_mp, j_zp, j_mq, j_zq, j_argmax = _compute_accept_pos(
        b,
        g1_ptr,
        stride_g1_rank,
        stride_g1_row,
        g2_ptr,
        stride_g2_rank,
        stride_g2_row,
        q_stats_ptr,
        stride_qs_b,
        stride_qs_s,
        draft_shards_ptr,
        stride_ds_b,
        stride_ds_s,
        draft_tokens_ptr,
        stride_dt_b,
        v_real,
        is_greedy,
        min_p,
        seed,
        pos,
        K=K,
        TP=TP,
        C1=C1,
        C2=C2,
        TAG_COIN_VAL=TAG_COIN_VAL,
        DRAFT_IS_PROBS=DRAFT_IS_PROBS,
    )

    out_base = out_r3_ptr + (b * C3 + c) * 4
    if is_greedy:
        gid_f = j_argmax.to(tl.float32, bitcast=True)
        tl.store(out_base + 0, -float("inf"))
        tl.store(out_base + 1, gid_f)
        tl.store(out_base + 2, 0.0)
        tl.store(out_base + 3, gid_f)
        return

    inv_t = 1.0 / temp
    thr = tl.where(
        min_p > 0.0, j_mp + tl.log(tl.where(min_p > 0.0, min_p, 1.0)), -float("inf")
    )
    inv_zp = tl.where(j_zp > 0.0, 1.0 / tl.where(j_zp > 0.0, j_zp, 1.0), 0.0)
    z_q_safe = tl.where(j_zq > 0.0, j_zq, 1.0)
    has_zq = j_zq > 0.0

    is_bonus = j == (K - 1)
    j64 = j.to(tl.int64)
    t_row_ptr = target_logits_ptr + (b * K + j64) * stride_tl_row
    # Clamp slot for draft shard pointer (never dereferenced when is_bonus)
    d_slot = tl.minimum(j64, K - 2)
    if USE_Q_INV_T and not DRAFT_IS_PROBS:
        inv_t_q = tl.load(q_stats_ptr + b * stride_qs_b + d_slot * stride_qs_s + 3)
    else:
        inv_t_q = inv_t
    if DRAFT_IS_PROBS:
        d_row_ptr = draft_shards_ptr + b * stride_ds_b + d_slot * stride_ds_s + v_start
    else:
        d_row_ptr = draft_shards_ptr + b * stride_ds_b + d_slot * stride_ds_s

    kr0, kr1 = _make_philox_key(
        seed, pos + j64, tl.full([], TAG_RESID_VAL, dtype=tl.int32)
    )
    kp0, kp1 = _make_philox_key(
        seed, pos + j64, tl.full([], TAG_PF_VAL, dtype=tl.int32)
    )

    lo = c * CHUNK_SPAN
    hi = tl.minimum(lo + CHUNK_SPAN, v_shard)

    res_best_s = tl.full([], -float("inf"), dtype=tl.float32)
    res_best_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)
    pf_best_s = tl.full([], -float("inf"), dtype=tl.float32)
    pf_best_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)

    for off in range(lo, hi, BLOCK):
        cols = off + tl.arange(0, BLOCK)
        gid = v_start + cols
        mask = (cols < hi) & (gid < v_real)
        raw_p = tl.load(t_row_ptr + cols, mask=mask, other=-float("inf")).to(tl.float32)
        raw_p = tl.where(raw_p == raw_p, raw_p, -float("inf"))
        a_p = tl.where(mask, raw_p * inv_t, -float("inf"))
        keep_p = mask & (a_p >= thr)

        # Plain-p Gumbel (used for bonus token AND empty-residual fallback)
        gp = _philox_gumbel(kp0, kp1, gid)
        pf_s = tl.where(keep_p, (a_p - j_mp) + gp, -float("inf"))
        tps, tpgid = _best_pair_reduce(pf_s, gid, BLOCK=BLOCK)
        pb = (tps > pf_best_s) | ((tps == pf_best_s) & (tpgid < pf_best_gid))
        pf_best_s = tl.where(pb, tps, pf_best_s)
        pf_best_gid = tl.where(pb, tpgid, pf_best_gid)

        if not is_bonus:
            p_v = tl.where(keep_p, tl.exp(a_p - j_mp) * inv_zp, 0.0)
            if DRAFT_IS_PROBS:
                q_raw = tl.load(d_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
                q_v = tl.where(mask & (q_raw >= 0.0) & (q_raw <= 1.0), q_raw, 0.0)
            else:
                raw_q = tl.load(d_row_ptr + cols, mask=mask, other=-float("inf")).to(
                    tl.float32
                )
                raw_q = tl.where(raw_q == raw_q, raw_q, -float("inf"))
                a_q = tl.where(mask, raw_q * inv_t_q, -float("inf"))
                q_v = tl.where(mask & has_zq, tl.exp(a_q - j_mq) / z_q_safe, 0.0)
            res_v = p_v - q_v
            pos_res = mask & (res_v > 0.0)
            gr = _philox_gumbel(kr0, kr1, gid)
            rs = tl.where(
                pos_res, tl.log(tl.where(pos_res, res_v, 1.0)) + gr, -float("inf")
            )
            trs, trgid = _best_pair_reduce(rs, gid, BLOCK=BLOCK)
            rb = (trs > res_best_s) | ((trs == res_best_s) & (trgid < res_best_gid))
            res_best_s = tl.where(rb, trs, res_best_s)
            res_best_gid = tl.where(rb, trgid, res_best_gid)

    tl.store(out_base + 0, res_best_s)
    tl.store(out_base + 1, res_best_gid.to(tl.float32, bitcast=True))
    tl.store(out_base + 2, pf_best_s)
    tl.store(out_base + 3, pf_best_gid.to(tl.float32, bitcast=True))


@triton.jit(
    do_not_specialize=[
        "stride_g1_rank",
        "stride_g1_row",
        "stride_g2_rank",
        "stride_g2_row",
        "stride_g3_rank",
        "stride_g3_b",
        "stride_qs_b",
        "stride_qs_s",
        "stride_dp_b",
        "stride_dp_s",
        "stride_dt_b",
        "stride_ri_b",
        "stride_ai_b",
        "v_real",
    ]
)
def _verify_finalize_kernel(
    g1_ptr,
    stride_g1_rank,
    stride_g1_row,
    g2_ptr,
    stride_g2_rank,
    stride_g2_row,
    g3_ptr,  # [TP, B, C3, 4]
    stride_g3_rank,
    stride_g3_b,
    q_stats_ptr,
    stride_qs_b,
    stride_qs_s,
    draft_probs_ptr,
    stride_dp_b,
    stride_dp_s,
    draft_tokens_ptr,  # [B, K-1]
    stride_dt_b,
    retrieve_idx_ptr,  # [B, K] (when HAS_RETRIEVE_IDX=True)
    stride_ri_b,
    temps_ptr,
    top_ks_ptr,
    min_ps_ptr,
    seeds_ptr,
    step_counter_ptr,
    req_ids_ptr,
    pos_ptr,
    predict_ptr,  # [B*K] int32
    accept_lens_ptr,  # [B] int32
    num_correct_ptr,  # [B] int32 (optional, same as accept_lens - 1)
    accept_index_ptr,  # [B, K] int32
    stride_ai_b,
    v_real,
    K: tl.constexpr,
    TP: tl.constexpr,
    C1: tl.constexpr,
    C2: tl.constexpr,
    C3: tl.constexpr,
    TAG_COIN_VAL: tl.constexpr,
    HAS_MIN_P: tl.constexpr = True,
    HAS_SEEDS: tl.constexpr = True,
    DRAFT_IS_PROBS: tl.constexpr = False,
    HAS_RETRIEVE_IDX: tl.constexpr = False,
    WRITE_NUM_CORRECT: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    temp = tl.load(temps_ptr + b).to(tl.float32)
    top_k = tl.load(top_ks_ptr + b).to(tl.int32)
    if HAS_MIN_P:
        min_p = tl.load(min_ps_ptr + b).to(tl.float32)
    else:
        min_p = tl.full([], 0.0, dtype=tl.float32)
    seed = _load_eff_seed(
        b, seeds_ptr, step_counter_ptr, req_ids_ptr, HAS_SEEDS=HAS_SEEDS
    )
    pos = tl.load(pos_ptr + b).to(tl.int64)
    is_greedy = (temp <= 1e-6) | (top_k == 1)

    j, _, _, _, _, j_argmax = _compute_accept_pos(
        b,
        g1_ptr,
        stride_g1_rank,
        stride_g1_row,
        g2_ptr,
        stride_g2_rank,
        stride_g2_row,
        q_stats_ptr,
        stride_qs_b,
        stride_qs_s,
        draft_probs_ptr,
        stride_dp_b,
        stride_dp_s,
        draft_tokens_ptr,
        stride_dt_b,
        v_real,
        is_greedy,
        min_p,
        seed,
        pos,
        K=K,
        TP=TP,
        C1=C1,
        C2=C2,
        TAG_COIN_VAL=TAG_COIN_VAL,
        DRAFT_IS_PROBS=DRAFT_IS_PROBS,
    )

    if is_greedy:
        final_tok = j_argmax
    else:
        res_s = tl.full([], -float("inf"), dtype=tl.float32)
        res_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)
        pf_s = tl.full([], -float("inf"), dtype=tl.float32)
        pf_gid = tl.full([], 0x7FFFFFFF, dtype=tl.int32)
        for r in tl.static_range(TP):
            for c in tl.static_range(C3):
                base = g3_ptr + r * stride_g3_rank + b * stride_g3_b + c * 4
                rs = tl.load(base + 0)
                rgid = tl.load(base + 1).to(tl.int32, bitcast=True)
                ps = tl.load(base + 2)
                pgid = tl.load(base + 3).to(tl.int32, bitcast=True)
                rb = (rs > res_s) | ((rs == res_s) & (rgid < res_gid))
                res_s = tl.where(rb, rs, res_s)
                res_gid = tl.where(rb, rgid, res_gid)
                pb = (ps > pf_s) | ((ps == pf_s) & (pgid < pf_gid))
                pf_s = tl.where(pb, ps, pf_s)
                pf_gid = tl.where(pb, pgid, pf_gid)
        use_res = (j < (K - 1)) & (res_s > -float("inf"))
        final_tok = tl.where(use_res, res_gid, pf_gid)
    # Guard against all-NaN / all-(-inf) logits returning sentinel 0x7FFFFFFF / -1.
    final_tok = tl.where((final_tok >= 0) & (final_tok < v_real), final_tok, 0)

    # Write SGLang verify contract:
    # accept_lens[b] = j + 1 (1..K), num_correct_drafts[b] = j (0..K-1)
    # accept_index[b, s] = retrieve_index[b, s] for s <= j, else -1
    # predict[retrieve_index[b, s]] = draft_tokens[b, s] for s < j, final_tok for s == j
    tl.store(accept_lens_ptr + b, j + 1)
    if WRITE_NUM_CORRECT:
        tl.store(num_correct_ptr + b, j)
    for s in tl.static_range(K):
        if HAS_RETRIEVE_IDX:
            glob_idx = tl.load(retrieve_idx_ptr + b * stride_ri_b + s).to(tl.int32)
        else:
            glob_idx = (b * K + s).to(tl.int32)
        idx_val = tl.where(s <= j, glob_idx, -1)
        tl.store(accept_index_ptr + b * stride_ai_b + s, idx_val)
        if s <= j:
            if s < K - 1:
                dt = tl.load(draft_tokens_ptr + b * stride_dt_b + s).to(tl.int32)
                pred_v = tl.where(s < j, dt, final_tok)
            else:
                pred_v = final_tok
            tl.store(predict_ptr + glob_idx, pred_v)


def choose_chunks(rows: int, sm_count: int = 132, max_c: int = 16) -> int:
    if rows <= 0:
        return 1
    target = max(1, (2 * sm_count) // rows)
    c = 1
    while c * 2 <= target and c * 2 <= max_c:
        c *= 2
    return c


class VocabParallelSpecSampler:
    """Exact vocab-parallel sharded draft sampling and Leviathan verify."""

    def __init__(
        self,
        *,
        vocab_start: int,
        vocab_shard_size: int,
        org_vocab_size: int,
        tp_size: int,
        gather_fn: Callable[[torch.Tensor], torch.Tensor],
        sm_count: int = 132,
    ):
        self.vocab_start = int(vocab_start)
        self.vocab_shard_size = int(vocab_shard_size)
        self.org_vocab_size = int(org_vocab_size)
        self.tp_size = int(tp_size)
        self.gather_fn = gather_fn
        self.sm_count = int(sm_count)
        self._draft_step_counter: Optional[torch.Tensor] = None

    def draft_sample(
        self,
        shard_logits: torch.Tensor,
        *,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        seeds: torch.Tensor,
        positions: torch.Tensor,
        slot_offset: int,
        q_stats_out: Optional[torch.Tensor] = None,
        chunks: Optional[int] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample draft token X ~ softmax(logits/T) from local shard [B, V_s].

        Returns ``(tokens [B] int64, q_stats [B, 3] fp32)``.
        """
        bs, v_s = shard_logits.shape
        assert v_s == self.vocab_shard_size
        dev = shard_logits.device
        c = chunks if chunks is not None else choose_chunks(bs, self.sm_count, max_c=16)
        chunk_span = triton.cdiv(v_s, c)
        local_out = torch.empty((bs, c, 8), dtype=torch.float32, device=dev)
        if self._draft_step_counter is None or self._draft_step_counter.device != dev:
            self._draft_step_counter = torch.tensor(
                [0x13579BDF], dtype=torch.int64, device=dev
            )
        dummy_packed = torch.empty((1,), dtype=torch.float32, device=dev)
        _sharded_draft_sample_chunk_kernel[(bs, c)](
            shard_logits,
            shard_logits.stride(0),
            temperatures,
            top_ks,
            seeds,
            self._draft_step_counter,
            positions,
            local_out,
            dummy_packed,
            0,
            v_s,
            v_s,
            self.vocab_start,
            self.org_vocab_size,
            int(slot_offset),
            C=c,
            CHUNK_SPAN=chunk_span,
            BLOCK=2048,
            TAG_DRAFT_VAL=TAG_DRAFT,
            HAS_SEEDS=True,
            WRITE_PACKED=False,
            num_warps=8,
        )
        self._draft_step_counter.add_(1)
        # gather_fn returns rank-major [TP, bs, c, 8] (or flat [TP * bs * c * 8])
        gathered = self.gather_fn(local_out.reshape(bs, c * 8)).view(
            self.tp_size, bs, c, 8
        )
        tokens = torch.empty((bs,), dtype=torch.int64, device=dev)
        if q_stats_out is None:
            q_stats_out = torch.empty((bs, 3), dtype=torch.float32, device=dev)
        _sharded_draft_merge_kernel[(bs,)](
            gathered,
            gathered.stride(0),
            gathered.stride(1),
            temperatures,
            top_ks,
            tokens,
            dummy_packed,
            q_stats_out,
            q_stats_out.stride(0),
            TP=self.tp_size,
            C=c,
            WRITE_TOPK_P=False,
            WRITE_INV_T=False,
            num_warps=1,
        )
        return tokens, q_stats_out

    def verify(
        self,
        target_shard_logits: torch.Tensor,  # [B*K, V_s]
        draft_shards: torch.Tensor,  # [B, K-1, V_s]
        q_stats: torch.Tensor,  # [B, K-1, 3]
        draft_tokens: torch.Tensor,  # [B, K-1]
        *,
        temperatures: torch.Tensor,
        top_ks: torch.Tensor,
        min_ps: torch.Tensor,
        seeds: torch.Tensor,
        positions: torch.Tensor,
        num_draft_tokens: int = 4,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact 3-round vocab-parallel Leviathan chain verify (min_p + T >= 0).

        Returns ``(predict [B*K] int32, accept_lens [B] int32, accept_index [B, K] int32)``.
        """
        k = int(num_draft_tokens)
        bs = draft_tokens.shape[0]
        v_s = target_shard_logits.shape[1]
        assert target_shard_logits.shape == (bs * k, v_s)
        assert draft_shards.shape == (bs, k - 1, v_s)
        dev = target_shard_logits.device

        c1 = choose_chunks(bs * k, self.sm_count, max_c=8)
        c2 = choose_chunks(bs * (k - 1), self.sm_count, max_c=8)
        c3 = choose_chunks(bs, self.sm_count, max_c=16)

        # Round 1: max, argmax, a_x over B*K rows
        r1_loc = torch.empty((bs * k, c1, 4), dtype=torch.float32, device=dev)
        _verify_r1_chunk_kernel[(bs * k, c1)](
            target_shard_logits,
            target_shard_logits.stride(0),
            draft_tokens,
            draft_tokens.stride(0),
            temperatures,
            top_ks,
            r1_loc,
            v_s,
            self.vocab_start,
            self.org_vocab_size,
            K=k,
            C1=c1,
            CHUNK_SPAN=triton.cdiv(v_s, c1),
            BLOCK=2048,
            num_warps=8,
        )
        g1 = self.gather_fn(r1_loc.reshape(bs * k, c1 * 4)).view(
            self.tp_size, bs * k, c1, 4
        )

        # Round 2: min_p-truncated Z_p over B*(K-1) rows
        r2_loc = torch.empty((bs * (k - 1), c2), dtype=torch.float32, device=dev)
        _verify_r2_chunk_kernel[(bs * (k - 1), c2)](
            target_shard_logits,
            target_shard_logits.stride(0),
            g1,
            g1.stride(0),
            g1.stride(1),
            temperatures,
            top_ks,
            min_ps,
            r2_loc,
            v_s,
            self.vocab_start,
            self.org_vocab_size,
            K=k,
            TP=self.tp_size,
            C1=c1,
            C2=c2,
            CHUNK_SPAN=triton.cdiv(v_s, c2),
            BLOCK=2048,
            num_warps=8,
        )
        g2 = self.gather_fn(r2_loc).view(self.tp_size, bs * (k - 1), c2)

        # Round 3: residual (or bonus) Gumbel over 1 row per request
        r3_loc = torch.empty((bs, c3, 4), dtype=torch.float32, device=dev)
        dummy_i64 = seeds
        _verify_r3_chunk_kernel[(bs, c3)](
            target_shard_logits,
            target_shard_logits.stride(0),
            draft_shards,
            draft_shards.stride(0),
            draft_shards.stride(1),
            g1,
            g1.stride(0),
            g1.stride(1),
            g2,
            g2.stride(0),
            g2.stride(1),
            q_stats,
            q_stats.stride(0),
            q_stats.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            temperatures,
            top_ks,
            min_ps,
            seeds,
            dummy_i64,
            dummy_i64,
            positions,
            r3_loc,
            v_s,
            self.vocab_start,
            self.org_vocab_size,
            K=k,
            TP=self.tp_size,
            C1=c1,
            C2=c2,
            C3=c3,
            CHUNK_SPAN=triton.cdiv(v_s, c3),
            BLOCK=2048,
            TAG_COIN_VAL=TAG_COIN,
            TAG_RESID_VAL=TAG_RESID,
            TAG_PF_VAL=TAG_PFALLBACK,
            HAS_MIN_P=True,
            HAS_SEEDS=True,
            DRAFT_IS_PROBS=False,
            num_warps=8,
        )
        g3 = self.gather_fn(r3_loc.reshape(bs, c3 * 4)).view(self.tp_size, bs, c3, 4)

        predict = torch.empty((bs * k,), dtype=torch.int32, device=dev)
        accept_lens = torch.empty((bs,), dtype=torch.int32, device=dev)
        accept_index = torch.empty((bs, k), dtype=torch.int32, device=dev)
        _verify_finalize_kernel[(bs,)](
            g1,
            g1.stride(0),
            g1.stride(1),
            g2,
            g2.stride(0),
            g2.stride(1),
            g3,
            g3.stride(0),
            g3.stride(1),
            q_stats,
            q_stats.stride(0),
            q_stats.stride(1),
            draft_shards,
            draft_shards.stride(0),
            draft_shards.stride(1),
            draft_tokens,
            draft_tokens.stride(0),
            accept_index,
            accept_index.stride(0),
            temperatures,
            top_ks,
            min_ps,
            seeds,
            dummy_i64,
            dummy_i64,
            positions,
            predict,
            accept_lens,
            accept_lens,
            accept_index,
            accept_index.stride(0),
            self.org_vocab_size,
            K=k,
            TP=self.tp_size,
            C1=c1,
            C2=c2,
            C3=c3,
            TAG_COIN_VAL=TAG_COIN,
            HAS_MIN_P=True,
            HAS_SEEDS=True,
            DRAFT_IS_PROBS=False,
            HAS_RETRIEVE_IDX=False,
            WRITE_NUM_CORRECT=False,
            num_warps=1,
        )
        return predict, accept_lens, accept_index


# ------------------------------------------------------------------------------
# Runtime symmetric-memory tiny-gather workspace & Stage A verify entry point
# ------------------------------------------------------------------------------


def _choose_chunks_aligned4(rows: int, sm_count: int = 132, max_c: int = 8) -> int:
    c = choose_chunks(rows, sm_count=sm_count, max_c=max_c)
    return max(4, c)


class SpecTinyGatherWorkspace:
    """Five pre-rendezvoused NVSwitch ``multimem.st`` buffers (3 verify rounds +
    2 alternating draft slots) plus automatic NCCL fallback and rank-invariant
    device step counters (separate counters for verify and draft RNG domains)."""

    def __init__(
        self,
        *,
        tp_group,
        device: torch.device,
        max_bs: int,
        num_draft_tokens: int,
        base_seed: int = 0,
    ):
        self.tp_group = tp_group
        self.device = device
        self.world_size = int(tp_group.world_size)
        self.max_bs = int(max_bs)
        self.num_draft_tokens = int(num_draft_tokens)
        self.sm_count = int(
            torch.cuda.get_device_properties(device).multi_processor_count
        )
        # Ensure all ranks agree on sm_count so chunk counts (C1, C2, C3, C_draft) always match.
        if self.world_size > 1 and getattr(tp_group, "cpu_group", None) is not None:
            import torch.distributed as dist

            sm_t = torch.tensor([self.sm_count], dtype=torch.int64)
            dist.all_reduce(sm_t, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
            self.sm_count = int(sm_t.item())
        self.step_counter = torch.tensor(
            [int(base_seed)], dtype=torch.int64, device=device
        )
        self.draft_step_counter = torch.tensor(
            [int(base_seed) + 0x13579BDF], dtype=torch.int64, device=device
        )
        # Dummy 1-element tensors used when optional inputs (min_ps, seeds, q_stats) are None.
        self._dummy_f32 = torch.zeros((1,), dtype=torch.float32, device=device)
        self._dummy_i64 = torch.zeros((1,), dtype=torch.int64, device=device)
        self._dummy_i32 = torch.zeros((1,), dtype=torch.int32, device=device)
        # Batch-size-invariant chunk counts computed once at init so Triton compiles
        # a single cubin per verify/draft kernel (eliminates runtime cache-miss stalls
        # when bs transitions across 32 -> 31 -> ... -> 1) and keeps reduction order
        # invariant across batch sizes. Floors (4, 4, 16, 16) preserve full SM
        # utilization at C=1/C=4 while fitting inside the pre-allocated multimem slots.
        self.verify_c1 = max(
            4,
            choose_chunks(self.max_bs * self.num_draft_tokens, self.sm_count, max_c=8),
        )
        self.verify_c2 = _choose_chunks_aligned4(
            self.max_bs * max(1, self.num_draft_tokens - 1), self.sm_count, max_c=8
        )
        self.verify_c3 = 16
        self.draft_c = 16
        self._states: list = [None, None, None, None, None]
        self._use_multimem = False
        self._init_multimem()

    def _init_multimem(self) -> None:
        if self.world_size <= 1:
            return
        import torch.distributed as dist

        # Pre-consensus before any collective create_state rendezvous (no mid-loop break deadlock).
        local_nvlink_ok = 0
        try:
            from sglang.srt.distributed.device_communicators import triton_symm_mem_ag
            from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
                in_one_nvlink_domain,
            )

            if in_one_nvlink_domain(self.tp_group.cpu_group, self.device):
                local_nvlink_ok = 1
        except Exception as e:
            logger.warning(
                "Vocab-parallel spec sampling: NVLink domain check failed (%s); using NCCL tiny gather",
                e,
            )
            local_nvlink_ok = 0

        if getattr(self.tp_group, "cpu_group", None) is not None:
            pre_flag = torch.tensor([local_nvlink_ok], dtype=torch.int32)
            dist.all_reduce(
                pre_flag, op=dist.ReduceOp.MIN, group=self.tp_group.cpu_group
            )
            nvlink_agreed = int(pre_flag.item()) == 1
        else:
            nvlink_agreed = local_nvlink_ok == 1

        if not nvlink_agreed:
            self._states = [None, None, None, None, None]
            self._use_multimem = False
            logger.info(
                "Vocab-parallel spec sampling: using NCCL tiny gather (world=%d)",
                self.world_size,
            )
            return

        # Max shapes per round (fp32):
        # 0 (Verify R1): [max_bs * K, 8 * 4 = 32]
        # 1 (Verify R2): [max_bs * (K-1), 8]
        # 2 (Verify R3): [max_bs, 16 * 4 = 64]
        # 3 (Draft slot 0): [max_bs, 16 * 8 = 128]
        # 4 (Draft slot 1): [max_bs, 16 * 8 = 128]
        specs = [
            (self.max_bs * self.num_draft_tokens, 32 * self.world_size),
            (
                self.max_bs * max(1, self.num_draft_tokens - 1),
                8 * self.world_size,
            ),
            (self.max_bs, 64 * self.world_size),
            (self.max_bs, 128 * self.world_size),
            (self.max_bs, 128 * self.world_size),
        ]
        # Run all create_state calls unconditionally (no mid-loop break) so collective
        # rendezvous order stays identical on every rank; degrade cleanly on error.
        states = []
        local_ok = 1
        try:
            for max_rows, total_f32_cols in specs:
                st = triton_symm_mem_ag.create_state(
                    self.tp_group.device_group,
                    self.tp_group.rank_in_group,
                    max_tokens=max_rows,
                    hidden_size=total_f32_cols,
                    device=self.device,
                    dtype=torch.float32,
                )
                states.append(st)
                if st.symm_mem_hdl.multicast_ptr == 0:
                    local_ok = 0
        except Exception as e:
            logger.warning(
                "Vocab-parallel spec sampling: symmetric memory init failed (%s); using NCCL tiny gather",
                e,
            )
            states = []
            local_ok = 0

        if getattr(self.tp_group, "cpu_group", None) is not None:
            flag = torch.tensor([local_ok], dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=self.tp_group.cpu_group)
            agreed = int(flag.item()) == 1
        else:
            agreed = local_ok == 1

        if agreed:
            self._states = states
            self._use_multimem = True
            logger.info(
                "Vocab-parallel spec sampling: NVSwitch multimem tiny gather enabled (world=%d, max_bs=%d)",
                self.world_size,
                self.max_bs,
            )
        else:
            self._states = [None, None, None, None, None]
            self._use_multimem = False
            logger.info(
                "Vocab-parallel spec sampling: using NCCL tiny gather (world=%d)",
                self.world_size,
            )

    def gather(
        self,
        round_idx: int,
        local_2d: torch.Tensor,
        *,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """All-gather ``[rows, local_cols]`` fp32 into rank-major view ``[TP, rows, local_cols]``.

        NOTE (view aliasing): When NVSwitch multimem is used and ``out is None``,
        the returned tensor is an ``as_strided`` view directly into symmetric buffer
        ``self._states[round_idx]``. Callers MUST finish consuming it in the
        immediately following kernel before the next ``gather`` on the same
        ``round_idx`` (entry sync guarantees WAR safety across steps). Pass
        ``out=`` if persistence across gathers is needed.
        """
        rows, local_cols = local_2d.shape
        if self._use_multimem:
            st = self._states[round_idx]
            if (
                st is not None
                and rows <= st.max_token_num
                and local_cols % 4 == 0
                and local_cols * self.world_size * 2 <= st.hidden_dim
            ):
                from sglang.srt.distributed.device_communicators import (
                    triton_symm_mem_ag,
                )

                raw_out = triton_symm_mem_ag.all_gather_inner(
                    st,
                    local_2d,
                    local_cols * self.world_size,
                    skip_entry_sync=False,
                    safe=False,
                )
                # raw_out has shape (rows, world_size * local_cols) with row stride raw_out.stride(0)
                view = raw_out.as_strided(
                    (self.world_size, rows, local_cols),
                    (local_cols, raw_out.stride(0), 1),
                )
                if out is not None:
                    out.copy_(view)
                    return out
                return view
        out_nccl = (
            out
            if out is not None
            else torch.empty(
                (self.world_size, rows, local_cols),
                dtype=local_2d.dtype,
                device=local_2d.device,
            )
        )
        if hasattr(self.tp_group, "all_gather_into_tensor"):
            self.tp_group.all_gather_into_tensor(
                out_nccl.view(self.world_size * rows, local_cols),
                local_2d,
            )
        else:
            import torch.distributed as dist

            dist.all_gather_into_tensor(
                out_nccl.view(self.world_size * rows, local_cols),
                local_2d,
                group=self.tp_group.device_group,
            )
        return out_nccl


_SPEC_TINY_GATHER_WS: dict[int, SpecTinyGatherWorkspace] = {}


def has_spec_tiny_gather_workspace(tp_group) -> bool:
    return id(tp_group) in _SPEC_TINY_GATHER_WS


def init_spec_tiny_gather_workspace(
    *,
    tp_group,
    device: torch.device,
    max_bs: int,
    num_draft_tokens: int,
    base_seed: int = 0,
) -> SpecTinyGatherWorkspace:
    key = id(tp_group)
    ws = _SPEC_TINY_GATHER_WS.get(key)
    if ws is None:
        ws = SpecTinyGatherWorkspace(
            tp_group=tp_group,
            device=device,
            max_bs=max_bs,
            num_draft_tokens=num_draft_tokens,
            base_seed=base_seed,
        )
        _SPEC_TINY_GATHER_WS[key] = ws
    return ws


def get_spec_tiny_gather_workspace(
    tp_group, device: torch.device, num_draft_tokens: int
) -> SpecTinyGatherWorkspace:
    key = id(tp_group)
    ws = _SPEC_TINY_GATHER_WS.get(key)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "SpecTinyGatherWorkspace must be initialized before CUDA graph capture"
            )
        ws = init_spec_tiny_gather_workspace(
            tp_group=tp_group,
            device=device,
            max_bs=128,
            num_draft_tokens=num_draft_tokens,
        )
    return ws


def sharded_verify_rejection_sample_from_probs(
    *,
    target_shard_logits: torch.Tensor,  # [B*K, padded_V_s]
    vocab_shard,
    draft_probs: torch.Tensor,  # [B, K-1, V]
    candidates: torch.Tensor,  # [B, K] (col 0 = root, cols 1..K-1 = drafts)
    retrieve_index: torch.Tensor,  # [B, K]
    temperatures: torch.Tensor,  # [B] or [B, 1]
    top_ks: torch.Tensor,  # [B]
    min_ps: Optional[torch.Tensor],  # [B] or None
    req_pool_indices: torch.Tensor,  # [B]
    seq_lens: torch.Tensor,  # [B]
    sampling_seeds: Optional[torch.Tensor],  # [B] or None
    tp_group,
    predict_out: torch.Tensor,  # [B*K] int32 (mutated in-place)
    accept_index_out: torch.Tensor,  # [B, K] int32 (mutated in-place)
    num_correct_drafts_out: torch.Tensor,  # [B] int32 (mutated in-place)
    debug_verify_sync: bool = False,
) -> torch.Tensor:
    """Stage A cross-arch exact vocab-parallel target-verify rejection sampling.

    Consumes local target logits shards ``[B*K, V_s]`` + ``draft_probs [B, K-1, V]``
    and writes SGLang's exact ``(predict_out, accept_index_out, num_correct_drafts_out)``
    with bitwise-identical results across all TP ranks (zero broadcast).
    Returns ``accept_lens [B] int32``.
    """
    bs, k = candidates.shape
    dev = target_shard_logits.device
    ws = get_spec_tiny_gather_workspace(tp_group, dev, k)

    v_start = int(vocab_shard.start)
    v_valid = int(vocab_shard.valid)
    v_real = int(vocab_shard.vocab_size)
    tp_size = ws.world_size

    # Structural & layout assertions (host-only, zero GPU sync).
    assert target_shard_logits.stride(-1) == 1
    assert target_shard_logits.shape[0] >= bs * k
    assert target_shard_logits.shape[1] >= v_valid
    assert draft_probs.stride(-1) == 1
    assert draft_probs.shape[0] >= bs and draft_probs.shape[1] >= k - 1
    assert draft_probs.shape[-1] >= v_real, (
        f"draft_probs vocab {draft_probs.shape[-1]} < target vocab {v_real}"
    )
    assert candidates.stride(-1) == 1
    assert retrieve_index.stride(-1) == 1 and retrieve_index.shape == (bs, k)
    assert accept_index_out.stride(-1) == 1 and accept_index_out.shape == (bs, k)
    assert predict_out.numel() >= bs * k

    draft_tokens = candidates[:, 1:]  # [B, K-1] zero-copy strided view
    temps_1d = temperatures.view(-1)
    top_ks_1d = top_ks.view(-1)
    has_min_p = min_ps is not None and min_ps.numel() >= bs
    min_ps_arg = min_ps.view(-1) if has_min_p else ws._dummy_f32
    has_seeds = sampling_seeds is not None and sampling_seeds.numel() >= bs
    seeds_arg = sampling_seeds.view(-1) if has_seeds else ws._dummy_i64

    c1 = ws.verify_c1
    c2 = ws.verify_c2
    c3 = ws.verify_c3

    # Round 1: per-row (max, argmax_val, argmax_gid, a_x)
    r1_loc = torch.empty((bs * k, c1, 4), dtype=torch.float32, device=dev)
    _verify_r1_chunk_kernel[(bs * k, c1)](
        target_shard_logits,
        target_shard_logits.stride(0),
        draft_tokens,
        draft_tokens.stride(0),
        temps_1d,
        top_ks_1d,
        r1_loc,
        v_valid,
        v_start,
        v_real,
        K=k,
        C1=c1,
        CHUNK_SPAN=triton.cdiv(v_valid, c1),
        BLOCK=2048,
        num_warps=8,
    )
    g1 = ws.gather(0, r1_loc.reshape(bs * k, c1 * 4))

    # Round 2: min_p-truncated Z_p over B*(K-1) rows (c2 % 4 == 0 for 16B multimem)
    r2_loc = torch.empty((bs * (k - 1), c2), dtype=torch.float32, device=dev)
    _verify_r2_chunk_kernel[(bs * (k - 1), c2)](
        target_shard_logits,
        target_shard_logits.stride(0),
        g1,
        g1.stride(0),
        g1.stride(1),
        temps_1d,
        top_ks_1d,
        min_ps_arg,
        r2_loc,
        v_valid,
        v_start,
        v_real,
        K=k,
        TP=tp_size,
        C1=c1,
        C2=c2,
        CHUNK_SPAN=triton.cdiv(v_valid, c2),
        BLOCK=2048,
        HAS_MIN_P=has_min_p,
        num_warps=8,
    )
    g2 = ws.gather(1, r2_loc)

    # Round 3: residual (p - q)_+ or bonus p Gumbel over 1 row per request
    r3_loc = torch.empty((bs, c3, 4), dtype=torch.float32, device=dev)
    _verify_r3_chunk_kernel[(bs, c3)](
        target_shard_logits,
        target_shard_logits.stride(0),
        draft_probs,
        draft_probs.stride(0),
        draft_probs.stride(1),
        g1,
        g1.stride(0),
        g1.stride(1),
        g2,
        g2.stride(0),
        g2.stride(1),
        ws._dummy_f32,
        0,
        0,
        draft_tokens,
        draft_tokens.stride(0),
        temps_1d,
        top_ks_1d,
        min_ps_arg,
        seeds_arg,
        ws.step_counter,
        req_pool_indices,
        seq_lens,
        r3_loc,
        v_valid,
        v_start,
        v_real,
        K=k,
        TP=tp_size,
        C1=c1,
        C2=c2,
        C3=c3,
        CHUNK_SPAN=triton.cdiv(v_valid, c3),
        BLOCK=2048,
        TAG_COIN_VAL=TAG_COIN,
        TAG_RESID_VAL=TAG_RESID,
        TAG_PF_VAL=TAG_PFALLBACK,
        HAS_MIN_P=has_min_p,
        HAS_SEEDS=has_seeds,
        DRAFT_IS_PROBS=True,
        num_warps=8,
    )
    g3 = ws.gather(2, r3_loc.reshape(bs, c3 * 4))

    accept_lens = torch.empty((bs,), dtype=torch.int32, device=dev)
    _verify_finalize_kernel[(bs,)](
        g1,
        g1.stride(0),
        g1.stride(1),
        g2,
        g2.stride(0),
        g2.stride(1),
        g3,
        g3.stride(0),
        g3.stride(1),
        ws._dummy_f32,
        0,
        0,
        draft_probs,
        draft_probs.stride(0),
        draft_probs.stride(1),
        draft_tokens,
        draft_tokens.stride(0),
        retrieve_index,
        retrieve_index.stride(0),
        temps_1d,
        top_ks_1d,
        min_ps_arg,
        seeds_arg,
        ws.step_counter,
        req_pool_indices,
        seq_lens,
        predict_out,
        accept_lens,
        num_correct_drafts_out,
        accept_index_out,
        accept_index_out.stride(0),
        v_real,
        K=k,
        TP=tp_size,
        C1=c1,
        C2=c2,
        C3=c3,
        TAG_COIN_VAL=TAG_COIN,
        HAS_MIN_P=has_min_p,
        HAS_SEEDS=has_seeds,
        DRAFT_IS_PROBS=True,
        HAS_RETRIEVE_IDX=True,
        WRITE_NUM_CORRECT=True,
        num_warps=1,
    )
    # Advance rank-invariant counter AFTER R3 and Finalize both read the same value.
    ws.step_counter.add_(1)

    if debug_verify_sync and not torch.cuda.is_current_stream_capturing():
        _debug_check_verify_sync(
            tp_group=tp_group,
            accept_lens=accept_lens,
            accept_index_out=accept_index_out,
            predict_out=predict_out,
            label="sharded verify",
        )
    return accept_lens


def _debug_check_verify_sync(
    *,
    tp_group,
    accept_lens: torch.Tensor,
    accept_index_out: torch.Tensor,
    predict_out: torch.Tensor,
    label: str,
) -> None:
    """Assert cross-rank bitwise agreement on accepted verify outputs (eager only)."""
    import torch.distributed as dist

    acc_mask = accept_index_out >= 0
    safe_idx = torch.where(
        acc_mask, accept_index_out, torch.zeros_like(accept_index_out)
    )
    acc_preds = torch.where(acc_mask, predict_out[safe_idx.long()], -1)
    for name, t in (
        ("accept_lens", accept_lens),
        ("accept_index", accept_index_out),
        ("accepted_predict", acc_preds),
    ):
        t_max = t.clone()
        t_min = t.clone()
        dist.all_reduce(t_max, op=dist.ReduceOp.MAX, group=tp_group.device_group)
        dist.all_reduce(t_min, op=dist.ReduceOp.MIN, group=tp_group.device_group)
        if not torch.equal(t_max, t_min):
            raise RuntimeError(f"{label} cross-rank desync detected on {name}!")


def sharded_sample_draft_proposal(
    *,
    shard_logits: torch.Tensor,  # [B, >=v_valid]
    vocab_shard,
    v_pad: int,
    temperatures: torch.Tensor,  # [B] or [B, 1]
    top_ks: Optional[torch.Tensor],  # [B] or None
    sampling_seeds: Optional[torch.Tensor],  # [B] or None (-1 means unseeded)
    positions: torch.Tensor,  # [B] per-request seq_lens
    draft_step: int,
    tp_group,
    num_draft_tokens: int = 4,
    out: Optional[torch.Tensor] = None,  # [B, v_pad + 4] fp32
    write_packed: bool = True,
) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Cross-arch vocab-parallel sharded draft proposal.

    Consumes local draft shard logits ``[B, v_s]`` and emits:
      - ``packed_q [B, v_pad + 4]`` fp32 (local shard logits + ``[m_q, z_q, a_xq, inv_t_q]``)
        when ``write_packed=True``, else ``None``
      - ``topk_p [B, 1]`` fp32 (exact ``q(X)``)
      - ``topk_index [B, 1]`` int64 (global vocab ID, bitwise identical across all TP ranks)
    """
    bs = shard_logits.shape[0]
    dev = shard_logits.device
    ws = get_spec_tiny_gather_workspace(tp_group, dev, num_draft_tokens)

    v_start = int(vocab_shard.start)
    v_valid = int(vocab_shard.valid)
    v_real = int(vocab_shard.vocab_size)
    v_pad = int(v_pad)
    tp_size = ws.world_size

    assert shard_logits.stride(-1) == 1
    assert shard_logits.shape[1] >= v_valid
    assert v_pad >= v_valid

    temps_1d = temperatures.view(-1)
    if top_ks is not None:
        top_ks_1d = top_ks.view(-1)
    else:
        # Match stock non-greedy default when caller passes top_ks=None.
        top_ks_1d = torch.full((bs,), -1, dtype=torch.int32, device=dev)
    has_seeds = sampling_seeds is not None and sampling_seeds.numel() >= bs
    seeds_arg = sampling_seeds.view(-1) if has_seeds else ws._dummy_i64
    pos_1d = positions.view(-1)

    if write_packed:
        if out is not None:
            assert out.shape == (bs, v_pad + PACKED_DRAFT_STATS_COLS)
            assert out.dtype == torch.float32 and out.stride(-1) == 1
            packed_out = out
        else:
            packed_out = torch.empty(
                (bs, v_pad + PACKED_DRAFT_STATS_COLS), dtype=torch.float32, device=dev
            )
        po_ptr = packed_out
        po_stride = packed_out.stride(0)
        q_stats_out = packed_out[:, v_pad : v_pad + PACKED_DRAFT_STATS_COLS]
    else:
        packed_out = None
        po_ptr = ws._dummy_f32
        po_stride = 0
        q_stats_out = torch.empty(
            (bs, PACKED_DRAFT_STATS_COLS), dtype=torch.float32, device=dev
        )

    c = ws.draft_c
    chunk_span = triton.cdiv(v_pad, c)
    local_out = torch.empty((bs, c, 8), dtype=torch.float32, device=dev)

    _sharded_draft_sample_chunk_kernel[(bs, c)](
        shard_logits,
        shard_logits.stride(0),
        temps_1d,
        top_ks_1d,
        seeds_arg,
        ws.draft_step_counter,
        pos_1d,
        local_out,
        po_ptr,
        po_stride,
        v_valid,
        v_pad,
        v_start,
        v_real,
        int(draft_step),
        C=c,
        CHUNK_SPAN=chunk_span,
        BLOCK=2048,
        TAG_DRAFT_VAL=TAG_DRAFT,
        HAS_SEEDS=has_seeds,
        WRITE_PACKED=write_packed,
        num_warps=8,
    )

    draft_slot = 3 + (int(draft_step) & 1)
    gathered = ws.gather(draft_slot, local_out.reshape(bs, c * 8))

    topk_index = torch.empty((bs, 1), dtype=torch.int64, device=dev)
    topk_p = torch.empty((bs, 1), dtype=torch.float32, device=dev)
    _sharded_draft_merge_kernel[(bs,)](
        gathered,
        gathered.stride(0),
        gathered.stride(1),
        temps_1d,
        top_ks_1d,
        topk_index.view(-1),
        topk_p.view(-1),
        q_stats_out,
        q_stats_out.stride(0),
        TP=tp_size,
        C=c,
        WRITE_TOPK_P=True,
        WRITE_INV_T=write_packed,
        num_warps=1,
    )
    # Advance domain-separated draft counter inside graph (rank-invariant).
    ws.draft_step_counter.add_(1)
    return packed_out, topk_p, topk_index


def materialize_full_draft_probs(
    *,
    packed_draft_q: torch.Tensor,  # [B, K-1, v_pad + 4] fp32
    tp_group,
    v_pad: int,
    v_real: int,
) -> torch.Tensor:
    """Fallback materializer: gather packed local draft shards into exact ``[B, K-1, v_real]`` probs.

    Used only on rare fallback batches (e.g. ``return_logprob=True``, ``top_p``,
    ``top_k > 1``, grammar, or penalties) where the sharded verify path defers to
    the full-vocabulary verifier. Allocates temporary ``[B, K-1, V]`` fp32 tensors.
    """
    bs, steps, width = packed_draft_q.shape
    assert width == v_pad + PACKED_DRAFT_STATS_COLS, (
        f"Expected packed draft width {v_pad + PACKED_DRAFT_STATS_COLS}, got {width}"
    )
    dev = packed_draft_q.device
    ws = int(tp_group.world_size)

    local_shards = packed_draft_q[:, :, :v_pad].contiguous()
    gathered = torch.empty((ws, bs, steps, v_pad), dtype=torch.float32, device=dev)
    if hasattr(tp_group, "all_gather_into_tensor"):
        tp_group.all_gather_into_tensor(
            gathered.view(ws * bs * steps, v_pad),
            local_shards.view(bs * steps, v_pad),
        )
    else:
        import torch.distributed as dist

        dist.all_gather_into_tensor(
            gathered.view(ws * bs * steps, v_pad),
            local_shards.view(bs * steps, v_pad),
            group=tp_group.device_group,
        )
    full_logits = gathered.permute(1, 2, 0, 3).reshape(bs, steps, ws * v_pad)[
        :, :, :v_real
    ]
    m_q = packed_draft_q[:, :, v_pad + 0 : v_pad + 1]
    z_q = packed_draft_q[:, :, v_pad + 1 : v_pad + 2]
    inv_t = packed_draft_q[:, :, v_pad + 3 : v_pad + 4]
    valid_z = z_q > 0.0
    z_safe = torch.where(valid_z, z_q, torch.ones_like(z_q))
    probs = torch.where(
        valid_z & torch.isfinite(full_logits),
        torch.exp(full_logits * inv_t - m_q) / z_safe,
        torch.zeros_like(full_logits),
    )
    return probs


def sharded_verify_rejection_sample_from_packed_shards(
    *,
    target_shard_logits: torch.Tensor,  # [B*K, padded_V_s]
    vocab_shard,
    packed_draft_q: torch.Tensor,  # [B, K-1, v_pad + 4] fp32
    v_pad: int,
    candidates: torch.Tensor,  # [B, K]
    retrieve_index: torch.Tensor,  # [B, K]
    temperatures: torch.Tensor,  # [B] or [B, 1]
    top_ks: torch.Tensor,  # [B]
    min_ps: Optional[torch.Tensor],  # [B] or None
    req_pool_indices: torch.Tensor,  # [B]
    seq_lens: torch.Tensor,  # [B]
    sampling_seeds: Optional[torch.Tensor],  # [B] or None
    tp_group,
    predict_out: torch.Tensor,  # [B*K] int32 (mutated in-place)
    accept_index_out: torch.Tensor,  # [B, K] int32 (mutated in-place)
    num_correct_drafts_out: torch.Tensor,  # [B] int32 (mutated in-place)
    debug_verify_sync: bool = False,
) -> torch.Tensor:
    """Cross-arch exact vocab-parallel target-verify consuming packed draft shards.

    Zero full-vocab draft AllGathers and zero full-vocab target AllGathers.
    Reads ``draft_shards = packed_draft_q[:, :, :v_pad]`` and
    ``q_stats = packed_draft_q[:, :, v_pad:v_pad+4]`` directly via strided views.
    """
    bs, k = candidates.shape
    dev = target_shard_logits.device
    ws = get_spec_tiny_gather_workspace(tp_group, dev, k)

    v_start = int(vocab_shard.start)
    v_valid = int(vocab_shard.valid)
    v_real = int(vocab_shard.vocab_size)
    v_pad = int(v_pad)
    tp_size = ws.world_size

    assert target_shard_logits.stride(-1) == 1
    assert target_shard_logits.shape[0] >= bs * k
    assert target_shard_logits.shape[1] >= v_valid
    assert packed_draft_q.stride(-1) == 1
    assert packed_draft_q.shape[0] >= bs and packed_draft_q.shape[1] >= k - 1
    assert packed_draft_q.shape[-1] == v_pad + PACKED_DRAFT_STATS_COLS, (
        f"packed_draft_q width {packed_draft_q.shape[-1]} != v_pad+4 ({v_pad + PACKED_DRAFT_STATS_COLS})"
    )
    assert candidates.stride(-1) == 1
    assert retrieve_index.stride(-1) == 1 and retrieve_index.shape == (bs, k)
    assert accept_index_out.stride(-1) == 1 and accept_index_out.shape == (bs, k)
    assert predict_out.numel() >= bs * k

    draft_shards = packed_draft_q[:, :, :v_pad]
    q_stats = packed_draft_q[:, :, v_pad : v_pad + PACKED_DRAFT_STATS_COLS]

    draft_tokens = candidates[:, 1:]
    temps_1d = temperatures.view(-1)
    top_ks_1d = top_ks.view(-1)
    has_min_p = min_ps is not None and min_ps.numel() >= bs
    min_ps_arg = min_ps.view(-1) if has_min_p else ws._dummy_f32
    has_seeds = sampling_seeds is not None and sampling_seeds.numel() >= bs
    seeds_arg = sampling_seeds.view(-1) if has_seeds else ws._dummy_i64

    c1 = ws.verify_c1
    c2 = ws.verify_c2
    c3 = ws.verify_c3

    # Round 1
    r1_loc = torch.empty((bs * k, c1, 4), dtype=torch.float32, device=dev)
    _verify_r1_chunk_kernel[(bs * k, c1)](
        target_shard_logits,
        target_shard_logits.stride(0),
        draft_tokens,
        draft_tokens.stride(0),
        temps_1d,
        top_ks_1d,
        r1_loc,
        v_valid,
        v_start,
        v_real,
        K=k,
        C1=c1,
        CHUNK_SPAN=triton.cdiv(v_valid, c1),
        BLOCK=2048,
        num_warps=8,
    )
    g1 = ws.gather(0, r1_loc.reshape(bs * k, c1 * 4))

    # Round 2
    r2_loc = torch.empty((bs * (k - 1), c2), dtype=torch.float32, device=dev)
    _verify_r2_chunk_kernel[(bs * (k - 1), c2)](
        target_shard_logits,
        target_shard_logits.stride(0),
        g1,
        g1.stride(0),
        g1.stride(1),
        temps_1d,
        top_ks_1d,
        min_ps_arg,
        r2_loc,
        v_valid,
        v_start,
        v_real,
        K=k,
        TP=tp_size,
        C1=c1,
        C2=c2,
        CHUNK_SPAN=triton.cdiv(v_valid, c2),
        BLOCK=2048,
        HAS_MIN_P=has_min_p,
        num_warps=8,
    )
    g2 = ws.gather(1, r2_loc)

    # Round 3 (DRAFT_IS_PROBS=False, reading strided draft_shards + q_stats)
    r3_loc = torch.empty((bs, c3, 4), dtype=torch.float32, device=dev)
    _verify_r3_chunk_kernel[(bs, c3)](
        target_shard_logits,
        target_shard_logits.stride(0),
        draft_shards,
        draft_shards.stride(0),
        draft_shards.stride(1),
        g1,
        g1.stride(0),
        g1.stride(1),
        g2,
        g2.stride(0),
        g2.stride(1),
        q_stats,
        q_stats.stride(0),
        q_stats.stride(1),
        draft_tokens,
        draft_tokens.stride(0),
        temps_1d,
        top_ks_1d,
        min_ps_arg,
        seeds_arg,
        ws.step_counter,
        req_pool_indices,
        seq_lens,
        r3_loc,
        v_valid,
        v_start,
        v_real,
        K=k,
        TP=tp_size,
        C1=c1,
        C2=c2,
        C3=c3,
        CHUNK_SPAN=triton.cdiv(v_valid, c3),
        BLOCK=2048,
        TAG_COIN_VAL=TAG_COIN,
        TAG_RESID_VAL=TAG_RESID,
        TAG_PF_VAL=TAG_PFALLBACK,
        HAS_MIN_P=has_min_p,
        HAS_SEEDS=has_seeds,
        DRAFT_IS_PROBS=False,
        USE_Q_INV_T=True,
        num_warps=8,
    )
    g3 = ws.gather(2, r3_loc.reshape(bs, c3 * 4))

    accept_lens = torch.empty((bs,), dtype=torch.int32, device=dev)
    _verify_finalize_kernel[(bs,)](
        g1,
        g1.stride(0),
        g1.stride(1),
        g2,
        g2.stride(0),
        g2.stride(1),
        g3,
        g3.stride(0),
        g3.stride(1),
        q_stats,
        q_stats.stride(0),
        q_stats.stride(1),
        draft_shards,
        draft_shards.stride(0),
        draft_shards.stride(1),
        draft_tokens,
        draft_tokens.stride(0),
        retrieve_index,
        retrieve_index.stride(0),
        temps_1d,
        top_ks_1d,
        min_ps_arg,
        seeds_arg,
        ws.step_counter,
        req_pool_indices,
        seq_lens,
        predict_out,
        accept_lens,
        num_correct_drafts_out,
        accept_index_out,
        accept_index_out.stride(0),
        v_real,
        K=k,
        TP=tp_size,
        C1=c1,
        C2=c2,
        C3=c3,
        TAG_COIN_VAL=TAG_COIN,
        HAS_MIN_P=has_min_p,
        HAS_SEEDS=has_seeds,
        DRAFT_IS_PROBS=False,
        HAS_RETRIEVE_IDX=True,
        WRITE_NUM_CORRECT=True,
        num_warps=1,
    )
    ws.step_counter.add_(1)

    if debug_verify_sync and not torch.cuda.is_current_stream_capturing():
        _debug_check_verify_sync(
            tp_group=tp_group,
            accept_lens=accept_lens,
            accept_index_out=accept_index_out,
            predict_out=predict_out,
            label="sharded verify (packed)",
        )
    return accept_lens
