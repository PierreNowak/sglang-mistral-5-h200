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
"""Triton kernels for dynamic one-sided NVLink EP per-chunk expert loans."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _hist_global_phys_ids_kernel(
    ids_ptr,
    hist_ptr,
    n_elems,
    NUM_EXPERTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Accumulate per-expert global physical route counts into ``hist_ptr``."""
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    e = tl.load(ids_ptr + offs, mask=m, other=-1)
    valid = m & (e >= 0) & (e < NUM_EXPERTS)
    tl.atomic_add(hist_ptr + tl.where(valid, e, 0), tl.where(valid, 1, 0))


@triton.jit
def _plan_ep_chunk_loan_kernel(
    hist_ptr,
    plan_out_ptr,  # [MAX_L + 1, 4] int32; row 0 col 0 = num_loans
    EP_SIZE: tl.constexpr,
    E_LOCAL: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    MAX_L: tl.constexpr,
    SLOT_BUDGET: tl.constexpr,
    WAVE_FIXED_MS: tl.constexpr,
    ROUTE_US_PER_K: tl.constexpr,
    LOAN_FIXED_MS: tl.constexpr,
    LOAN_US_PER_K: tl.constexpr,
    MIN_SAVE_MS: tl.constexpr,
):
    """Single-block deterministic greedy wave-aware EP expert loan planner.

    Models per-rank prefill makespan from the wave slot budget (``SLOT_BUDGET``)
    and calibrated cost constants (``WAVE_FIXED_MS``, ``ROUTE_US_PER_K``,
    ``LOAN_FIXED_MS``, ``LOAN_US_PER_K``). Iteratively picks up to ``MAX_L``
    ``(src_rank, dst_rank, global_expert_id, frac_k_of_64)`` loans that reduce
    the max-rank makespan, emitting zero loans if net savings are below
    ``MIN_SAVE_MS``.
    """
    offs_e = tl.arange(0, NUM_EXPERTS)
    cnt_e = tl.load(hist_ptr + offs_e).to(tl.int32)
    used_e = tl.zeros([NUM_EXPERTS], dtype=tl.int32)

    # Rank loads over power-of-two vector of length 8 (supports EP_SIZE <= 8)
    offs_r = tl.arange(0, 8)
    r_valid = offs_r < EP_SIZE
    rank_load = tl.zeros([8], dtype=tl.int32)
    for r in tl.static_range(0, EP_SIZE):
        rmask = (offs_e >= r * E_LOCAL) & (offs_e < (r + 1) * E_LOCAL)
        rl = tl.sum(tl.where(rmask, cnt_e, 0), axis=0)
        rank_load = tl.where(offs_r == r, rl, rank_load)

    dst_loan_load = tl.zeros([8], dtype=tl.int32)
    dst_loan_cnt = tl.zeros([8], dtype=tl.int32)

    # Baseline makespan across EP ranks (in ms)
    w_base = (rank_load + SLOT_BUDGET - 1) // SLOT_BUDGET
    w_base = tl.where(rank_load > 0, w_base, 0)
    t_base = w_base.to(tl.float32) * WAVE_FIXED_MS + rank_load.to(tl.float32) * (
        ROUTE_US_PER_K * 1e-6
    )
    base_makespan = tl.max(tl.where(r_valid, t_base, -1.0), axis=0)
    cur_makespan = base_makespan

    num_loans = tl.full([], 0, dtype=tl.int32)

    for _step in tl.static_range(0, MAX_L):
        # Current total time per rank
        w_cur = (rank_load + SLOT_BUDGET - 1) // SLOT_BUDGET
        w_cur = tl.where(rank_load > 0, w_cur, 0)
        t_main = w_cur.to(tl.float32) * WAVE_FIXED_MS + rank_load.to(tl.float32) * (
            ROUTE_US_PER_K * 1e-6
        )
        t_loan = tl.where(
            dst_loan_load > 0,
            LOAN_FIXED_MS + dst_loan_load.to(tl.float32) * (LOAN_US_PER_K * 1e-6),
            0.0,
        )
        t_tot = t_main + t_loan

        # Bottleneck rank (highest t_tot) and lightest eligible borrower
        src_r = tl.argmax(tl.where(r_valid, t_tot, -1.0), axis=0).to(tl.int32)
        dst_ok = r_valid & (offs_r != src_r) & (dst_loan_cnt < MAX_L)
        dst_r = tl.argmin(tl.where(dst_ok, t_tot, 1e9), axis=0).to(tl.int32)

        # Hottest unused expert currently owned by src_r
        in_src = (
            (offs_e >= src_r * E_LOCAL)
            & (offs_e < (src_r + 1) * E_LOCAL)
            & (used_e == 0)
        )
        masked_cnt = tl.where(in_src, cnt_e, -1)
        best_e = tl.argmax(masked_cnt, axis=0).to(tl.int32)
        best_e_cnt = tl.max(masked_cnt, axis=0)

        src_ld = tl.sum(tl.where(offs_r == src_r, rank_load, 0), axis=0)
        src_dl = tl.sum(tl.where(offs_r == src_r, dst_loan_load, 0), axis=0)
        dst_ld = tl.sum(tl.where(offs_r == dst_r, rank_load, 0), axis=0)
        dst_dl = tl.sum(tl.where(offs_r == dst_r, dst_loan_load, 0), axis=0)

        # Max time of all other ranks (neither src nor dst)
        other_max = tl.max(
            tl.where(r_valid & (offs_r != src_r) & (offs_r != dst_r), t_tot, -1.0),
            axis=0,
        )

        # Search split fraction k in {8, 16, 24, 32, 40, 48, 56, 64}
        best_ms = cur_makespan
        best_k = tl.full([], 0, dtype=tl.int32)
        best_mv = tl.full([], 0, dtype=tl.int32)
        for fk in tl.static_range(8, 65, 8):
            mv = (best_e_cnt * fk) // 64
            ns_ld = src_ld - mv
            nd_dl = dst_dl + mv
            ns_w = (ns_ld + SLOT_BUDGET - 1) // SLOT_BUDGET
            ns_w = tl.where(ns_ld > 0, ns_w, 0)
            ns_t = (
                ns_w.to(tl.float32) * WAVE_FIXED_MS
                + ns_ld.to(tl.float32) * (ROUTE_US_PER_K * 1e-6)
                + tl.where(
                    src_dl > 0,
                    LOAN_FIXED_MS + src_dl.to(tl.float32) * (LOAN_US_PER_K * 1e-6),
                    0.0,
                )
            )
            nd_w = (dst_ld + SLOT_BUDGET - 1) // SLOT_BUDGET
            nd_w = tl.where(dst_ld > 0, nd_w, 0)
            nd_t = (
                nd_w.to(tl.float32) * WAVE_FIXED_MS
                + dst_ld.to(tl.float32) * (ROUTE_US_PER_K * 1e-6)
                + LOAN_FIXED_MS
                + nd_dl.to(tl.float32) * (LOAN_US_PER_K * 1e-6)
            )
            ms = tl.maximum(other_max, tl.maximum(ns_t, nd_t))
            better = (src_r != dst_r) & (mv > 0) & (ms < best_ms - 1e-4)
            best_ms = tl.where(better, ms, best_ms)
            best_k = tl.where(better, fk, best_k)
            best_mv = tl.where(better, mv, best_mv)

        take = best_k > 0
        if take:
            row_base = (num_loans + 1) * 4
            tl.store(plan_out_ptr + row_base + 0, src_r)
            tl.store(plan_out_ptr + row_base + 1, dst_r)
            tl.store(plan_out_ptr + row_base + 2, best_e)
            tl.store(plan_out_ptr + row_base + 3, best_k)
            num_loans += 1
            cur_makespan = best_ms
            used_e = tl.where(offs_e == best_e, 1, used_e)
            rank_load = tl.where(offs_r == src_r, rank_load - best_mv, rank_load)
            dst_loan_load = tl.where(
                offs_r == dst_r, dst_loan_load + best_mv, dst_loan_load
            )
            dst_loan_cnt = tl.where(offs_r == dst_r, dst_loan_cnt + 1, dst_loan_cnt)

    # Gate on minimum net savings so balanced chunks take zero loan overhead
    saved = base_makespan - cur_makespan
    final_n = tl.where((num_loans > 0) & (saved >= MIN_SAVE_MS), num_loans, 0)
    tl.store(plan_out_ptr + 0, final_n)


@triton.jit
def _remap_ep_loan_kernel(
    global_ids_ptr,  # [M, TOPK] int32 (global physical expert IDs, or -1 if pad)
    plan_ptr,  # [MAX_L + 1, 4] int32
    local_ids_out_ptr,  # [M, TOPK] int32
    loan_ids_out_ptr,  # [M, TOPK] int32
    M,
    MY_RANK: tl.constexpr,
    EP_START: tl.constexpr,
    E_LOCAL: tl.constexpr,
    TOPK: tl.constexpr,
    MAX_L: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Apply broadcasted loan plan to global physical IDs -> (local_ids, loan_ids).

    Every valid ``(t, k)`` route is assigned to exactly one rank:
    - If matched by loan ``s`` and ``hash(t) < frac_k``:
        * ``src_rank`` masks it to ``-1``;
        * ``dst_rank`` places it in ``loan_ids_out`` at ``dst_slot`` (and ``-1`` in ``local_ids``).
    - Otherwise: standard EP-local ownership (``eid - EP_START`` if in ``[EP_START, EP_START + E_LOCAL)``).
    """
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    tm = t_offs < M
    k_offs = tl.arange(0, 16)
    km = k_offs < TOPK
    mask = tm[:, None] & km[None, :]

    offs = t_offs[:, None] * TOPK + k_offs[None, :]
    gid = tl.load(global_ids_ptr + offs, mask=mask, other=-1)

    # Default EP-local ownership
    loc = gid - EP_START
    local_id = tl.where((gid >= 0) & (loc >= 0) & (loc < E_LOCAL), loc, -1)
    loan_id = tl.full([BLOCK_T, 16], -1, dtype=tl.int32)

    n_loans = tl.load(plan_ptr + 0)
    if n_loans > 0:
        # Deterministic Knuth multiplicative hash in [0, 63] immune to contiguous bursts
        h_val = ((t_offs.to(tl.uint32) * 2654435761) >> 26) & 63
        h_i32 = h_val.to(tl.int32)[:, None]

        dst_slot = tl.full([], 0, dtype=tl.int32)
        for s in tl.static_range(0, MAX_L):
            if s < n_loans:
                row_base = (s + 1) * 4
                src_r = tl.load(plan_ptr + row_base + 0)
                dst_r = tl.load(plan_ptr + row_base + 1)
                eid = tl.load(plan_ptr + row_base + 2)
                frac_k = tl.load(plan_ptr + row_base + 3)

                hit = (gid == eid) & (h_i32 < frac_k)
                if src_r == MY_RANK:
                    local_id = tl.where(hit, -1, local_id)
                if dst_r == MY_RANK:
                    loan_id = tl.where(hit, dst_slot, loan_id)
                    dst_slot += 1

    tl.store(local_ids_out_ptr + offs, local_id, mask=mask)
    tl.store(loan_ids_out_ptr + offs, loan_id, mask=mask)
