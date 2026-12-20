# Adapted from the Triton sparse MQA kernels of Mistral's NemoChonk reference
# implementation (https://github.com/mistral/Mistral5-NemoChonk-Preview).
"""Triton sparse MQA over ``[K (256) | V (256)]`` rows, the FlashMLA SM100
sparse-MQA fallback.

- ``triton_sparse_mqa_fwd``: BF16 ``[K | V]`` rows.
- ``triton_sparse_mqa_fp8_fwd``: 528-byte ``fp8_ds_mla`` rows
  ``[K e4m3 (256) | V e4m3 (256) | 4 fp32 power-of-two scales]``.
- ``triton_sparse_mqa_fp8_gather_bf16``: exact dequantization of selected FP8
  rows into a BF16 ``[K | V]`` workspace.

The attention kernels take 1..128 query heads, a per-row ``topk_length``, and
mask ``-1`` / out-of-range indices without reading those rows; they return
``(out, max_logits, lse)`` with a natural-log LSE (``+inf`` on empty rows).
They run on SM90 and SM100.
"""

import functools

import torch
import triton
import triton.language as tl

FP8_ROW_BYTES = 528
LOG2E = 1.4426950408889634
LOGE2 = 0.6931471805599453

_HEAD_DIM = 256
_GROUP_SIZE = 128
_MAX_NUM_HEADS = 128

_BLOCK_N = 64
_MERGE_BLOCK_DV = 128
_KV_SPLITS_CANDIDATES = (1, 2, 4, 8, 16)
_MIN_TOPK_PER_SPLIT = 128
_MIN_TOPK_PER_EXTRA_SPLIT = 256


@triton.jit
def _online_softmax_update(
    qk: tl.tensor,
    mask_h: tl.tensor,
    mask_kv: tl.tensor,
    e_max: tl.tensor,
    e_sum: tl.tensor,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Exact online-softmax step in base-2 without a finite logit sentinel."""
    qk = tl.where(mask_h[:, None] & mask_kv[None, :], qk, -float("inf"))
    tile_max = tl.max(qk, axis=1)
    n_e_max = tl.maximum(tile_max, e_max)
    # Guard `-inf - (-inf) = NaN` when both `e_max` and the entire tile are -inf.
    safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
    re_scale = tl.exp2(e_max - safe_max)
    p = tl.where(
        mask_h[:, None] & mask_kv[None, :], tl.exp2(qk - safe_max[:, None]), 0.0
    )
    e_sum = e_sum * re_scale + tl.sum(p, axis=1)
    return p, re_scale, n_e_max, e_sum


@triton.jit
def _compute_bf16_tile(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor]:
    offs_d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr
        + cur_q * stride_q_token
        + cur_head[:, None] * stride_q_head
        + offs_d[None, :],
        mask=mask_h[:, None],
        other=0.0,
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        k_t = tl.load(
            kv_ptr + row_offs[:, None] + offs_d[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k_t)) * sm_scale_log2
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v = tl.load(
            kv_ptr + row_offs[:, None] + (HEAD_DIM + offs_d)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)

    return acc, e_max, e_sum


@triton.jit
def _compute_fp8_tile(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    cur_q: tl.tensor,
    cur_head: tl.tensor,
    mask_h: tl.tensor,
    split_start: tl.tensor,
    loop_end: tl.tensor,
    seq_kv: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
) -> tuple[tl.tensor, tl.tensor, tl.tensor, tl.tensor]:
    """Direct FP8 `fp8_ds_mla` sparse MQA loop.

    Each 528-byte row holds `[K0(128) | K1(128) | V0(128) | V1(128) | 4 fp32
    power-of-two scales]`. Factoring each 128-element group's scalar scale out
    of the dot product avoids per-element dequantization of K and V tiles while
    preserving exact power-of-two scaling.
    """
    offs_g = tl.arange(0, GROUP_SIZE)
    q_base = q_ptr + cur_q * stride_q_token + cur_head[:, None] * stride_q_head
    q0 = tl.load(q_base + offs_g[None, :], mask=mask_h[:, None], other=0.0)
    q1 = tl.load(
        q_base + (GROUP_SIZE + offs_g)[None, :], mask=mask_h[:, None], other=0.0
    )

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    acc0 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK_H, GROUP_SIZE], dtype=tl.float32)

    idx_base = indices_ptr + cur_q * stride_indices_token
    for start in range(split_start, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < loop_end
        indices = tl.load(idx_base + offs_n, mask=mask_n, other=-1)
        mask_kv = mask_n & (indices >= 0) & (indices < seq_kv)
        row_offs = indices.to(tl.int64) * stride_kv_token

        scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE
        sk0 = tl.load(
            scale_base.to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sk1 = tl.load(
            (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sv0 = tl.load(
            (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )
        sv1 = tl.load(
            (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_kv, other=0.0
        )

        k0_t = tl.load(
            kv_fp8_ptr + row_offs[:, None] + offs_g[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        k1_t = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        qk = (
            tl.dot(q0, tl.trans(k0_t)) * sk0[None, :]
            + tl.dot(q1, tl.trans(k1_t)) * sk1[None, :]
        ) * (sm_scale_log2)
        p, re_scale, e_max, e_sum = _online_softmax_update(
            qk, mask_h, mask_kv, e_max, e_sum
        )

        v0 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        v1 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_kv[:, None],
            other=0.0,
        ).to(q0.dtype)
        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

    return acc0, acc1, e_max, e_sum


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_final_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    offs_d = tl.arange(0, HEAD_DIM)
    out_vals = tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
        out_ptr.dtype.element_ty
    )
    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_d[None, :],
        out_vals,
        mask=mask_h[:, None],
    )
    lse = tl.where(
        has_valid,
        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,
        float("inf"),
    )
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_bf16_split_kernel(
    q_ptr: tl.tensor,
    kv_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    sm_scale_log2: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc, e_max, e_sum = _compute_bf16_tile(
        q_ptr,
        kv_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        HEAD_DIM=HEAD_DIM,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_d = tl.arange(0, HEAD_DIM)
    tl.store(
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_id * stride_mid_split
        + offs_d[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    mlse_off = (
        cur_q * stride_mlse_token
        + cur_head * stride_mlse_head
        + split_id * stride_mlse_split
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_final_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    sm_scale_log2: tl.tensor,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    loop_end = index_topk
    if HAS_TOPK_LENGTH:
        loop_end = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        0,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    offs_g = tl.arange(0, GROUP_SIZE)
    out_base = out_ptr + cur_q * stride_out_token + cur_head[:, None] * stride_out_head
    tl.store(
        out_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    tl.store(
        out_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    lse = tl.where(
        has_valid,
        (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL,
        float("inf"),
    )
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
    tl.store(lse_ptr + lse_off, lse, mask=mask_h)
    tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["seq_kv", "h_q", "index_topk", "sm_scale_log2"],
    do_not_specialize_on_alignment=["topk_length_ptr"],
)
def _sparse_mqa_fp8_split_kernel(
    q_ptr: tl.tensor,
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    indices_ptr: tl.tensor,
    topk_length_ptr: tl.tensor,
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    seq_kv: tl.tensor,
    h_q: tl.tensor,
    index_topk: tl.tensor,
    stride_q_token: tl.tensor,
    stride_q_head: tl.tensor,
    stride_kv_token: tl.tensor,
    stride_indices_token: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    sm_scale_log2: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_TOPK_LENGTH: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q

    eff_topk = index_topk
    if HAS_TOPK_LENGTH:
        eff_topk = tl.minimum(tl.load(topk_length_ptr + cur_q), index_topk)
    eff_topk = tl.maximum(eff_topk, 0)

    split_topk = tl.cdiv(eff_topk, NUM_KV_SPLITS)
    split_start = split_id * split_topk
    loop_end = tl.minimum(split_start + split_topk, eff_topk)

    acc0, acc1, e_max, e_sum = _compute_fp8_tile(
        q_ptr,
        kv_fp8_ptr,
        kv_u8_ptr,
        indices_ptr,
        cur_q,
        cur_head,
        mask_h,
        split_start,
        loop_end,
        seq_kv,
        stride_q_token,
        stride_q_head,
        stride_kv_token,
        stride_indices_token,
        sm_scale_log2,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        GROUP_SIZE=GROUP_SIZE,
    )

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)
    offs_g = tl.arange(0, GROUP_SIZE)
    mid_base = (
        mid_out_ptr
        + cur_q * stride_mid_token
        + cur_head[:, None] * stride_mid_head
        + split_id * stride_mid_split
    )
    tl.store(
        mid_base + offs_g[None, :],
        tl.where(has_valid[:, None], acc0 / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    tl.store(
        mid_base + (GROUP_SIZE + offs_g)[None, :],
        tl.where(has_valid[:, None], acc1 / e_sum_safe[:, None], 0.0),
        mask=mask_h[:, None],
    )
    mlse_off = (
        cur_q * stride_mlse_token
        + cur_head * stride_mlse_head
        + split_id * stride_mlse_split
    )
    lse = tl.where(has_valid, (e_max + tl.log2(e_sum_safe)) * LOGE2_VAL, -float("inf"))
    max_l = tl.where(has_valid, e_max * LOGE2_VAL, -float("inf"))
    tl.store(mid_lse_ptr + mlse_off, lse, mask=mask_h)
    tl.store(mid_max_ptr + mlse_off, max_l, mask=mask_h)


@triton.jit(do_not_specialize=["h_q"])
def _sparse_mqa_merge_kernel(
    mid_out_ptr: tl.tensor,
    mid_lse_ptr: tl.tensor,
    mid_max_ptr: tl.tensor,
    out_ptr: tl.tensor,
    max_logits_ptr: tl.tensor,
    lse_ptr: tl.tensor,
    h_q: tl.tensor,
    stride_mid_token: tl.tensor,
    stride_mid_head: tl.tensor,
    stride_mid_split: tl.tensor,
    stride_mlse_token: tl.tensor,
    stride_mlse_head: tl.tensor,
    stride_mlse_split: tl.tensor,
    stride_out_token: tl.tensor,
    stride_out_head: tl.tensor,
    stride_lse_token: tl.tensor,
    stride_lse_head: tl.tensor,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_DV_TILE: tl.constexpr,
) -> None:
    cur_q = tl.program_id(0).to(tl.int64)
    cur_head_group = tl.program_id(1)
    cur_dv_tile = tl.program_id(2)
    cur_head = cur_head_group * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < h_q
    offs_dv = cur_dv_tile * BLOCK_DV_TILE + tl.arange(0, BLOCK_DV_TILE)

    e_max = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
    max_l = tl.full([BLOCK_H], -float("inf"), dtype=tl.float32)
    acc = tl.zeros([BLOCK_H, BLOCK_DV_TILE], dtype=tl.float32)

    mid_base = (
        mid_out_ptr + cur_q * stride_mid_token + cur_head[:, None] * stride_mid_head
    )
    mlse_base = cur_q * stride_mlse_token + cur_head * stride_mlse_head

    for s in tl.static_range(NUM_KV_SPLITS):
        tv = tl.load(
            mid_base + s * stride_mid_split + offs_dv[None, :],
            mask=mask_h[:, None],
            other=0.0,
        )
        tlogic = tl.load(
            mid_lse_ptr + mlse_base + s * stride_mlse_split,
            mask=mask_h,
            other=-float("inf"),
        )
        tmax = tl.load(
            mid_max_ptr + mlse_base + s * stride_mlse_split,
            mask=mask_h,
            other=-float("inf"),
        )
        max_l = tl.maximum(max_l, tmax)
        n_e_max = tl.maximum(tlogic, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        old_scale = tl.exp(e_max - safe_max)
        exp_logic = tl.exp(tlogic - safe_max)
        acc = acc * old_scale[:, None] + exp_logic[:, None] * tv
        e_sum = e_sum * old_scale + exp_logic
        e_max = n_e_max

    has_valid = e_sum > 0.0
    e_sum_safe = tl.where(has_valid, e_sum, 1.0)

    tl.store(
        out_ptr
        + cur_q * stride_out_token
        + cur_head[:, None] * stride_out_head
        + offs_dv[None, :],
        tl.where(has_valid[:, None], acc / e_sum_safe[:, None], 0.0).to(
            out_ptr.dtype.element_ty
        ),
        mask=mask_h[:, None],
    )
    if cur_dv_tile == 0:
        lse = tl.where(
            has_valid,
            e_max + tl.log(e_sum_safe),
            float("inf"),
        )
        lse_off = cur_q * stride_lse_token + cur_head * stride_lse_head
        tl.store(lse_ptr + lse_off, lse, mask=mask_h)
        tl.store(max_logits_ptr + lse_off, max_l, mask=mask_h)


@triton.jit(
    do_not_specialize=["s_kv", "num_rows"],
    do_not_specialize_on_alignment=["rows_ptr"],
)
def _gather_mqa_fp8_rows_kernel(
    kv_fp8_ptr: tl.tensor,
    kv_u8_ptr: tl.tensor,
    kv_row_stride: tl.tensor,
    s_kv: tl.tensor,
    rows_ptr: tl.tensor,
    num_rows: tl.tensor,
    out_ptr: tl.tensor,
    out_row_stride: tl.tensor,
    GROUP_SIZE: tl.constexpr,
) -> None:
    row = tl.program_id(0).to(tl.int64)
    if row >= num_rows:
        return
    idx = tl.load(rows_ptr + row)
    valid = (idx >= 0) & (idx < s_kv)
    src_off = idx.to(tl.int64) * kv_row_stride
    dst_base = out_ptr + row * out_row_stride
    cols = tl.arange(0, GROUP_SIZE)
    scale_base = kv_u8_ptr + src_off + 4 * GROUP_SIZE
    for g in tl.static_range(4):
        scale = tl.load(
            (scale_base + g * 4).to(tl.pointer_type(tl.float32)),
            mask=valid,
            other=0.0,
        )
        vals = tl.load(
            kv_fp8_ptr + src_off + g * GROUP_SIZE + cols,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dst_base + g * GROUP_SIZE + cols,
            (vals * scale).to(tl.bfloat16),
        )


@functools.lru_cache(maxsize=256)
def _choose_num_kv_splits(
    num_tokens: int, num_head_groups: int, index_topk: int, sm_count: int
) -> int:
    baseline = num_tokens * num_head_groups
    if baseline <= 0 or index_topk <= _MIN_TOPK_PER_SPLIT:
        return 1
    max_useful = min(
        triton.next_power_of_2(max(1, index_topk // _MIN_TOPK_PER_SPLIT)),
        max(_KV_SPLITS_CANDIDATES),
    )
    num_splits = 1
    while num_splits < max_useful and (
        baseline * num_splits < sm_count
        or (
            baseline * num_splits < 2 * sm_count
            and index_topk // num_splits > _MIN_TOPK_PER_EXTRA_SPLIT
        )
    ):
        num_splits *= 2
    return num_splits


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _block_h_for(num_heads: int) -> int:
    return min(64, max(16, triton.next_power_of_2(num_heads)))


def _run_sparse_mqa(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None,
    topk_length: torch.Tensor | None,
    out: torch.Tensor | None,
    num_splits: int | None,
    *,
    is_fp8: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert attn_sink is None, (
        f"Triton sparse MQA does not support attn_sink, got {tuple(attn_sink.shape)}"
    )
    assert q.ndim == 3 and kv.ndim == 3 and indices.ndim == 3, (
        f"Expected 3D q, kv, and indices, got shapes {tuple(q.shape)}, "
        f"{tuple(kv.shape)}, and {tuple(indices.shape)}"
    )
    assert q.dtype == torch.bfloat16, f"Expected bfloat16 q, got {q.dtype}"
    s_q, h_q, d = q.shape
    assert d == _HEAD_DIM, f"Expected head dim {_HEAD_DIM}, got {d}"
    assert 1 <= h_q <= _MAX_NUM_HEADS, f"Expected 1..{_MAX_NUM_HEADS} heads, got {h_q}"
    assert kv.shape[1] == 1, f"Expected MQA kv.shape[1] == 1, got {tuple(kv.shape)}"
    assert indices.shape[0] == s_q and indices.shape[1] == 1, (
        f"Expected indices shape ({s_q}, 1, K), got {tuple(indices.shape)}"
    )
    assert q.stride(-1) == 1 and kv.stride(-1) == 1 and indices.stride(-1) == 1, (
        f"Expected contiguous last dim on q, kv, and indices, got strides "
        f"{q.stride()}, {kv.stride()}, and {indices.stride()}"
    )
    if topk_length is not None:
        assert (
            topk_length.ndim == 1
            and topk_length.shape[0] == s_q
            and topk_length.stride(-1) == 1
        ), (
            f"Expected contiguous 1D topk_length of length {s_q}, got shape "
            f"{tuple(topk_length.shape)} and strides {topk_length.stride()}"
        )
    if is_fp8:
        assert kv.dtype == torch.uint8 and kv.shape[2] == FP8_ROW_BYTES, (
            f"Expected uint8 FP8 KV rows of {FP8_ROW_BYTES} bytes, got {kv.dtype} "
            f"{tuple(kv.shape)}"
        )
        assert kv.data_ptr() % 4 == 0 and kv.stride(0) % 4 == 0, (
            f"Expected 4-byte aligned FP8 KV cache and row stride, got "
            f"ptr%4={kv.data_ptr() % 4} and stride(0)={kv.stride(0)}"
        )
    else:
        assert kv.dtype == torch.bfloat16 and kv.shape[2] == 2 * _HEAD_DIM, (
            f"Expected bfloat16 KV rows of width {2 * _HEAD_DIM}, got {kv.dtype} "
            f"{tuple(kv.shape)}"
        )

    if out is None:
        out = torch.empty((s_q, h_q, _HEAD_DIM), dtype=q.dtype, device=q.device)
    else:
        assert out.shape == (s_q, h_q, _HEAD_DIM), (
            f"Expected out shape {(s_q, h_q, _HEAD_DIM)}, got {tuple(out.shape)}"
        )
        assert out.dtype == q.dtype, f"Expected out dtype {q.dtype}, got {out.dtype}"
        assert out.stride(-1) == 1, (
            f"Expected contiguous last dim on out, got strides {out.stride()}"
        )
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=q.device)
    if s_q == 0:
        return out, max_logits, lse

    block_h = _block_h_for(h_q)
    num_head_groups = triton.cdiv(h_q, block_h)
    index_topk = indices.shape[2]
    if num_splits is None or num_splits <= 0:
        sm_count = _num_sms(q.device.index)
        num_splits = _choose_num_kv_splits(s_q, num_head_groups, index_topk, sm_count)
    else:
        num_splits = min(num_splits, max(_KV_SPLITS_CANDIDATES))

    has_topk_length = topk_length is not None
    topk_len_arg = topk_length if topk_length is not None else q
    sm_scale_log2 = float(sm_scale) * LOG2E
    num_warps = 4 if block_h <= 32 else 8

    if num_splits == 1:
        grid = (s_q, num_head_groups)
        if is_fp8:
            _sparse_mqa_fp8_final_kernel[grid](
                q,
                kv.view(torch.float8_e4m3fn),
                kv,
                indices,
                topk_len_arg,
                out,
                max_logits,
                lse,
                kv.shape[0],
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv.stride(0),
                indices.stride(0),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_BLOCK_N,
                GROUP_SIZE=_GROUP_SIZE,
                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=2,
            )
        else:
            _sparse_mqa_bf16_final_kernel[grid](
                q,
                kv,
                indices,
                topk_len_arg,
                out,
                max_logits,
                lse,
                kv.shape[0],
                h_q,
                index_topk,
                q.stride(0),
                q.stride(1),
                kv.stride(0),
                indices.stride(0),
                out.stride(0),
                out.stride(1),
                lse.stride(0),
                lse.stride(1),
                sm_scale_log2,
                BLOCK_H=block_h,
                BLOCK_N=_BLOCK_N,
                HEAD_DIM=_HEAD_DIM,
                HAS_TOPK_LENGTH=has_topk_length,
                LOGE2_VAL=LOGE2,
                num_warps=num_warps,
                num_stages=3,
            )
        return out, max_logits, lse

    mid_out = torch.empty(
        (s_q, h_q, num_splits, _HEAD_DIM), dtype=torch.float32, device=q.device
    )
    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    mid_max = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=q.device)
    split_grid = (s_q, num_head_groups, num_splits)
    if is_fp8:
        _sparse_mqa_fp8_split_kernel[split_grid](
            q,
            kv.view(torch.float8_e4m3fn),
            kv,
            indices,
            topk_len_arg,
            mid_out,
            mid_lse,
            mid_max,
            kv.shape[0],
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv.stride(0),
            indices.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=_BLOCK_N,
            GROUP_SIZE=_GROUP_SIZE,
            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )
    else:
        _sparse_mqa_bf16_split_kernel[split_grid](
            q,
            kv,
            indices,
            topk_len_arg,
            mid_out,
            mid_lse,
            mid_max,
            kv.shape[0],
            h_q,
            index_topk,
            q.stride(0),
            q.stride(1),
            kv.stride(0),
            indices.stride(0),
            mid_out.stride(0),
            mid_out.stride(1),
            mid_out.stride(2),
            mid_lse.stride(0),
            mid_lse.stride(1),
            mid_lse.stride(2),
            sm_scale_log2,
            NUM_KV_SPLITS=num_splits,
            BLOCK_H=block_h,
            BLOCK_N=_BLOCK_N,
            HEAD_DIM=_HEAD_DIM,
            HAS_TOPK_LENGTH=has_topk_length,
            LOGE2_VAL=LOGE2,
            num_warps=num_warps,
            num_stages=2,
        )

    base_merge_ctas = s_q * num_head_groups
    if base_merge_ctas < 16:
        merge_block_dv = 16
        merge_warps = 2
    elif base_merge_ctas < 32:
        merge_block_dv = 32
        merge_warps = 2
    else:
        merge_block_dv = _MERGE_BLOCK_DV
        merge_warps = 4
    num_dv_tiles = _HEAD_DIM // merge_block_dv
    _sparse_mqa_merge_kernel[(s_q, num_head_groups, num_dv_tiles)](
        mid_out,
        mid_lse,
        mid_max,
        out,
        max_logits,
        lse,
        h_q,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        NUM_KV_SPLITS=num_splits,
        BLOCK_H=block_h,
        BLOCK_DV_TILE=merge_block_dv,
        num_warps=merge_warps,
    )
    return out, max_logits, lse


def triton_sparse_mqa_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton BF16 sparse MQA attention (`[K (256) | V (256)]` rows)."""
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=False,
    )


def triton_sparse_mqa_fp8_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    attn_sink: torch.Tensor | None = None,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Triton FP8 (`fp8_ds_mla`) sparse MQA attention (528-byte rows)."""
    return _run_sparse_mqa(
        q,
        kv,
        indices,
        sm_scale,
        attn_sink,
        topk_length,
        out,
        num_splits,
        is_fp8=True,
    )


def triton_sparse_mqa_fp8_gather_bf16(
    kv: torch.Tensor,
    rows: torch.Tensor,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize selected 528-byte FP8 sparse MQA rows into BF16 `[K | V]`
    rows, writing zeros for row indices outside `[0, kv.shape[0])`."""
    assert kv.ndim == 3 and kv.shape[1] == 1 and kv.shape[2] == FP8_ROW_BYTES, (
        f"Expected kv shape (S_kv, 1, {FP8_ROW_BYTES}), got {tuple(kv.shape)}"
    )
    assert kv.dtype == torch.uint8, f"Expected uint8 FP8 kv cache, got {kv.dtype}"
    assert kv.stride(-1) == 1 and kv.data_ptr() % 4 == 0 and kv.stride(0) % 4 == 0, (
        f"Expected 4-byte aligned FP8 kv with contiguous rows, got "
        f"ptr%4={kv.data_ptr() % 4} and strides {kv.stride()}"
    )
    assert rows.ndim == 1 and rows.dtype == torch.int32 and rows.stride(-1) == 1, (
        f"Expected contiguous 1D int32 rows, got {rows.dtype} shape "
        f"{tuple(rows.shape)} strides {rows.stride()}"
    )
    num_rows = rows.shape[0]
    if out is None:
        out = torch.empty(
            (num_rows, 1, 2 * _HEAD_DIM), dtype=torch.bfloat16, device=kv.device
        )
    else:
        assert out.shape == (num_rows, 1, 2 * _HEAD_DIM), (
            f"Expected out shape {(num_rows, 1, 2 * _HEAD_DIM)}, got {tuple(out.shape)}"
        )
        assert out.dtype == torch.bfloat16, f"Expected bfloat16 out, got {out.dtype}"
        assert out.stride(-1) == 1, (
            f"Expected contiguous last dim on out, got strides {out.stride()}"
        )
    if num_rows == 0:
        return out
    _gather_mqa_fp8_rows_kernel[(num_rows,)](
        kv.view(torch.float8_e4m3fn),
        kv,
        kv.stride(0),
        kv.shape[0],
        rows,
        num_rows,
        out,
        out.stride(0),
        GROUP_SIZE=_GROUP_SIZE,
        num_warps=2,
    )
    return out


_UNION_GROUP_SIZE = 16
_UNION_MAX_SEQ_KV = 114_688
_UNION_DEDUP_MOD = None
_UNION_WGMMA_MOD = None
_UNION_SCRATCH_CACHE: dict[
    torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]
] = {}


def _jit_sm90_sparse_mqa_union_wgmma():
    global _UNION_WGMMA_MOD
    if _UNION_WGMMA_MOD is None:
        from sglang.kernels.jit.utils import load_jit

        _UNION_WGMMA_MOD = load_jit(
            "sm90_sparse_mqa_union_wgmma",
            cuda_files=["attention/sm90_sparse_mqa_union_wgmma.cuh"],
            cuda_wrappers=[
                (
                    "run_union_wgmma",
                    "sglang::sm90_sparse_mqa_wgmma::run_union_wgmma",
                ),
            ],
        )
    return _UNION_WGMMA_MOD


def _jit_sm90_sparse_mqa_union_dedup():
    global _UNION_DEDUP_MOD
    if _UNION_DEDUP_MOD is None:
        from sglang.kernels.jit.utils import load_jit

        _UNION_DEDUP_MOD = load_jit(
            "sm90_sparse_mqa_union_dedup",
            cuda_files=["attention/sm90_sparse_mqa_union_dedup.cuh"],
            cuda_wrappers=[
                (
                    "run_union_bitmap_g16",
                    "sglang::sm90_sparse_mqa_union::run_union_bitmap_g16",
                ),
            ],
        )
    return _UNION_DEDUP_MOD


def _get_union_scratch(
    device: torch.device, ng: int, u_stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    need = ng * u_stride
    cached = _UNION_SCRATCH_CACHE.get(device)
    if cached is not None and cached[0].numel() >= need and cached[2].numel() >= ng:
        return (
            cached[0][:need].view(ng, u_stride),
            cached[1][:need].view(ng, u_stride),
            cached[2][:ng],
        )
    alloc_elems = max(need, 512 * 32768)
    alloc_ng = max(ng, 1024)
    uidx_buf = torch.empty((alloc_elems,), dtype=torch.int32, device=device)
    ubits_buf = torch.empty((alloc_elems,), dtype=torch.int32, device=device)
    ulen_buf = torch.empty((alloc_ng,), dtype=torch.int32, device=device)
    _UNION_SCRATCH_CACHE[device] = (uidx_buf, ubits_buf, ulen_buf)
    return (
        uidx_buf[:need].view(ng, u_stride),
        ubits_buf[:need].view(ng, u_stride),
        ulen_buf[:ng],
    )


@triton.jit(do_not_specialize=["sm_scale_log2"])
def _sparse_mqa_union_bf16_kernel(
    q_ptr,
    kv_ptr,
    gtok_start_ptr,
    gtok_cnt_ptr,
    uidx_ptr,
    ubits_ptr,
    ulen_ptr,
    o_ptr,
    sm_scale_log2,
    stride_q_tok,
    stride_q_h,
    stride_kv_tok,
    stride_o_tok,
    stride_o_h,
    u_stride: tl.int64,
    H_BLK: tl.constexpr,
    G: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    g = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    t0 = tl.load(gtok_start_ptr + g).to(tl.int64)
    n_q = tl.load(gtok_cnt_ptr + g).to(tl.int64)
    GH: tl.constexpr = G * H_BLK
    r = tl.arange(0, GH)
    tok_in_g = r // H_BLK
    valid_tok = tok_in_g < n_q
    tok = t0 + tok_in_g
    h_of_row = h_blk * H_BLK + (r % H_BLK)
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = (
        q_ptr
        + tl.where(valid_tok, tok, 0)[:, None] * stride_q_tok
        + h_of_row[:, None] * stride_q_h
        + offs_d[None, :]
    )
    q = tl.load(q_base, mask=valid_tok[:, None], other=0.0)

    e_max = tl.full([GH], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([GH], dtype=tl.float32)
    acc = tl.zeros([GH, HEAD_DIM], dtype=tl.float32)

    u_len = tl.load(ulen_ptr + g)
    ub = g * u_stride
    offs_n = tl.arange(0, BLOCK_N)
    tok_bit = (1 << tok_in_g).to(tl.int32)
    for k0 in tl.range(0, u_len, BLOCK_N):
        inb = (k0 + offs_n) < u_len
        uidx = tl.load(uidx_ptr + ub + k0 + offs_n, mask=inb, other=-1)
        bits = tl.load(ubits_ptr + ub + k0 + offs_n, mask=inb, other=0)
        valid = inb & (uidx >= 0)
        row_offs = tl.where(valid, uidx, 0).to(tl.int64) * stride_kv_tok

        k_t = tl.load(
            kv_ptr + row_offs[:, None] + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k_t)) * sm_scale_log2
        sel = (((bits[None, :] & tok_bit[:, None]) != 0) & valid[None, :]) & valid_tok[
            :, None
        ]
        qk = tl.where(sel, qk, -float("inf"))

        m_new = tl.maximum(e_max, tl.max(qk, axis=1))
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        re_scale = tl.exp2(e_max - m_safe)
        p = tl.exp2(qk - m_safe[:, None])
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)

        v = tl.load(
            kv_ptr + row_offs[:, None] + (HEAD_DIM + offs_d)[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(q.dtype), v)
        e_max = m_new

    l_safe = tl.where(e_sum == 0.0, 1.0, e_sum)
    acc = acc / l_safe[:, None]
    o_base = (
        o_ptr
        + tl.where(valid_tok, tok, 0)[:, None] * stride_o_tok
        + h_of_row[:, None] * stride_o_h
        + offs_d[None, :]
    )
    tl.store(o_base, acc.to(o_ptr.dtype.element_ty), mask=valid_tok[:, None])


def build_sparse_mqa_union_groups(
    extend_lens_cpu: list[int],
    seq_lens_cpu: list[int],
    device: torch.device,
) -> tuple[
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None,
    list[tuple[int, int]],
]:
    """Partition prefill requests into per-request G=16 union groups (zero
    cross-request straddling) for requests with ``seq_len <= 114,688``, and
    return fallback token ranges ``(start, end)`` for any request exceeding it."""
    from sglang.srt.utils.device import async_h2d

    g_tok_start: list[int] = []
    g_tok_cnt: list[int] = []
    g_kv_start: list[int] = []
    g_kv_len: list[int] = []
    fallback_ranges: list[tuple[int, int]] = []
    max_kv_span = 0

    tok_off = 0
    kv_off = 0
    for ext_l, seq_l in zip(extend_lens_cpu, seq_lens_cpu):
        if ext_l <= 0:
            kv_off += seq_l
            continue
        if 0 < seq_l <= _UNION_MAX_SEQ_KV and ext_l >= 16:
            if seq_l > max_kv_span:
                max_kv_span = seq_l
            pos = 0
            while pos < ext_l:
                cnt = min(_UNION_GROUP_SIZE, ext_l - pos)
                g_tok_start.append(tok_off + pos)
                g_tok_cnt.append(cnt)
                g_kv_start.append(kv_off)
                g_kv_len.append(seq_l)
                pos += cnt
        else:
            fallback_ranges.append((tok_off, tok_off + ext_l))
        tok_off += ext_l
        kv_off += seq_l

    if not g_tok_start:
        return None, fallback_ranges

    packed = async_h2d(
        g_tok_start + g_tok_cnt + g_kv_start + g_kv_len,
        dtype=torch.int32,
        device=device,
    )
    ng = len(g_tok_start)
    return (
        packed[0:ng].contiguous(),
        packed[ng : 2 * ng].contiguous(),
        packed[2 * ng : 3 * ng].contiguous(),
        packed[3 * ng : 4 * ng].contiguous(),
        max_kv_span,
    ), fallback_ranges


def can_use_sparse_mqa_union_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    *,
    allow_large_total_kv: bool = False,
) -> bool:
    if (
        not q.is_cuda
        or q.dtype != torch.bfloat16
        or kv.dtype != torch.bfloat16
        or q.ndim != 3
        or kv.ndim != 3
        or kv.shape[1] != 1
        or kv.shape[2] != 2 * _HEAD_DIM
        or q.shape[2] != _HEAD_DIM
    ):
        return False
    num_tokens, h_q, _ = q.shape
    seq_kv = kv.shape[0]
    if num_tokens < 64 or h_q % 8 != 0 or seq_kv <= 0:
        return False
    if not allow_large_total_kv and seq_kv > _UNION_MAX_SEQ_KV:
        return False
    idx_k = indices.shape[-1]
    if idx_k <= 0:
        return False
    return True


def triton_sparse_mqa_union_bf16_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None,
    out: torch.Tensor,
    *,
    group_plan: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]
    | None = None,
) -> torch.Tensor:
    """SM90 grouped-union Sparse-MQA prefill (G=16) over BF16 `[K | V]` workspace."""
    num_tokens, h_q, _ = q.shape
    seq_kv = kv.shape[0]
    idx_2d = indices.squeeze(1) if indices.ndim == 3 else indices
    if idx_2d.stride(-1) != 1:
        idx_2d = idx_2d.contiguous()
    index_topk = idx_2d.shape[1]

    if group_plan is not None:
        g_tok_start, g_tok_cnt, g_kv_start, g_kv_len, max_kv_span = group_plan
        ng = int(g_tok_start.shape[0])
    else:
        ng = (num_tokens + _UNION_GROUP_SIZE - 1) // _UNION_GROUP_SIZE
        max_kv_span = seq_kv
        g_tok_start = (
            torch.arange(ng, dtype=torch.int32, device=q.device) * _UNION_GROUP_SIZE
        )
        g_tok_cnt = (
            (num_tokens - g_tok_start).clamp(max=_UNION_GROUP_SIZE).to(torch.int32)
        )
        g_kv_start = torch.zeros((ng,), dtype=torch.int32, device=q.device)
        g_kv_len = torch.full((ng,), seq_kv, dtype=torch.int32, device=q.device)

    u_stride = min(max_kv_span, _UNION_GROUP_SIZE * index_topk)
    uidx, ubits, ulen = _get_union_scratch(q.device, ng, u_stride)

    has_topk = topk_length is not None
    tl_arg = topk_length.contiguous() if has_topk else ulen
    mod = _jit_sm90_sparse_mqa_union_dedup()
    mod.run_union_bitmap_g16(
        idx_2d,
        tl_arg,
        g_tok_start,
        g_tok_cnt,
        g_kv_start,
        g_kv_len,
        uidx,
        ubits,
        ulen,
        int(max_kv_span),
        has_topk,
    )

    kv_2d = kv.squeeze(1)
    if (
        q.stride(-1) == 1
        and kv_2d.stride(-1) == 1
        and out.stride(-1) == 1
        and (q.stride(0) & 7) == 0
        and (q.stride(1) & 7) == 0
        and (kv_2d.stride(0) & 7) == 0
        and (out.stride(0) & 7) == 0
        and (out.stride(1) & 7) == 0
    ):
        _jit_sm90_sparse_mqa_union_wgmma().run_union_wgmma(
            q,
            kv_2d,
            g_tok_start,
            g_tok_cnt,
            uidx,
            ubits,
            ulen,
            out,
            sm_scale * LOG2E,
        )
        return out
    _sparse_mqa_union_bf16_kernel[(ng, h_q // 8)](
        q,
        kv_2d,
        g_tok_start,
        g_tok_cnt,
        uidx,
        ubits,
        ulen,
        out,
        sm_scale * LOG2E,
        q.stride(0),
        q.stride(1),
        kv_2d.stride(0),
        out.stride(0),
        out.stride(1),
        u_stride,
        H_BLK=8,
        G=_UNION_GROUP_SIZE,
        HEAD_DIM=_HEAD_DIM,
        BLOCK_N=64,
        num_warps=8,
        num_stages=3,
    )
    return out


_UNION_BITPLANE_MOD = None


def _jit_sparse_mqa_union_bitplane():
    global _UNION_BITPLANE_MOD
    if _UNION_BITPLANE_MOD is None:
        from sglang.kernels.jit.utils import load_jit

        mod = load_jit(
            "sparse_mqa_union_bitplane",
            cuda_files=["attention/sparse_mqa_union_bitplane.cuh"],
            cuda_wrappers=[
                (
                    "configure_union_smem",
                    "sglang::sparse_mqa_union_bitplane::configure_all_union_smem",
                ),
                (
                    "build_inv_page",
                    "sglang::sparse_mqa_union_bitplane::run_build_inv_page",
                ),
                (
                    "union_bitplane_k4",
                    "sglang::sparse_mqa_union_bitplane::run_union_bitplane_k4",
                ),
                (
                    "union_bitplane_k4_segmented",
                    "sglang::sparse_mqa_union_bitplane::run_union_bitplane_k4_segmented",
                ),
            ],
        )
        mod.configure_union_smem()
        _UNION_BITPLANE_MOD = mod
    return _UNION_BITPLANE_MOD


_UNION_VERIFY_CUDA_MOD = None
_SM_COUNT_CACHE: dict[int, int] = {}
_CUDA_CAP_SMEM_CACHE: dict[int, tuple[tuple[int, int], int]] = {}
# Dynamic SMEM sizes for UnionVerifySmem<M, P> (H=8 -> ~93 KB, H=16 -> ~111 KB).
_UNION_VERIFY_MIN_SMEM_H8 = 98304
_UNION_VERIFY_MIN_SMEM_H16 = 118784


def _get_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _get_cuda_cap_and_optin_smem(device: torch.device) -> tuple[tuple[int, int], int]:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _CUDA_CAP_SMEM_CACHE.get(idx)
    if cached is None:
        props = torch.cuda.get_device_properties(idx)
        cap = (int(props.major), int(props.minor))
        smem_optin = int(
            getattr(
                props, "shared_memory_per_block_optin", props.shared_memory_per_block
            )
        )
        cached = (cap, smem_optin)
        _CUDA_CAP_SMEM_CACHE[idx] = cached
    return cached


def _jit_sparse_mqa_fp8_union_verify():
    global _UNION_VERIFY_CUDA_MOD
    if _UNION_VERIFY_CUDA_MOD is None:
        from sglang.kernels.jit.utils import load_jit

        mod = load_jit(
            "sparse_mqa_fp8_union_verify",
            cuda_files=["attention/sparse_mqa_fp8_union_verify.cuh"],
            cuda_wrappers=[
                (
                    "run_deq_fp8_test",
                    "sglang::sparse_mqa_fp8_union_verify::run_deq_fp8_test",
                ),
                (
                    "run_union_verify_fwd",
                    "sglang::sparse_mqa_fp8_union_verify::run_union_verify_fwd",
                ),
            ],
        )
        _UNION_VERIFY_CUDA_MOD = mod
    return _UNION_VERIFY_CUDA_MOD


def build_sparse_mqa_inv_page(
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    inv_page: torch.Tensor,
) -> None:
    """Populate `inv_page[phys_page] = logical_page` once per forward step."""
    _jit_sparse_mqa_union_bitplane().build_inv_page(page_table, seq_lens, inv_page)


@triton.jit(do_not_specialize=["sm_scale_log2"])
def _sparse_mqa_fp8_union_verify_split_kernel(
    q_ptr,
    kv_fp8_ptr,
    kv_u8_ptr,
    union_packed_ptr,
    union_count_ptr,
    mid_out_ptr,
    mid_lse_ptr,
    mid_max_ptr,
    h_q,
    stride_q_token,
    stride_q_head,
    stride_kv_token,
    stride_union_b,
    stride_mid_out_token,
    stride_mid_out_head,
    stride_mid_out_split,
    stride_mid_lse_token,
    stride_mid_lse_head,
    stride_mid_lse_split,
    sm_scale_log2,
    KTOK: tl.constexpr,
    NUM_KV_SPLITS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    LOGE2_VAL: tl.constexpr,
) -> None:
    """Cross-arch (SM90/SM100+) BLOCK_M=KTOK*BLOCK_H masked FP8 union verify split."""
    b = tl.program_id(0).to(tl.int64)
    head_group = tl.program_id(1)
    split_id = tl.program_id(2)

    BM: tl.constexpr = KTOK * BLOCK_H
    offs_m = tl.arange(0, BM)
    tok = offs_m // BLOCK_H
    h_local = offs_m % BLOCK_H
    cur_head = head_group * BLOCK_H + h_local
    mask_m = cur_head < h_q
    cur_q = b * KTOK + tok

    offs_g = tl.arange(0, GROUP_SIZE)
    q_base = q_ptr + cur_q[:, None] * stride_q_token + cur_head[:, None] * stride_q_head
    q0 = tl.load(q_base + offs_g[None, :], mask=mask_m[:, None], other=0.0)
    q1 = tl.load(
        q_base + (GROUP_SIZE + offs_g)[None, :], mask=mask_m[:, None], other=0.0
    )

    u_len = tl.load(union_count_ptr + b)
    n_tiles = tl.cdiv(u_len, BLOCK_N)
    t_lo = (n_tiles * split_id) // NUM_KV_SPLITS
    t_hi = (n_tiles * (split_id + 1)) // NUM_KV_SPLITS

    e_max = tl.full([BM], -float("inf"), dtype=tl.float32)
    e_sum = tl.zeros([BM], dtype=tl.float32)
    acc0 = tl.zeros([BM, GROUP_SIZE], dtype=tl.float32)
    acc1 = tl.zeros([BM, GROUP_SIZE], dtype=tl.float32)

    u_base = union_packed_ptr + b * stride_union_b
    for t in range(t_lo, t_hi):
        offs_n = t * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < u_len
        pk = tl.load(u_base + offs_n, mask=mask_n, other=0)
        nib = pk & 0xF
        slot = (pk >> 4).to(tl.int64)
        row_offs = slot * stride_kv_token

        scale_base = kv_u8_ptr + row_offs + 4 * GROUP_SIZE
        sk0 = tl.load(
            scale_base.to(tl.pointer_type(tl.float32)), mask=mask_n, other=0.0
        )
        sk1 = tl.load(
            (scale_base + 4).to(tl.pointer_type(tl.float32)), mask=mask_n, other=0.0
        )
        sv0 = tl.load(
            (scale_base + 8).to(tl.pointer_type(tl.float32)), mask=mask_n, other=0.0
        )
        sv1 = tl.load(
            (scale_base + 12).to(tl.pointer_type(tl.float32)), mask=mask_n, other=0.0
        )

        k0_t = tl.load(
            kv_fp8_ptr + row_offs[:, None] + offs_g[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(q0.dtype)
        k1_t = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (GROUP_SIZE + offs_g)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(q0.dtype)
        qk = (
            tl.dot(q0, tl.trans(k0_t)) * sk0[None, :]
            + tl.dot(q1, tl.trans(k1_t)) * sk1[None, :]
        ) * sm_scale_log2

        sel = (
            mask_m[:, None]
            & mask_n[None, :]
            & (((nib[None, :] >> tok[:, None]) & 1) != 0)
        )
        qk = tl.where(sel, qk, -float("inf"))
        tile_max = tl.max(qk, axis=1)
        n_e_max = tl.maximum(tile_max, e_max)
        safe_max = tl.where(n_e_max == -float("inf"), 0.0, n_e_max)
        re_scale = tl.exp2(e_max - safe_max)
        p = tl.where(sel, tl.exp2(qk - safe_max[:, None]), 0.0)
        e_sum = e_sum * re_scale + tl.sum(p, axis=1)
        e_max = n_e_max

        v0 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (2 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(q0.dtype)
        v1 = tl.load(
            kv_fp8_ptr + row_offs[:, None] + (3 * GROUP_SIZE + offs_g)[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(q0.dtype)
        acc0 = acc0 * re_scale[:, None] + tl.dot((p * sv0[None, :]).to(q0.dtype), v0)
        acc1 = acc1 * re_scale[:, None] + tl.dot((p * sv1[None, :]).to(q0.dtype), v1)

    has_val = e_sum > 0.0
    inv_sum = tl.where(has_val, 1.0 / tl.where(has_val, e_sum, 1.0), 0.0)
    out0 = acc0 * inv_sum[:, None]
    out1 = acc1 * inv_sum[:, None]
    lse = tl.where(
        has_val,
        (e_max + tl.log2(tl.where(has_val, e_sum, 1.0))) * LOGE2_VAL,
        -float("inf"),
    )
    max_out = tl.where(has_val, e_max * LOGE2_VAL, -float("inf"))

    mo_base = (
        mid_out_ptr
        + cur_q[:, None] * stride_mid_out_token
        + cur_head[:, None] * stride_mid_out_head
        + split_id * stride_mid_out_split
    )
    tl.store(mo_base + offs_g[None, :], out0, mask=mask_m[:, None])
    tl.store(mo_base + (GROUP_SIZE + offs_g)[None, :], out1, mask=mask_m[:, None])
    ml_off = (
        cur_q * stride_mid_lse_token
        + cur_head * stride_mid_lse_head
        + split_id * stride_mid_lse_split
    )
    tl.store(mid_lse_ptr + ml_off, lse, mask=mask_m)
    tl.store(mid_max_ptr + ml_off, max_out, mask=mask_m)


def _can_use_cuda_union_verify(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_phys: torch.Tensor,
    inv_page: torch.Tensor,
    page_table: torch.Tensor,
    req_seq_lens: torch.Tensor,
    out: torch.Tensor,
    topk_length: torch.Tensor | None = None,
) -> bool:
    s_q, h_q, d = q.shape
    if not (q.is_cuda and kv.is_cuda and d == _HEAD_DIM and h_q in (8, 16)):
        return False
    cap, optin_smem = _get_cuda_cap_and_optin_smem(q.device)
    min_smem = _UNION_VERIFY_MIN_SMEM_H8 if h_q == 8 else _UNION_VERIFY_MIN_SMEM_H16
    if cap < (8, 9) or optin_smem < min_smem:
        return False
    return (
        q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and q.stride(2) == 1
        and q.stride(1) % 8 == 0
        and q.stride(0) % 8 == 0
        and q.data_ptr() % 16 == 0
        and out.stride(2) == 1
        and out.stride(1) % 4 == 0
        and out.stride(0) % 4 == 0
        and out.data_ptr() % 8 == 0
        and kv.ndim == 3
        and kv.shape[1] == 1
        and kv.shape[2] == FP8_ROW_BYTES
        and kv.dtype == torch.uint8
        and kv.stride(2) == 1
        and kv.data_ptr() % 16 == 0
        and kv.stride(0) % 16 == 0
        and topk_phys.ndim == 2
        and 0 < topk_phys.shape[1] <= 2048
        and topk_phys.dtype == torch.int32
        and topk_phys.stride(1) == 1
        and page_table.ndim == 2
        and page_table.dtype == torch.int32
        and page_table.stride(1) == 1
        and inv_page.ndim == 1
        and inv_page.dtype == torch.int32
        and inv_page.is_contiguous()
        and req_seq_lens.ndim == 1
        and req_seq_lens.dtype == torch.int32
        and req_seq_lens.is_contiguous()
        and req_seq_lens.shape[0] == page_table.shape[0]
        and s_q == page_table.shape[0] * 4
        and (
            topk_length is None
            or (topk_length.ndim == 1 and topk_length.shape[0] == s_q)
        )
    )


def triton_sparse_mqa_fp8_union_verify_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    topk_phys: torch.Tensor,
    inv_page: torch.Tensor,
    page_table: torch.Tensor,
    req_seq_lens: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    *,
    win_max: int = 131072,
    num_splits: int | None = None,
    use_cuda: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """K=4 verify bit-plane union + FP8 Sparse-MQA attention (CUDA fast path for H in {8, 16})."""
    s_q, h_q, d = q.shape
    bs = page_table.shape[0]
    assert d == _HEAD_DIM and s_q == bs * 4
    index_topk = topk_phys.shape[1]
    assert 0 < index_topk <= 2048
    dev = q.device
    if out is None:
        out = torch.empty((s_q, h_q, _HEAD_DIM), dtype=q.dtype, device=dev)
    else:
        assert out.ndim == 3 and out.shape == (s_q, h_q, _HEAD_DIM), (
            f"Expected 3D out {(s_q, h_q, _HEAD_DIM)}, got {tuple(out.shape)}"
        )
        assert out.dtype == q.dtype and out.stride(-1) == 1
    max_logits = torch.empty((s_q, h_q), dtype=torch.float32, device=dev)
    lse = torch.empty((s_q, h_q), dtype=torch.float32, device=dev)
    if bs == 0:
        return out, max_logits, lse

    has_topk_len = topk_length is not None
    if use_cuda and _can_use_cuda_union_verify(
        q, kv, topk_phys, inv_page, page_table, req_seq_lens, out, topk_length
    ):
        sm_count = _get_sm_count(dev)
        if bs <= 16:
            num_segs = 8
        elif bs <= 32:
            num_segs = 4
        elif bs <= 64:
            num_segs = 2
        else:
            num_segs = 1
        seg_win = 32768 if num_segs >= 4 else 65536
        if win_max > 0:
            seg_win = min(
                seg_win,
                max(4096, ((int(win_max) + num_segs - 1) // num_segs + 31) & ~31),
            )

        union_packed = torch.empty(
            (bs, num_segs, 4 * index_topk), dtype=torch.int32, device=dev
        )
        union_count = torch.empty((bs, num_segs), dtype=torch.int32, device=dev)
        tl_arg = (
            topk_length.to(torch.int32).contiguous()
            if has_topk_len
            else union_count.view(-1)
        )
        _jit_sparse_mqa_union_bitplane().union_bitplane_k4_segmented(
            topk_phys,
            tl_arg,
            inv_page,
            page_table,
            req_seq_lens,
            union_packed,
            union_count,
            int(seg_win),
            has_topk_len,
        )

        if num_splits is None or num_splits <= 0:
            max_s = 64 if (bs == 1 and h_q == 8) else 44
            splits = min(max_s, max(1, (2 * sm_count) // bs))
        else:
            splits = max(1, min(64, int(num_splits)))

        m_rows = 4 * h_q
        if splits > 1:
            mid_out = torch.empty(
                (bs, splits, m_rows, _HEAD_DIM), dtype=torch.float32, device=dev
            )
            mid_lse = torch.empty((bs, splits, m_rows), dtype=torch.float32, device=dev)
            mid_max = torch.empty((bs, splits, m_rows), dtype=torch.float32, device=dev)
        else:
            mid_out = torch.empty((1,), dtype=torch.float32, device=dev)
            mid_lse = mid_out
            mid_max = mid_out

        _jit_sparse_mqa_fp8_union_verify().run_union_verify_fwd(
            q,
            kv,
            union_packed,
            union_count,
            mid_out,
            mid_lse,
            mid_max,
            out,
            max_logits,
            lse,
            float(sm_scale) * LOG2E,
            splits,
        )
        return out, max_logits, lse

    union_packed = torch.empty((bs, 4 * index_topk), dtype=torch.int32, device=dev)
    union_count = torch.zeros((bs,), dtype=torch.int32, device=dev)
    tl_arg = topk_length.to(torch.int32) if has_topk_len else union_count
    _jit_sparse_mqa_union_bitplane().union_bitplane_k4(
        topk_phys,
        tl_arg,
        inv_page,
        page_table,
        req_seq_lens,
        union_packed,
        union_count,
        int(win_max),
        has_topk_len,
    )

    block_h = min(16, h_q)
    num_head_groups = triton.cdiv(h_q, block_h)
    if bs <= 2:
        num_splits, block_n, num_warps, num_stages = 16, 64, 8, 2
    elif bs <= 8:
        num_splits, block_n, num_warps, num_stages = 16, 64, 8, 3
    elif bs <= 16:
        num_splits, block_n, num_warps, num_stages = 8, 32, 4, 3
    elif bs <= 32:
        num_splits, block_n, num_warps, num_stages = 8, 32, 4, 2
    else:
        num_splits, block_n, num_warps, num_stages = 4, 32, 4, 2

    mid_out = torch.empty(
        (s_q, h_q, num_splits, _HEAD_DIM), dtype=torch.float32, device=dev
    )
    mid_lse = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=dev)
    mid_max = torch.empty((s_q, h_q, num_splits), dtype=torch.float32, device=dev)

    _sparse_mqa_fp8_union_verify_split_kernel[(bs, num_head_groups, num_splits)](
        q,
        kv.view(torch.float8_e4m3fn),
        kv,
        union_packed,
        union_count,
        mid_out,
        mid_lse,
        mid_max,
        h_q,
        q.stride(0),
        q.stride(1),
        kv.stride(0),
        union_packed.stride(0),
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        float(sm_scale) * LOG2E,
        KTOK=4,
        NUM_KV_SPLITS=num_splits,
        BLOCK_H=block_h,
        BLOCK_N=block_n,
        GROUP_SIZE=_GROUP_SIZE,
        LOGE2_VAL=LOGE2,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    merge_bh = _block_h_for(h_q)
    merge_nhg = triton.cdiv(h_q, merge_bh)
    base_merge_ctas = s_q * merge_nhg
    if base_merge_ctas < 16:
        merge_block_dv = 16
        merge_warps = 2
    elif base_merge_ctas < 32:
        merge_block_dv = 32
        merge_warps = 2
    else:
        merge_block_dv = _MERGE_BLOCK_DV
        merge_warps = 4
    num_dv_tiles = _HEAD_DIM // merge_block_dv
    _sparse_mqa_merge_kernel[(s_q, merge_nhg, num_dv_tiles)](
        mid_out,
        mid_lse,
        mid_max,
        out,
        max_logits,
        lse,
        h_q,
        mid_out.stride(0),
        mid_out.stride(1),
        mid_out.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        mid_lse.stride(2),
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        NUM_KV_SPLITS=num_splits,
        BLOCK_H=merge_bh,
        BLOCK_DV_TILE=merge_block_dv,
        num_warps=merge_warps,
    )
    return out, max_logits, lse
