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
"""SM90 GDP verify tuple-replay fold (zero intermediate SSM writes during verify).

During speculative target verify, writing ``T`` per-draft FP32 ``[H, V, K]``
states to ``intermediate_ssm`` and copying the accepted state back on commit
burns ~11 GB/step at C=64 on Nano (and even more on Flash's 40 GDP layers).

Instead:
1. ``gdp_verify_readonly_triton`` reads the committed FP32 state once, advances
   it in registers across ``T`` draft tokens using the exact FP32 Householder
   recurrence, emits ``out``, stashes the tiny ``(a, b)`` gates alongside the
   already-written ``(k, v)`` conv outputs, and writes **zero** intermediate
   SSM states.
2. ``commit_gdp_replay_fold_all_layers`` replays only the accepted prefix
   ``0..last_correct_step`` in a single all-layer launch directly into the
   persistent ``ssm_states`` slot (and optionally snapshots the interval-crossing
   radix track slot during the same register pass).

Because both kernels execute the exact same FP32 op sequence and K-reduction
order, the committed state matches the verify trajectory bit-for-bit.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

_L2NORM_EPS = 1e-6

# Per-(arch_major, H, V, T) minimum batch size for WY_TC verify dispatch.
# Populated from Lab B H200 (SM90) SIMT vs WY_TC v2 crossover sweeps; shapes not
# listed fall back to `batch * num_heads >= 64`.
_WY_MIN_B: dict[tuple[int, int, int, int], int] = {
    (9, 16, 128, 4): 1,
    (9, 16, 128, 8): 4,
    (9, 16, 128, 16): 1,
    (9, 10, 64, 4): 1,
    (9, 10, 64, 8): 16,
    (9, 10, 64, 16): 16,
}

_DEVICE_MAJOR_CACHE: dict[int, int] = {}


def _get_device_major(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    major = _DEVICE_MAJOR_CACHE.get(idx)
    if major is None:
        major, _ = torch.cuda.get_device_capability(idx)
        _DEVICE_MAJOR_CACHE[idx] = major
    return major


@cache_once
def _jit_sm90_gdp_verify_replay(num_draft_tokens: int, num_householder: int):
    args = make_cpp_args(num_draft_tokens, num_householder)
    return load_jit(
        "sm90_gdp_verify_replay",
        *args,
        cuda_files=["attention/sm90_gdp_verify_replay.cuh"],
        cuda_wrappers=[
            (
                "run_verify",
                f"sglang::sm90_gdp_verify::Sm90GdpVerifyReplay<{args}>::run_verify",
            ),
            (
                "run_verify_wy_tc",
                f"sglang::sm90_gdp_verify::Sm90GdpVerifyReplay<{args}>::run_verify_wy_tc",
            ),
            (
                "run_commit",
                f"sglang::sm90_gdp_verify::Sm90GdpVerifyReplay<{args}>::run_commit",
            ),
        ],
    )


def _use_sm90_gdp_cuda(
    *,
    device: torch.device,
    dtype: torch.dtype,
    ssm_dtype: torch.dtype,
    head_k_dim: int,
    head_v_dim: int,
    max_steps: int,
) -> bool:
    if (
        device.type != "cuda"
        or dtype != torch.bfloat16
        or ssm_dtype != torch.float32
        or head_k_dim != 128
        or head_v_dim % 64 != 0
        or max_steps <= 0
        or max_steps > 16
    ):
        return False
    from sglang.srt.environ import envs
    from sglang.srt.layers.quantization.mxfp8_input import (
        batch_invariant_or_deterministic,
    )

    if not envs.SGLANG_MISTRAL5_OPT_GDP.get() or batch_invariant_or_deterministic():
        return False
    major = _get_device_major(device)
    return major == 9


@triton.jit
def _gdp_verify_readonly_kernel(
    q_ptr,  # [B, T, H, K]
    replay_k_ptr,  # [R, T, N_HH, H, K]
    replay_v_ptr,  # [R, T, N_HH, H, V]
    a_ptr,  # [B, T, H]
    b_ptr,  # [B, T, N_HH, H]
    replay_a_ptr,  # [R, T, H]
    replay_b_ptr,  # [R, T, N_HH, H]
    a_log_ptr,  # [H]
    dt_bias_ptr,  # [H]
    ssm_ptr,  # [num_slots, H, V, K]
    init_idx_ptr,  # [B] int
    inter_idx_ptr,  # [B] int (scratch row index into replay_*)
    out_ptr,  # [B, T, H, V]
    stride_q_b: tl.int64,
    stride_q_t: tl.int64,
    stride_q_h: tl.int64,
    stride_rk_r: tl.int64,
    stride_rk_t: tl.int64,
    stride_rk_n: tl.int64,
    stride_rk_h: tl.int64,
    stride_rv_r: tl.int64,
    stride_rv_t: tl.int64,
    stride_rv_n: tl.int64,
    stride_rv_h: tl.int64,
    stride_a_b: tl.int64,
    stride_a_t: tl.int64,
    stride_b_b: tl.int64,
    stride_b_t: tl.int64,
    stride_b_n: tl.int64,
    stride_ra_r: tl.int64,
    stride_ra_t: tl.int64,
    stride_rb_r: tl.int64,
    stride_rb_t: tl.int64,
    stride_rb_n: tl.int64,
    stride_s_slot: tl.int64,
    stride_s_h: tl.int64,
    stride_s_v: tl.int64,
    stride_o_b: tl.int64,
    stride_o_t: tl.int64,
    stride_o_h: tl.int64,
    scale,
    g_clamp_value,
    T_STEPS: tl.constexpr,
    N_HH: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    EPS: tl.constexpr,
    HAS_CLAMP: tl.constexpr,
    FP32_TINY: tl.constexpr,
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

    inter_row = tl.load(inter_idx_ptr + bid).to(tl.int64)

    s_ptrs = (
        ssm_ptr
        + init_slot * stride_s_slot
        + hid * stride_s_h
        + offs_v[:, None] * stride_s_v
        + offs_k[None, :]
    )
    state = tl.load(s_ptrs).to(tl.float32)

    a_log_val = tl.load(a_log_ptr + hid).to(tl.float32)
    neg_exp_a = -libdevice.exp(a_log_val)
    dt_b = tl.load(dt_bias_ptr + hid).to(tl.float32)
    if HAS_CLAMP:
        bound = libdevice.expm1(g_clamp_value * libdevice.exp(-a_log_val))
        a_upper = libdevice.log(tl.maximum(bound, FP32_TINY)) - dt_b

    for t in tl.static_range(T_STEPS):
        a_raw = tl.load(a_ptr + bid * stride_a_b + t * stride_a_t + hid)
        if HAS_CLAMP:
            a_f32 = a_raw.to(tl.float32)
            a_clamped = tl.where(a_f32 == a_f32, tl.minimum(a_f32, a_upper), a_f32)
            a_raw = a_clamped.to(a_raw.dtype)
        if vid == 0:
            tl.store(
                replay_a_ptr + inter_row * stride_ra_r + t * stride_ra_t + hid,
                a_raw,
            )
        x = a_raw.to(tl.float32) + dt_b
        sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        alpha = libdevice.exp(neg_exp_a * sp)
        state = state * alpha

        for s in tl.static_range(N_HH):
            k_raw = tl.load(
                replay_k_ptr
                + inter_row * stride_rk_r
                + t * stride_rk_t
                + s * stride_rk_n
                + hid * stride_rk_h
                + offs_k
            ).to(tl.float32)
            k_vec = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + EPS)
            v_vec = tl.load(
                replay_v_ptr
                + inter_row * stride_rv_r
                + t * stride_rv_t
                + s * stride_rv_n
                + hid * stride_rv_h
                + offs_v
            ).to(tl.float32)
            b_raw = tl.load(
                b_ptr + bid * stride_b_b + t * stride_b_t + s * stride_b_n + hid
            )
            if vid == 0:
                tl.store(
                    replay_b_ptr
                    + inter_row * stride_rb_r
                    + t * stride_rb_t
                    + s * stride_rb_n
                    + hid,
                    b_raw,
                )
            beta = tl.sigmoid(b_raw.to(tl.float32))
            kv_mem = tl.sum(state * k_vec[None, :], axis=1)
            delta = (v_vec - kv_mem) * beta
            state = state + delta[:, None] * k_vec[None, :]

        q_raw = tl.load(
            q_ptr + bid * stride_q_b + t * stride_q_t + hid * stride_q_h + offs_k
        ).to(tl.float32)
        q_vec = q_raw * tl.rsqrt(tl.sum(q_raw * q_raw, axis=0) + EPS) * scale
        o_vec = tl.sum(state * q_vec[None, :], axis=1)
        tl.store(
            out_ptr + bid * stride_o_b + t * stride_o_t + hid * stride_o_h + offs_v,
            o_vec.to(out_ptr.dtype.element_ty),
        )


@triton.jit
def _gdp_commit_replay_fold_kernel(
    ssm_ptr,  # [L, num_slots, H, V, K]
    replay_k_ptr,  # [L, R, T, N_HH, H, K]
    replay_v_ptr,  # [L, R, T, N_HH, H, V]
    replay_a_ptr,  # [L, R, T, H]
    replay_b_ptr,  # [L, R, T, N_HH, H]
    a_log_ptr,  # [L, H] fp32
    dt_bias_ptr,  # [L, H] fp32
    state_idx_ptr,  # [B] int
    src_idx_ptr,  # [B] int
    last_step_ptr,  # [B] int
    track_idx_ptr,  # [B] int
    track_step_ptr,  # [B] int
    stride_s_l: tl.int64,
    stride_s_slot: tl.int64,
    stride_s_h: tl.int64,
    stride_s_v: tl.int64,
    stride_rk_l: tl.int64,
    stride_rk_r: tl.int64,
    stride_rk_t: tl.int64,
    stride_rk_n: tl.int64,
    stride_rk_h: tl.int64,
    stride_rv_l: tl.int64,
    stride_rv_r: tl.int64,
    stride_rv_t: tl.int64,
    stride_rv_n: tl.int64,
    stride_rv_h: tl.int64,
    stride_ra_l: tl.int64,
    stride_ra_r: tl.int64,
    stride_ra_t: tl.int64,
    stride_rb_l: tl.int64,
    stride_rb_r: tl.int64,
    stride_rb_t: tl.int64,
    stride_rb_n: tl.int64,
    stride_al_l: tl.int64,
    stride_db_l: tl.int64,
    stride_state_b: tl.int64,
    stride_src_b: tl.int64,
    stride_last_b: tl.int64,
    stride_track_b: tl.int64,
    stride_tstep_b: tl.int64,
    H: tl.constexpr,
    N_HH: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    EPS: tl.constexpr,
    HAS_TRACK: tl.constexpr,
    MAX_STEPS: tl.constexpr,
):
    vid = tl.program_id(0).to(tl.int64)
    bid = tl.program_id(1).to(tl.int64)
    i_hl = tl.program_id(2).to(tl.int64)

    i_layer = i_hl // H
    hid = i_hl % H

    state_slot = tl.load(state_idx_ptr + bid * stride_state_b).to(tl.int64)
    if state_slot < 0:
        return
    inter_row = tl.load(src_idx_ptr + bid * stride_src_b).to(tl.int64)
    if inter_row < 0:
        return
    last_step = tl.load(last_step_ptr + bid * stride_last_b).to(tl.int32)
    n_commit = last_step + 1
    if n_commit <= 0:
        return
    n_commit = tl.minimum(n_commit, MAX_STEPS)

    if HAS_TRACK:
        track_slot = tl.load(track_idx_ptr + bid * stride_track_b).to(tl.int64)
        track_step = tl.load(track_step_ptr + bid * stride_tstep_b).to(tl.int32)
    else:
        track_slot = -1
        track_step = -1

    offs_v = vid * BV + tl.arange(0, BV)
    offs_k = tl.arange(0, K)

    ssm_layer = ssm_ptr + i_layer * stride_s_l
    s_ptrs = (
        ssm_layer
        + state_slot * stride_s_slot
        + hid * stride_s_h
        + offs_v[:, None] * stride_s_v
        + offs_k[None, :]
    )
    state = tl.load(s_ptrs).to(tl.float32)

    neg_exp_a = -libdevice.exp(
        tl.load(a_log_ptr + i_layer * stride_al_l + hid).to(tl.float32)
    )
    dt_b = tl.load(dt_bias_ptr + i_layer * stride_db_l + hid).to(tl.float32)

    rk_base = (
        replay_k_ptr
        + i_layer * stride_rk_l
        + inter_row * stride_rk_r
        + hid * stride_rk_h
    )
    rv_base = (
        replay_v_ptr
        + i_layer * stride_rv_l
        + inter_row * stride_rv_r
        + hid * stride_rv_h
    )
    ra_base = replay_a_ptr + i_layer * stride_ra_l + inter_row * stride_ra_r + hid
    rb_base = replay_b_ptr + i_layer * stride_rb_l + inter_row * stride_rb_r + hid

    for t in range(n_commit):
        a_val = tl.load(ra_base + t * stride_ra_t).to(tl.float32)
        x = a_val + dt_b
        sp = tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))
        alpha = libdevice.exp(neg_exp_a * sp)
        state = state * alpha

        for s in tl.static_range(N_HH):
            k_raw = tl.load(rk_base + t * stride_rk_t + s * stride_rk_n + offs_k).to(
                tl.float32
            )
            k_vec = k_raw * tl.rsqrt(tl.sum(k_raw * k_raw, axis=0) + EPS)
            v_vec = tl.load(rv_base + t * stride_rv_t + s * stride_rv_n + offs_v).to(
                tl.float32
            )
            b_val = tl.load(rb_base + t * stride_rb_t + s * stride_rb_n).to(tl.float32)
            beta = tl.sigmoid(b_val)
            kv_mem = tl.sum(state * k_vec[None, :], axis=1)
            delta = (v_vec - kv_mem) * beta
            state = state + delta[:, None] * k_vec[None, :]

        if HAS_TRACK:
            if (t == track_step) and (track_slot >= 0):
                t_ptrs = (
                    ssm_layer
                    + track_slot * stride_s_slot
                    + hid * stride_s_h
                    + offs_v[:, None] * stride_s_v
                    + offs_k[None, :]
                )
                tl.store(t_ptrs, state.to(ssm_ptr.dtype.element_ty))

    tl.store(s_ptrs, state.to(ssm_ptr.dtype.element_ty))


def gdp_verify_readonly_triton(
    *,
    q: torch.Tensor,
    replay_k_layer: torch.Tensor,
    replay_v_layer: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    replay_a_layer: torch.Tensor,
    replay_b_layer: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_states: torch.Tensor,
    initial_state_indices: torch.Tensor,
    inter_state_indices: torch.Tensor,
    g_clamp_value: float | None = None,
    pdl_trigger: bool | None = None,
    impl: str | None = None,
) -> torch.Tensor:
    """Read-only GDP verify: reads committed state once, stashes (a, b), writes zero SSM scratch."""
    batch, num_draft_tokens, num_heads, head_k_dim = q.shape
    num_householder = replay_k_layer.shape[2]
    head_v_dim = replay_v_layer.shape[-1]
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
    if initial_state_indices.stride(0) != 1:
        initial_state_indices = initial_state_indices.contiguous()
    if inter_state_indices.stride(0) != 1:
        inter_state_indices = inter_state_indices.contiguous()

    if _use_sm90_gdp_cuda(
        device=q.device,
        dtype=q.dtype,
        ssm_dtype=ssm_states.dtype,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        max_steps=num_draft_tokens,
    ) and (
        q.stride(-1) == 1
        and replay_k_layer.stride(-1) == 1
        and replay_v_layer.stride(-1) == 1
        and ssm_states.stride(-1) == 1
        and a_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
        and initial_state_indices.dtype == torch.int32
        and inter_state_indices.dtype == torch.int32
    ):
        mod = _jit_sm90_gdp_verify_replay(num_draft_tokens, num_householder)

        g_clamp_f = float(g_clamp_value) if g_clamp_value is not None else 0.0
        pdl_mode = -1 if pdl_trigger is None else (1 if pdl_trigger else 0)
        use_wy = False
        if num_draft_tokens in (4, 8, 16) and num_householder == 3:
            mode = "auto" if impl is None else impl.strip().lower()
            if mode == "wy_tc":
                use_wy = True
            elif mode == "simt":
                use_wy = False
            elif mode == "auto":
                arch = _get_device_major(q.device)
                thr = _WY_MIN_B.get((arch, num_heads, head_v_dim, num_draft_tokens))
                use_wy = (
                    (batch >= thr) if thr is not None else (batch * num_heads >= 64)
                )
            else:
                raise ValueError(
                    f"Invalid GDP verify impl={impl!r}; expected one of 'auto', 'wy_tc', 'simt'"
                )
        if use_wy:
            mod.run_verify_wy_tc(
                q,
                replay_k_layer,
                replay_v_layer,
                a,
                b,
                replay_a_layer,
                replay_b_layer,
                a_log,
                dt_bias,
                ssm_states,
                initial_state_indices,
                inter_state_indices,
                out,
                g_clamp_f,
                pdl_mode,
            )
        else:
            mod.run_verify(
                q,
                replay_k_layer,
                replay_v_layer,
                a,
                b,
                replay_a_layer,
                replay_b_layer,
                a_log,
                dt_bias,
                ssm_states,
                initial_state_indices,
                inter_state_indices,
                out,
                g_clamp_f,
                pdl_mode,
            )
        return out

    # BV=8, num_warps=1 eliminates cross-warp smem reductions across K=128 and
    # won every Nano (C=1..64) and Flash (C=1..32) shape on H200.
    bv = 8
    grid = (batch, num_heads, head_v_dim // bv)
    _gdp_verify_readonly_kernel[grid](
        q,
        replay_k_layer,
        replay_v_layer,
        a,
        b,
        replay_a_layer,
        replay_b_layer,
        a_log,
        dt_bias,
        ssm_states,
        initial_state_indices,
        inter_state_indices,
        out,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        replay_k_layer.stride(0),
        replay_k_layer.stride(1),
        replay_k_layer.stride(2),
        replay_k_layer.stride(3),
        replay_v_layer.stride(0),
        replay_v_layer.stride(1),
        replay_v_layer.stride(2),
        replay_v_layer.stride(3),
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        replay_a_layer.stride(0),
        replay_a_layer.stride(1),
        replay_b_layer.stride(0),
        replay_b_layer.stride(1),
        replay_b_layer.stride(2),
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_states.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        head_k_dim**-0.5,
        float(g_clamp_value) if g_clamp_value is not None else 0.0,
        T_STEPS=num_draft_tokens,
        N_HH=num_householder,
        K=head_k_dim,
        BV=bv,
        EPS=_L2NORM_EPS,
        HAS_CLAMP=g_clamp_value is not None,
        FP32_TINY=float(torch.finfo(torch.float32).tiny),
        num_warps=1,
    )
    return out


def commit_gdp_replay_fold_all_layers(
    *,
    ssm_states: torch.Tensor,  # [L, num_slots, H, V, K]
    replay_k: torch.Tensor,  # [L, R, T, N_HH, H, K]
    replay_v: torch.Tensor,  # [L, R, T, N_HH, H, V]
    replay_a: torch.Tensor,  # [L, R, T, H]
    replay_b: torch.Tensor,  # [L, R, T, N_HH, H]
    a_log: torch.Tensor,  # [L, H] fp32
    dt_bias: torch.Tensor,  # [L, H] fp32
    state_indices: torch.Tensor,  # [B] int
    src_indices: torch.Tensor,  # [B] int
    last_correct_step_indices: torch.Tensor,  # [B] int
    mamba_track_indices: torch.Tensor | None = None,
    mamba_steps_to_track: torch.Tensor | None = None,
) -> None:
    """Fold accepted GDP draft prefixes into persistent ``ssm_states`` in one launch."""
    num_layers, _, num_heads, head_v_dim, head_k_dim = ssm_states.shape
    max_steps = replay_k.shape[2]
    num_householder = replay_k.shape[3]
    batch = state_indices.shape[0]
    if batch == 0 or num_layers == 0:
        return
    has_track = mamba_track_indices is not None and mamba_steps_to_track is not None
    track_idx_t = mamba_track_indices if has_track else state_indices
    track_step_t = mamba_steps_to_track if has_track else last_correct_step_indices

    if _use_sm90_gdp_cuda(
        device=ssm_states.device,
        dtype=replay_k.dtype,
        ssm_dtype=ssm_states.dtype,
        head_k_dim=head_k_dim,
        head_v_dim=head_v_dim,
        max_steps=max_steps,
    ) and (
        replay_k.stride(-1) == 1
        and replay_v.stride(-1) == 1
        and ssm_states.stride(-1) == 1
        and a_log.dtype == torch.float32
        and dt_bias.dtype == torch.float32
    ):
        state_idx_i32 = (
            state_indices
            if state_indices.dtype == torch.int32
            else state_indices.to(torch.int32)
        )
        src_idx_i32 = (
            src_indices
            if src_indices.dtype == torch.int32
            else src_indices.to(torch.int32)
        )
        last_ok_i32 = (
            last_correct_step_indices
            if last_correct_step_indices.dtype == torch.int32
            else last_correct_step_indices.to(torch.int32)
        )
        track_idx_i32 = (
            track_idx_t
            if track_idx_t.dtype == torch.int32
            else track_idx_t.to(torch.int32)
        )
        track_step_i32 = (
            track_step_t
            if track_step_t.dtype == torch.int32
            else track_step_t.to(torch.int32)
        )
        mod = _jit_sm90_gdp_verify_replay(max_steps, num_householder)
        mod.run_commit(
            ssm_states,
            replay_k,
            replay_v,
            replay_a,
            replay_b,
            a_log,
            dt_bias,
            state_idx_i32,
            src_idx_i32,
            last_ok_i32,
            track_idx_i32,
            track_step_i32,
            has_track,
        )
        return

    stride_track_b = track_idx_t.stride(0) if has_track else 0
    stride_tstep_b = track_step_t.stride(0) if has_track else 0

    bv = 8
    grid = (head_v_dim // bv, batch, num_heads * num_layers)
    _gdp_commit_replay_fold_kernel[grid](
        ssm_states,
        replay_k,
        replay_v,
        replay_a,
        replay_b,
        a_log,
        dt_bias,
        state_indices,
        src_indices,
        last_correct_step_indices,
        track_idx_t,
        track_step_t,
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_states.stride(2),
        ssm_states.stride(3),
        replay_k.stride(0),
        replay_k.stride(1),
        replay_k.stride(2),
        replay_k.stride(3),
        replay_k.stride(4),
        replay_v.stride(0),
        replay_v.stride(1),
        replay_v.stride(2),
        replay_v.stride(3),
        replay_v.stride(4),
        replay_a.stride(0),
        replay_a.stride(1),
        replay_a.stride(2),
        replay_b.stride(0),
        replay_b.stride(1),
        replay_b.stride(2),
        replay_b.stride(3),
        a_log.stride(0),
        dt_bias.stride(0),
        state_indices.stride(0),
        src_indices.stride(0),
        last_correct_step_indices.stride(0),
        stride_track_b,
        stride_tstep_b,
        H=num_heads,
        N_HH=num_householder,
        K=head_k_dim,
        BV=bv,
        EPS=_L2NORM_EPS,
        HAS_TRACK=has_track,
        MAX_STEPS=max_steps,
        num_warps=1,
    )
