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
"""Unit tests for v2 GDP WY_TC verify and 2-row interleaved commit replay kernels."""

from __future__ import annotations

import math
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.gdp_verify_replay import (
    _use_sm90_gdp_cuda,
    commit_gdp_replay_fold_all_layers,
    gdp_verify_readonly_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="stage-b", runner_config="1-gpu-large")


def _fp64_verify_ref(
    q: torch.Tensor,
    rk: torch.Tensor,
    rv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm: torch.Tensor,
    init_idx: torch.Tensor,
    inter_idx: torch.Tensor,
    g_clamp_value: float | None = None,
) -> torch.Tensor:
    batch, t_steps, num_heads, head_k = q.shape
    num_hh = rk.shape[2]
    head_v = rv.shape[4]
    out = torch.zeros(
        (batch, t_steps, num_heads, head_v), dtype=torch.float64, device=q.device
    )
    scale = 1.0 / math.sqrt(head_k)
    eps = 1e-6
    fp32_tiny = float(torch.finfo(torch.float32).tiny)
    a_log_f64 = a_log.to(torch.float64)
    dt_b_f64 = dt_bias.to(torch.float64)
    neg_exp_a = -torch.exp(a_log_f64)

    for bi in range(batch):
        init_slot = int(init_idx[bi].item())
        r_slot = int(inter_idx[bi].item())
        if init_slot < 0 or r_slot < 0:
            continue
        state = ssm[init_slot].to(torch.float64).clone()
        for t in range(t_steps):
            a_raw = a[bi, t].to(torch.float32)
            if g_clamp_value is not None and g_clamp_value > 0.0:
                bound = torch.expm1(g_clamp_value * torch.exp(-a_log))
                upper = torch.log(torch.clamp(bound, min=fp32_tiny)) - dt_bias
                a_raw = (
                    torch.where(~torch.isnan(a_raw), torch.minimum(a_raw, upper), a_raw)
                    .to(torch.bfloat16)
                    .to(torch.float32)
                )
            x = a_raw.to(torch.float64) + dt_b_f64
            sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
            alpha = torch.exp(neg_exp_a * sp)
            state = state * alpha[:, None, None]
            for hh in range(num_hh):
                k = rk[r_slot, t, hh].to(torch.float64)
                k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)
                v = rv[r_slot, t, hh].to(torch.float64)
                beta = torch.sigmoid(b[bi, t, hh].to(torch.float64))
                kv_mem = torch.einsum("hvk,hk->hv", state, k)
                delta = (v - kv_mem) * beta[:, None]
                state = state + delta[:, :, None] * k[:, None, :]
            qt = q[bi, t].to(torch.float64)
            qt = qt * torch.rsqrt((qt * qt).sum(dim=-1, keepdim=True) + eps) * scale
            out[bi, t] = torch.einsum("hvk,hk->hv", state, qt)
    return out


def _fp64_commit_step(
    ssm: torch.Tensor,
    rk: torch.Tensor,
    rv: torch.Tensor,
    ra: torch.Tensor,
    rb: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_idx: torch.Tensor,
    src_idx: torch.Tensor,
    last_step: torch.Tensor,
    track_idx: torch.Tensor | None = None,
    track_step: torch.Tensor | None = None,
) -> None:
    num_layers = ssm.shape[0]
    max_steps = rk.shape[2]
    num_hh = rk.shape[3]
    eps = 1e-6
    for bi in range(state_idx.shape[0]):
        s_slot = int(state_idx[bi].item())
        r_slot = int(src_idx[bi].item())
        nc = min(int(last_step[bi].item()) + 1, max_steps)
        if s_slot < 0 or r_slot < 0 or nc <= 0:
            continue
        t_slot = int(track_idx[bi].item()) if track_idx is not None else -1
        t_step = int(track_step[bi].item()) if track_step is not None else -1
        for li in range(num_layers):
            state = ssm[li, s_slot].clone()
            neg_exp_a = -torch.exp(a_log[li].to(torch.float64))
            dt_b = dt_bias[li].to(torch.float64)
            for t in range(nc):
                x = ra[li, r_slot, t].to(torch.float64) + dt_b
                sp = torch.where(x > 20.0, x, torch.log1p(torch.exp(x)))
                alpha = torch.exp(neg_exp_a * sp)
                state = state * alpha[:, None, None]
                for hh in range(num_hh):
                    k = rk[li, r_slot, t, hh].to(torch.float64)
                    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + eps)
                    v = rv[li, r_slot, t, hh].to(torch.float64)
                    beta = torch.sigmoid(rb[li, r_slot, t, hh].to(torch.float64))
                    kv_mem = torch.einsum("hvk,hk->hv", state, k)
                    delta = (v - kv_mem) * beta[:, None]
                    state = state + delta[:, :, None] * k[:, None, :]
                if t_slot >= 0 and t == t_step:
                    ssm[li, t_slot].copy_(state)
            ssm[li, s_slot].copy_(state)


class TestGdpVerifyReplayV2(CustomTestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            self.skipTest(f"SM90 required, got SM{major}x")

    def test_verify_wy_tc_v2_fp64_parity_and_edge_cases(self) -> None:
        device = torch.device("cuda")
        cases = [
            (8, 4, 16, 128, None, 101),
            (8, 4, 10, 64, None, 102),
            (8, 4, 16, 128, 16.0, 103),
            (8, 4, 10, 64, 16.0, 104),
            (4, 8, 16, 128, None, 105),
            (4, 8, 10, 64, None, 106),
            (4, 16, 16, 128, None, 107),
            (4, 16, 10, 64, None, 108),
        ]
        for batch, t_steps, heads, v_dim, g_clamp, seed in cases:
            torch.manual_seed(seed)
            k_dim, n_hh = 128, 3
            r_cap, num_slots = batch + 4, batch + 8
            q = torch.randn(
                batch, t_steps, heads, k_dim, dtype=torch.bfloat16, device=device
            )
            rk = torch.randn(
                r_cap, t_steps, n_hh, heads, k_dim, dtype=torch.bfloat16, device=device
            )
            rv = torch.randn(
                r_cap, t_steps, n_hh, heads, v_dim, dtype=torch.bfloat16, device=device
            )
            a = (
                torch.randn(batch, t_steps, heads, dtype=torch.bfloat16, device=device)
                * 2.0
                + 0.5
            )
            b = torch.randn(
                batch, t_steps, n_hh, heads, dtype=torch.bfloat16, device=device
            )
            a_log = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
            dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.5
            ssm = (
                torch.randn(
                    num_slots, heads, v_dim, k_dim, dtype=torch.float32, device=device
                )
                * 0.2
            )
            init_idx = torch.arange(batch, dtype=torch.int32, device=device)
            inter_idx = torch.arange(batch, dtype=torch.int32, device=device)
            init_idx[batch - 1] = -1

            ra_wy = torch.zeros(
                r_cap, t_steps, heads, dtype=torch.bfloat16, device=device
            )
            rb_wy = torch.zeros(
                r_cap, t_steps, n_hh, heads, dtype=torch.bfloat16, device=device
            )
            ra_simt = torch.zeros_like(ra_wy)
            rb_simt = torch.zeros_like(rb_wy)

            out_wy = gdp_verify_readonly_triton(
                q=q,
                replay_k_layer=rk,
                replay_v_layer=rv,
                a=a,
                b=b,
                replay_a_layer=ra_wy,
                replay_b_layer=rb_wy,
                a_log=a_log,
                dt_bias=dt_bias,
                ssm_states=ssm,
                initial_state_indices=init_idx,
                inter_state_indices=inter_idx,
                g_clamp_value=g_clamp,
                impl="wy_tc",
            )
            out_simt = gdp_verify_readonly_triton(
                q=q,
                replay_k_layer=rk,
                replay_v_layer=rv,
                a=a,
                b=b,
                replay_a_layer=ra_simt,
                replay_b_layer=rb_simt,
                a_log=a_log,
                dt_bias=dt_bias,
                ssm_states=ssm,
                initial_state_indices=init_idx,
                inter_state_indices=inter_idx,
                g_clamp_value=g_clamp,
                impl="simt",
            )

            ref = _fp64_verify_ref(
                q, rk, rv, a, b, a_log, dt_bias, ssm, init_idx, inter_idx, g_clamp
            )
            self.assertTrue((out_wy[batch - 1] == 0).all().item())
            self.assertTrue(torch.equal(ra_wy, ra_simt))
            self.assertTrue(torch.equal(rb_wy, rb_simt))

            err = (
                (out_wy[: batch - 1].to(torch.float64) - ref[: batch - 1])
                .abs()
                .flatten()
            )
            p999 = torch.quantile(err, 0.999).item()
            max_err = err.max().item()
            self.assertLess(
                p999,
                5e-4,
                f"case {(batch, t_steps, heads, v_dim, g_clamp)} p99.9={p999}",
            )
            self.assertLess(
                max_err,
                2e-3,
                f"case {(batch, t_steps, heads, v_dim, g_clamp)} max={max_err}",
            )
            torch.testing.assert_close(out_wy, out_simt, atol=2e-3, rtol=2e-2)

    def test_commit_v2_220_step_determinism_fp64_and_vsplit_bit_exactness(self) -> None:
        device = torch.device("cuda")
        for v_dim in (64, 128):
            for has_track in (False, True):
                torch.manual_seed(300 + v_dim + int(has_track))
                num_layers, batch, t_steps, heads, k_dim, n_hh = 2, 6, 4, 4, 128, 3
                r_cap, num_slots = batch + 2, batch * 2 + 4
                ssm_init = (
                    torch.randn(
                        num_layers,
                        num_slots,
                        heads,
                        v_dim,
                        k_dim,
                        dtype=torch.float32,
                        device=device,
                    )
                    * 0.1
                )
                ssm_v2 = ssm_init.clone()
                ssm_v2_repeat = ssm_init.clone()
                ssm_f64 = ssm_init.to(torch.float64).clone()

                a_log = (
                    torch.randn(num_layers, heads, dtype=torch.float32, device=device)
                    * 0.3
                )
                dt_bias = (
                    torch.randn(num_layers, heads, dtype=torch.float32, device=device)
                    * 0.2
                )
                state_idx = torch.arange(batch, dtype=torch.int32, device=device)
                src_idx = torch.arange(batch, dtype=torch.int32, device=device)
                track_idx = torch.arange(
                    batch, 2 * batch, dtype=torch.int32, device=device
                )
                # Edge case: invalid slot at last batch row must remain untouched
                state_idx[batch - 1] = -1

                for step in range(220):
                    rk = torch.randn(
                        num_layers,
                        r_cap,
                        t_steps,
                        n_hh,
                        heads,
                        k_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    rv = torch.randn(
                        num_layers,
                        r_cap,
                        t_steps,
                        n_hh,
                        heads,
                        v_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    ra = (
                        torch.randn(
                            num_layers,
                            r_cap,
                            t_steps,
                            heads,
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                        - 1.0
                    )
                    rb = (
                        torch.randn(
                            num_layers,
                            r_cap,
                            t_steps,
                            n_hh,
                            heads,
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                    )
                    last_step = torch.randint(
                        -1, t_steps, (batch,), dtype=torch.int32, device=device
                    )
                    track_step = torch.randint(
                        0, t_steps, (batch,), dtype=torch.int32, device=device
                    )

                    commit_gdp_replay_fold_all_layers(
                        ssm_states=ssm_v2,
                        replay_k=rk,
                        replay_v=rv,
                        replay_a=ra,
                        replay_b=rb,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        state_indices=state_idx,
                        src_indices=src_idx,
                        last_correct_step_indices=last_step,
                        mamba_track_indices=track_idx if has_track else None,
                        mamba_steps_to_track=track_step if has_track else None,
                    )
                    commit_gdp_replay_fold_all_layers(
                        ssm_states=ssm_v2_repeat,
                        replay_k=rk,
                        replay_v=rv,
                        replay_a=ra,
                        replay_b=rb,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        state_indices=state_idx,
                        src_indices=src_idx,
                        last_correct_step_indices=last_step,
                        mamba_track_indices=track_idx if has_track else None,
                        mamba_steps_to_track=track_step if has_track else None,
                    )
                    self.assertTrue(torch.equal(ssm_v2, ssm_v2_repeat))

                    _fp64_commit_step(
                        ssm_f64,
                        rk,
                        rv,
                        ra,
                        rb,
                        a_log,
                        dt_bias,
                        state_idx,
                        src_idx,
                        last_step,
                        track_idx if has_track else None,
                        track_step if has_track else None,
                    )
                    if step in (19, 219):
                        torch.testing.assert_close(
                            ssm_v2.to(torch.float64), ssm_f64, atol=2e-4, rtol=2e-4
                        )

                # Untouched slot stays bit-identical across all 220 steps
                self.assertTrue(
                    torch.equal(ssm_v2[:, batch - 1], ssm_init[:, batch - 1])
                )

                # V=128 kernel must be bit-identical to two V=64 halves
                if v_dim == 128:
                    ssm_128 = ssm_init.clone()
                    ssm_lo = ssm_init[:, :, :, :64, :].contiguous()
                    ssm_hi = ssm_init[:, :, :, 64:, :].contiguous()
                    rk = torch.randn(
                        num_layers,
                        r_cap,
                        t_steps,
                        n_hh,
                        heads,
                        k_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    rv = torch.randn(
                        num_layers,
                        r_cap,
                        t_steps,
                        n_hh,
                        heads,
                        v_dim,
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    ra = (
                        torch.randn(
                            num_layers,
                            r_cap,
                            t_steps,
                            heads,
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                        - 1.0
                    )
                    rb = (
                        torch.randn(
                            num_layers,
                            r_cap,
                            t_steps,
                            n_hh,
                            heads,
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        * 0.5
                    )
                    last_step = torch.full(
                        (batch,), t_steps - 1, dtype=torch.int32, device=device
                    )
                    track_step = torch.full(
                        (batch,), 1, dtype=torch.int32, device=device
                    )

                    commit_gdp_replay_fold_all_layers(
                        ssm_states=ssm_128,
                        replay_k=rk,
                        replay_v=rv,
                        replay_a=ra,
                        replay_b=rb,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        state_indices=state_idx,
                        src_indices=src_idx,
                        last_correct_step_indices=last_step,
                        mamba_track_indices=track_idx if has_track else None,
                        mamba_steps_to_track=track_step if has_track else None,
                    )
                    commit_gdp_replay_fold_all_layers(
                        ssm_states=ssm_lo,
                        replay_k=rk,
                        replay_v=rv[:, :, :, :, :, :64].contiguous(),
                        replay_a=ra,
                        replay_b=rb,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        state_indices=state_idx,
                        src_indices=src_idx,
                        last_correct_step_indices=last_step,
                        mamba_track_indices=track_idx if has_track else None,
                        mamba_steps_to_track=track_step if has_track else None,
                    )
                    commit_gdp_replay_fold_all_layers(
                        ssm_states=ssm_hi,
                        replay_k=rk,
                        replay_v=rv[:, :, :, :, :, 64:].contiguous(),
                        replay_a=ra,
                        replay_b=rb,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        state_indices=state_idx,
                        src_indices=src_idx,
                        last_correct_step_indices=last_step,
                        mamba_track_indices=track_idx if has_track else None,
                        mamba_steps_to_track=track_step if has_track else None,
                    )
                    self.assertTrue(torch.equal(ssm_128[:, :, :, :64, :], ssm_lo))
                    self.assertTrue(torch.equal(ssm_128[:, :, :, 64:, :], ssm_hi))

    def test_dispatch_and_cudagraph_capture(self) -> None:
        device = torch.device("cuda")
        self.assertTrue(
            _use_sm90_gdp_cuda(
                device=device,
                dtype=torch.bfloat16,
                ssm_dtype=torch.float32,
                head_k_dim=128,
                head_v_dim=128,
                max_steps=4,
            )
        )

        batch, t_steps, heads, v_dim, k_dim, n_hh = 4, 4, 10, 64, 128, 3
        r_cap, num_slots = batch + 2, batch + 4
        q = torch.randn(
            batch, t_steps, heads, k_dim, dtype=torch.bfloat16, device=device
        )
        rk = torch.randn(
            r_cap, t_steps, n_hh, heads, k_dim, dtype=torch.bfloat16, device=device
        )
        rv = torch.randn(
            r_cap, t_steps, n_hh, heads, v_dim, dtype=torch.bfloat16, device=device
        )
        a = torch.randn(batch, t_steps, heads, dtype=torch.bfloat16, device=device)
        b = torch.randn(
            batch, t_steps, n_hh, heads, dtype=torch.bfloat16, device=device
        )
        ra = torch.empty(r_cap, t_steps, heads, dtype=torch.bfloat16, device=device)
        rb = torch.empty(
            r_cap, t_steps, n_hh, heads, dtype=torch.bfloat16, device=device
        )
        a_log = torch.randn(heads, dtype=torch.float32, device=device) * 0.2
        dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.1
        ssm = (
            torch.randn(
                num_slots, heads, v_dim, k_dim, dtype=torch.float32, device=device
            )
            * 0.1
        )
        init_idx = torch.arange(batch, dtype=torch.int32, device=device)
        inter_idx = torch.arange(batch, dtype=torch.int32, device=device)

        with self.assertRaises(ValueError):
            gdp_verify_readonly_triton(
                q=q,
                replay_k_layer=rk,
                replay_v_layer=rv,
                a=a,
                b=b,
                replay_a_layer=ra,
                replay_b_layer=rb,
                a_log=a_log,
                dt_bias=dt_bias,
                ssm_states=ssm,
                initial_state_indices=init_idx,
                inter_state_indices=inter_idx,
                impl="invalid_impl",
            )

        # Warm up before CUDA graph capture, then mutate q and ssm in place before replay.
        _ = gdp_verify_readonly_triton(
            q=q,
            replay_k_layer=rk,
            replay_v_layer=rv,
            a=a,
            b=b,
            replay_a_layer=ra,
            replay_b_layer=rb,
            a_log=a_log,
            dt_bias=dt_bias,
            ssm_states=ssm,
            initial_state_indices=init_idx,
            inter_state_indices=inter_idx,
            impl="wy_tc",
        )
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = gdp_verify_readonly_triton(
                q=q,
                replay_k_layer=rk,
                replay_v_layer=rv,
                a=a,
                b=b,
                replay_a_layer=ra,
                replay_b_layer=rb,
                a_log=a_log,
                dt_bias=dt_bias,
                ssm_states=ssm,
                initial_state_indices=init_idx,
                inter_state_indices=inter_idx,
                impl="wy_tc",
            )
        torch.manual_seed(999)
        q.normal_()
        ssm.normal_(0.0, 0.15)
        graph.replay()
        torch.cuda.synchronize()
        eager_out = gdp_verify_readonly_triton(
            q=q,
            replay_k_layer=rk,
            replay_v_layer=rv,
            a=a,
            b=b,
            replay_a_layer=ra,
            replay_b_layer=rb,
            a_log=a_log,
            dt_bias=dt_bias,
            ssm_states=ssm,
            initial_state_indices=init_idx,
            inter_state_indices=inter_idx,
            impl="wy_tc",
        )
        self.assertTrue(torch.equal(graph_out, eager_out))

    def test_target_verify_skips_redundant_eager_decay_clamp(self) -> None:
        from types import SimpleNamespace

        from sglang.srt.layers.attention.linear.gdp_backend import GDPAttnBackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        class _StubGDPAttnBackend(GDPAttnBackend):
            def __init__(self):
                pass

        backend = _StubGDPAttnBackend()
        captured: dict[str, torch.Tensor] = {}

        def _fake_verify(layer, forward_batch, mixed_qkv, a, b):
            captured["a"] = a
            return torch.zeros((a.shape[0], a.shape[1], 4), dtype=a.dtype)

        backend._forward_target_verify = _fake_verify

        a_in = torch.tensor([[10.0, 20.0], [15.0, 25.0]], dtype=torch.bfloat16)
        fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)

        # Case 1: _verify_needs_decay_clamp=True -> forward_extend must NOT call torch.expm1
        layer = SimpleNamespace(
            g_clamp_value=20.0,
            _prefill_needs_decay_clamp=False,
            _verify_needs_decay_clamp=True,
            A_log=torch.zeros(2, dtype=torch.float32),
            dt_bias=torch.zeros(2, dtype=torch.float32),
        )
        with mock.patch("torch.expm1", side_effect=AssertionError("redundant clamp")):
            backend.forward_extend(
                layer, fb, torch.zeros((2, 8)), a_in, torch.zeros((2, 2))
            )
        self.assertTrue(torch.equal(captured["a"], a_in))

        # Case 2: even if both flags are set, _verify_needs_decay_clamp=True skips duplicate clamp
        layer._prefill_needs_decay_clamp = True
        with mock.patch("torch.expm1", side_effect=AssertionError("redundant clamp")):
            backend.forward_extend(
                layer, fb, torch.zeros((2, 8)), a_in, torch.zeros((2, 2))
            )
        self.assertTrue(torch.equal(captured["a"], a_in))

        # Case 3: legacy caller sets only _prefill_needs_decay_clamp=True -> still clamps safely
        layer._verify_needs_decay_clamp = False
        backend.forward_extend(
            layer, fb, torch.zeros((2, 8)), a_in, torch.zeros((2, 2))
        )
        self.assertLessEqual(captured["a"].float().max().item(), 20.01)

    def test_selective_pdl_on_vs_off_bitwise_1000_steps(self) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("Requires SM90+ CUDA device")

        device = torch.device("cuda")
        torch.manual_seed(2026)
        num_steps = 1000
        t_steps, n_hh, heads, k_dim, v_dim = 4, 3, 10, 128, 64

        for batch in (4, 32):
            ssm = (
                torch.randn(
                    batch, heads, v_dim, k_dim, dtype=torch.float32, device=device
                )
                * 0.1
            )
            a_log = torch.randn(heads, dtype=torch.float32, device=device) * 0.2
            dt_bias = torch.randn(heads, dtype=torch.float32, device=device) * 0.1
            init_idx = torch.arange(batch, dtype=torch.int32, device=device)
            inter_idx = torch.arange(batch, dtype=torch.int32, device=device)
            init_idx[-1] = -1

            q = torch.randn(
                batch, t_steps, heads, k_dim, dtype=torch.bfloat16, device=device
            )
            rk = torch.randn(
                batch, t_steps, n_hh, heads, k_dim, dtype=torch.bfloat16, device=device
            )
            rv = torch.randn(
                batch, t_steps, n_hh, heads, v_dim, dtype=torch.bfloat16, device=device
            )
            a = (
                torch.randn(batch, t_steps, heads, dtype=torch.bfloat16, device=device)
                * 0.5
                - 1.0
            )
            b = (
                torch.randn(
                    batch, t_steps, n_hh, heads, dtype=torch.bfloat16, device=device
                )
                * 0.5
            )
            ra_off = torch.zeros(
                batch, t_steps, heads, dtype=torch.bfloat16, device=device
            )
            rb_off = torch.zeros(
                batch, t_steps, n_hh, heads, dtype=torch.bfloat16, device=device
            )
            ra_on = torch.zeros_like(ra_off)
            rb_on = torch.zeros_like(rb_off)
            ra_auto = torch.zeros_like(ra_off)
            rb_auto = torch.zeros_like(rb_off)

            for impl in ("simt", "wy_tc"):
                for step in range(num_steps):
                    if step % 100 == 0:
                        q.normal_()
                        a.normal_(-1.0, 0.5)
                    out_off = gdp_verify_readonly_triton(
                        q=q,
                        replay_k_layer=rk,
                        replay_v_layer=rv,
                        a=a,
                        b=b,
                        replay_a_layer=ra_off,
                        replay_b_layer=rb_off,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        ssm_states=ssm,
                        initial_state_indices=init_idx,
                        inter_state_indices=inter_idx,
                        pdl_trigger=False,
                        impl=impl,
                    )
                    out_on = gdp_verify_readonly_triton(
                        q=q,
                        replay_k_layer=rk,
                        replay_v_layer=rv,
                        a=a,
                        b=b,
                        replay_a_layer=ra_on,
                        replay_b_layer=rb_on,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        ssm_states=ssm,
                        initial_state_indices=init_idx,
                        inter_state_indices=inter_idx,
                        pdl_trigger=True,
                        impl=impl,
                    )
                    out_auto = gdp_verify_readonly_triton(
                        q=q,
                        replay_k_layer=rk,
                        replay_v_layer=rv,
                        a=a,
                        b=b,
                        replay_a_layer=ra_auto,
                        replay_b_layer=rb_auto,
                        a_log=a_log,
                        dt_bias=dt_bias,
                        ssm_states=ssm,
                        initial_state_indices=init_idx,
                        inter_state_indices=inter_idx,
                        pdl_trigger=None,
                        impl=impl,
                    )
                    if step in (0, 250, 500, 999):
                        self.assertTrue(
                            torch.equal(out_off, out_on),
                            f"PDL ON vs OFF mismatch ({impl}, B={batch}, step={step})",
                        )
                        self.assertTrue(
                            torch.equal(out_off, out_auto),
                            f"PDL AUTO vs OFF mismatch ({impl}, B={batch}, step={step})",
                        )
                        self.assertTrue(torch.equal(ra_off, ra_on))
                        self.assertTrue(torch.equal(rb_off, rb_on))
                        self.assertTrue(torch.equal(ra_off, ra_auto))
                        self.assertTrue(torch.equal(rb_off, rb_auto))


if __name__ == "__main__":
    unittest.main()
