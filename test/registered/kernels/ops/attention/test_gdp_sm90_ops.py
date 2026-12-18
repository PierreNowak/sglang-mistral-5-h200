"""Unit tests for SM90 GDP arena zero-seed verify, prefill prep, and in_proj split."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.gdp_in_proj_split import gdp_split_in_proj_triton
from sglang.kernels.ops.attention.gdp_prefill_prep import (
    gdp_gates_triton,
    gdp_unpack_and_l2norm_triton,
)
from sglang.srt.layers.attention.linear.gdp_backend import (
    _arena_zero_seed_enabled,
    _build_extend_cu_seqlens_cpu,
    _cpu_cu_seqlens_enabled,
    _fused_prefill_prep_enabled,
    build_gdp_track_plan,
    gdp_gates,
    gdp_split_conv_output,
    gdp_verify_flashinfer,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    arena_state_pool,
    arena_verify_indices,
)
from sglang.srt.mem_cache.kv.layout.parts import ADDRESS_GRANULE_BYTES
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestGdpArenaZeroSeed(CustomTestCase):
    def test_arena_verify_indices_and_read_only_committed_slot(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        device = torch.device("cuda")
        # Shared arena storage holding [L, S_live, H, D, V] + [L, S_scr, K, H, D, V].
        # Slot byte size h*d*v*4 = 4096 matches ADDRESS_GRANULE_BYTES.
        num_layers, s_live, s_scr, k_draft, h, d, v = 2, 4, 3, 4, 2, 16, 32
        live_elems = num_layers * s_live * h * d * v
        scr_elems = num_layers * s_scr * k_draft * h * d * v
        granule_elems = ADDRESS_GRANULE_BYTES // 4
        # Pad live_elems to ADDRESS_GRANULE_BYTES alignment.
        pad = (-live_elems) % granule_elems
        arena = torch.zeros(
            live_elems + pad + scr_elems, dtype=torch.float32, device=device
        )
        temporal = arena[:live_elems].view(num_layers, s_live, h, d, v)
        scratch = arena[live_elems + pad :].view(num_layers, s_scr, k_draft, h, d, v)
        temporal.copy_(torch.randn_like(temporal))
        temporal_before = temporal.clone()

        cache_indices = torch.tensor([2, -1], dtype=torch.int32, device=device)
        scratch_rows = torch.tensor([1, 0], dtype=torch.int32, device=device)
        all_idx = arena_verify_indices(
            temporal,
            scratch,
            cache_indices,
            scratch_rows,
            k_draft,
            ADDRESS_GRANULE_BYTES,
        )
        layer0_idx = all_idx.layer(0)
        pool0 = arena_state_pool(temporal[0], layer0_idx.granule)
        # Committed row 0 maps directly to temporal[0, 2]; padded row 1 maps to -1.
        self.assertEqual(int(layer0_idx.committed[1].item()), -1)
        self.assertTrue(
            torch.equal(pool0[int(layer0_idx.committed[0].item())], temporal[0, 2])
        )
        # Verify gdp_verify_flashinfer invokes FlashInfer with arena pool without mutating temporal.
        captured = {}

        def _fake_mtp(**kwargs):
            captured.update(kwargs)
            q = kwargs["q"]
            return torch.zeros(
                (q.shape[0], q.shape[1], q.shape[2], kwargs["v"].shape[-1]),
                dtype=q.dtype,
                device=q.device,
            ), None

        layer = SimpleNamespace(
            A_log=torch.zeros(h, device=device, dtype=torch.float32),
            dt_bias=torch.zeros(h, device=device, dtype=torch.float32),
        )
        with patch("flashinfer.cake_gated_delta_product_mtp", side_effect=_fake_mtp):
            out = gdp_verify_flashinfer(
                layer=layer,
                query=torch.randn(2 * k_draft, h, d, device=device),
                key=torch.randn(2 * k_draft, 2, h, d, device=device),
                value=torch.randn(2 * k_draft, 2, h, v, device=device),
                a=torch.randn(2 * k_draft, h, device=device),
                b=torch.randn(2 * k_draft, 2 * h, device=device),
                ssm_states=temporal[0],
                cache_indices=cache_indices,
                scratch=scratch[0],
                scratch_rows=scratch_rows,
                num_draft_tokens=k_draft,
                arena_indices=layer0_idx,
            )
        self.assertEqual(out.shape, (2 * k_draft, h, v))
        self.assertTrue(
            torch.equal(captured["initial_state_indices"], layer0_idx.committed)
        )
        self.assertTrue(torch.equal(captured["ssm_state_indices"], layer0_idx.scratch))
        self.assertTrue(torch.equal(temporal, temporal_before))

    def test_arena_zero_seed_gates(self):
        with (
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.batch_invariant_or_deterministic",
                return_value=True,
            ),
        ):
            self.assertFalse(_arena_zero_seed_enabled(True))

        with (
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=False),
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.batch_invariant_or_deterministic",
                return_value=False,
            ),
        ):
            self.assertFalse(_arena_zero_seed_enabled(True))

        with (
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.batch_invariant_or_deterministic",
                return_value=False,
            ),
        ):
            self.assertFalse(_arena_zero_seed_enabled(False))
            self.assertTrue(_arena_zero_seed_enabled(True))


class TestGdpPrefillAndInProjOps(CustomTestCase):
    def test_unpack_l2norm_and_gates_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(3)
        device = torch.device("cuda")
        n, h, dk, dv = 3, 8, 128, 128
        conv_dim = n * h * (dv + dk) + h * dk
        for num_tokens in (0, 1, 17, 128):
            mixed = torch.randn(
                (num_tokens, conv_dim), dtype=torch.bfloat16, device=device
            )
            q_ref, k_ref, v_ref = gdp_split_conv_output(
                mixed, num_householder=n, num_heads=h, head_k_dim=dk, head_v_dim=dv
            )
            q_ref = (
                q_ref.float()
                * torch.rsqrt((q_ref.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            ).to(torch.bfloat16)
            k_ref = (
                k_ref.float()
                * torch.rsqrt((k_ref.float() ** 2).sum(dim=-1, keepdim=True) + 1e-6)
            ).to(torch.bfloat16)

            q_tri, k_tri, v_tri = gdp_unpack_and_l2norm_triton(
                mixed, num_householder=n, num_heads=h, head_k_dim=dk, head_v_dim=dv
            )
            self.assertTrue(torch.equal(v_ref, v_tri))
            if num_tokens > 0:
                torch.testing.assert_close(q_tri, q_ref, atol=1e-2, rtol=1e-2)
                torch.testing.assert_close(k_tri, k_ref, atol=1e-2, rtol=1e-2)

            a_log = torch.randn(h, dtype=torch.float32, device=device)
            dt_bias = torch.randn(h, dtype=torch.float32, device=device)
            a = torch.randn((num_tokens, h), dtype=torch.bfloat16, device=device)
            b = torch.randn((num_tokens, n * h), dtype=torch.bfloat16, device=device)
            alpha_ref, beta_ref = gdp_gates(
                A_log=a_log, dt_bias=dt_bias, a=a, b=b, num_householder=n
            )
            alpha_tri, beta_tri = gdp_gates_triton(
                A_log=a_log, dt_bias=dt_bias, a=a, b=b, num_householder=n
            )
            if num_tokens > 0:
                torch.testing.assert_close(alpha_tri, alpha_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(beta_tri, beta_ref, atol=1e-5, rtol=1e-5)

    def test_in_proj_split_bit_exact_nan_and_reload(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        torch.manual_seed(4)
        device = torch.device("cuda")
        z_dim, vkq_dim, b_dim, a_dim = 512, 1280, 24, 8
        total = z_dim + vkq_dim + b_dim + a_dim
        a_log = torch.randn(a_dim, dtype=torch.float32, device=device)
        dt_bias = torch.randn(a_dim, dtype=torch.float32, device=device)
        g_clamp = 20.0
        for num_tokens in (0, 1, 4, 64):
            proj = torch.randn((num_tokens, total), dtype=torch.bfloat16, device=device)
            if num_tokens > 0:
                proj[0, z_dim + vkq_dim + b_dim] = float("nan")
            z_ref, vkq_ref, b_ref, a_ref = proj.split(
                [z_dim, vkq_dim, b_dim, a_dim], dim=-1
            )
            bound = torch.expm1(g_clamp * torch.exp(-a_log))
            upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
            a_ref_clamped = torch.minimum(a_ref.float(), upper - dt_bias).to(
                a_ref.dtype
            )
            z_tri, vkq_tri, b_tri, a_tri = gdp_split_in_proj_triton(
                proj,
                value_dim=z_dim,
                conv_dim=vkq_dim,
                b_dim=b_dim,
                a_dim=a_dim,
                a_log=a_log,
                dt_bias=dt_bias,
                g_clamp_value=g_clamp,
            )
            self.assertTrue(torch.equal(z_ref.contiguous(), z_tri))
            self.assertTrue(torch.equal(vkq_ref.contiguous(), vkq_tri))
            self.assertTrue(torch.equal(b_ref.contiguous(), b_tri))
            self.assertTrue(torch.equal(torch.isnan(a_ref_clamped), torch.isnan(a_tri)))
            finite = ~torch.isnan(a_ref_clamped)
            self.assertTrue(
                torch.equal(
                    a_ref_clamped[finite].view(torch.uint16),
                    a_tri[finite].view(torch.uint16),
                )
            )

        # In-place weight reload via .data.copy_ must take effect immediately.
        proj = torch.full((2, total), 50.0, dtype=torch.bfloat16, device=device)
        a_log.data.copy_(torch.full_like(a_log, -2.0))
        dt_bias.data.copy_(torch.full_like(dt_bias, 1.5))
        _, _, _, a_reloaded = gdp_split_in_proj_triton(
            proj,
            value_dim=z_dim,
            conv_dim=vkq_dim,
            b_dim=b_dim,
            a_dim=a_dim,
            a_log=a_log,
            dt_bias=dt_bias,
            g_clamp_value=g_clamp,
        )
        bound = torch.expm1(g_clamp * torch.exp(-a_log))
        upper = torch.log(bound.clamp_min(torch.finfo(torch.float32).tiny))
        expected = torch.minimum(proj[:, -a_dim:].float(), upper - dt_bias).to(
            torch.bfloat16
        )
        self.assertTrue(torch.equal(expected, a_reloaded))

    def test_cu_seqlens_cpu_guards_and_track_plan_split_cut(self):
        # Mismatched length or TBO split must return None.
        fb_mismatch = SimpleNamespace(
            batch_size=3, extend_seq_lens_cpu=[10, 20], tbo_parent_token_range=None
        )
        self.assertIsNone(_build_extend_cu_seqlens_cpu(fb_mismatch, enabled=True))
        fb_tbo = SimpleNamespace(
            batch_size=2, extend_seq_lens_cpu=[10, 20], tbo_parent_token_range=(0, 10)
        )
        self.assertIsNone(_build_extend_cu_seqlens_cpu(fb_tbo, enabled=True))
        fb_ok = SimpleNamespace(
            batch_size=2, extend_seq_lens_cpu=[10, 20], tbo_parent_token_range=None
        )
        cu = _build_extend_cu_seqlens_cpu(fb_ok, enabled=True)
        self.assertTrue(torch.equal(cu, torch.tensor([0, 10, 30], dtype=torch.int32)))

        # Single-request split produces split_cut and CPU cu_seqlens.
        plan = build_gdp_track_plan(
            track_rows=[0],
            track_seqlens=[128],
            extend_lens=[200],
            prefix_lens=[0],
            chunk_size=64,
            cache_indices=torch.tensor([1], dtype=torch.int32),
            track_dst=torch.tensor([2], dtype=torch.int32),
        )
        self.assertEqual(plan.split_cut, 128)
        self.assertTrue(
            torch.equal(
                plan.first_cu_seqlens_cpu, torch.tensor([0, 128], dtype=torch.int32)
            )
        )
        self.assertTrue(
            torch.equal(
                plan.second_cu_seqlens_cpu, torch.tensor([0, 72], dtype=torch.int32)
            )
        )

        # Deterministic auto-fallback gates.
        with (
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.get_platform",
                return_value=SimpleNamespace(is_sm90=True),
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.batch_invariant_or_deterministic",
                return_value=True,
            ),
        ):
            self.assertFalse(_cpu_cu_seqlens_enabled())
            self.assertFalse(_fused_prefill_prep_enabled())


if __name__ == "__main__":
    unittest.main()
