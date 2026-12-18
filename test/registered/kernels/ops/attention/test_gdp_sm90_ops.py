"""Unit tests for SM90 GDP arena zero-seed verify, prefill prep, and in_proj split."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.gdp_backend import (
    _arena_zero_seed_enabled,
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
        num_layers, s_live, s_scr, k_draft, h, d, v = 2, 4, 3, 4, 2, 8, 8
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


if __name__ == "__main__":
    unittest.main()
