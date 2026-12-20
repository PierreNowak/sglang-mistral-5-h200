"""GPU unit tests for Mistral 5 / Nemotron Shortcut SM90 runtime optimizations:
bitwise-identical Triton GDP verify state seeding & index hoisting, small-M
tiny_gemm_bf16 dispatch vs cuBLAS, SparseMqaAttnBackend draft_extend CUDA graph
enablement, M=0 idle safety, and deterministic auto-fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.gdp_backend import (
    GDPAttnBackend,
    _seed_gdp_verify_states,
)
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.models.nemotron_shortcut import (
    NemotronShortcutMoE,
    _replicated_bf16_linear,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestMistral5Sm90Runtime(CustomTestCase):
    def test_gdp_verify_seed_triton_bitwise_equal_and_m0_safe(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for Triton GDP verify seed test")
        from sglang.kernels.ops.attention.gdp_verify_seed import (
            seed_gdp_verify_states_triton,
        )

        torch.manual_seed(0)
        device = torch.device("cuda")
        num_pool_slots = 32
        num_draft = 4
        heads, v_dim, k_dim = 16, 128, 64
        ssm_states = torch.randn(
            num_pool_slots, heads, v_dim, k_dim, device=device, dtype=torch.float32
        )

        for batch in (0, 1, 4, 16):
            flat_tri = torch.zeros(
                num_pool_slots * num_draft,
                heads,
                v_dim,
                k_dim,
                device=device,
                dtype=torch.float32,
            )
            flat_ref = flat_tri.clone()
            slots = torch.randperm(num_pool_slots, device=device)[:batch].to(
                torch.int64
            )
            base = (
                torch.randperm(num_pool_slots, device=device)[:batch].to(torch.int64)
                * num_draft
            )

            seed_gdp_verify_states_triton(ssm_states, flat_tri, slots, base)
            if batch > 0:
                flat_ref[base] = ssm_states[slots]
            self.assertTrue(torch.equal(flat_tri, flat_ref))

            # Also verify wrapper path.
            flat_wrap = torch.zeros_like(flat_ref)
            _seed_gdp_verify_states(ssm_states, flat_wrap, slots, base)
            self.assertTrue(torch.equal(flat_wrap, flat_ref))

    def test_gdp_verify_index_hoisting_reuses_cache_across_layers(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for GDP verify index hoisting test")
        device = torch.device("cuda")
        backend = SimpleNamespace(
            num_householder=2,
            req_to_token_pool=SimpleNamespace(size=16),
            verify_intermediate_state_indices=torch.arange(
                16, dtype=torch.int32, device=device
            ),
            _verify_index_cache=None,
            _arena_zero_seed_enabled=False,
            _arena_verify_indices=lambda *args, **kwargs: None,
            _replay_k=None,
            _fused_conv_split_enabled=False,
            _verify_vsplit_enabled=False,
        )
        backend._layer_dims = lambda layer: GDPAttnBackend._layer_dims(backend, layer)

        batch = 2
        num_draft = 3
        heads, k_dim, v_dim = 2, 8, 8
        conv_dim = 2 * heads * v_dim + 2 * heads * k_dim + heads * k_dim
        backend.forward_metadata = SimpleNamespace(
            retrieve_parent_token=None,
            mamba_cache_indices=torch.tensor([1, 3], dtype=torch.int32, device=device),
        )
        layer_cache = SimpleNamespace(
            conv=[torch.zeros(16, conv_dim, 4, device=device, dtype=torch.bfloat16)],
            intermediate_conv_window=[
                torch.zeros(
                    16, num_draft, conv_dim, 4, device=device, dtype=torch.bfloat16
                )
            ],
            temporal=torch.zeros(
                16, heads, v_dim, k_dim, device=device, dtype=torch.float32
            ),
            intermediate_ssm=torch.zeros(
                16, num_draft, heads, v_dim, k_dim, device=device, dtype=torch.float32
            ),
        )
        backend.state_layer_cache = lambda layer_id: layer_cache

        fb = SimpleNamespace(
            spec_info=SimpleNamespace(draft_token_num=num_draft),
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32, device=device),
        )
        mixed_qkv = torch.zeros(
            batch * num_draft, conv_dim, device=device, dtype=torch.bfloat16
        )
        a = torch.zeros(batch * num_draft, heads, device=device, dtype=torch.bfloat16)
        b = torch.zeros(
            batch * num_draft, 2 * heads, device=device, dtype=torch.bfloat16
        )

        select_calls = []
        precomputed_seen = []

        def _fake_select(tbl, req_idx, valid, size):
            select_calls.append(1)
            return req_idx

        def _fake_conv(x, *args, **kwargs):
            return x

        def _fake_verify(**kwargs):
            precomputed_seen.append(kwargs.get("precomputed"))
            return torch.zeros(
                batch * num_draft, heads, v_dim, device=device, dtype=torch.bfloat16
            )

        with (
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.select_verify_intermediate_state_indices",
                side_effect=_fake_select,
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.causal_conv1d_update",
                side_effect=_fake_conv,
            ),
            patch(
                "sglang.srt.layers.attention.linear.gdp_backend.gdp_verify_flashinfer",
                side_effect=_fake_verify,
            ),
        ):
            for layer_id in (0, 1, 2):
                layer = SimpleNamespace(
                    layer_id=layer_id,
                    num_v_heads=heads,
                    head_k_dim=k_dim,
                    head_v_dim=v_dim,
                    conv_weights=None,
                    bias=None,
                    activation="silu",
                    A_log=None,
                    dt_bias=None,
                )
                GDPAttnBackend._forward_target_verify(
                    backend, layer, fb, mixed_qkv, a, b
                )

        self.assertEqual(len(select_calls), 1)
        self.assertEqual(len(precomputed_seen), 3)
        self.assertIs(precomputed_seen[0], precomputed_seen[1])
        self.assertIs(precomputed_seen[1], precomputed_seen[2])

    def test_tiny_gemm_dispatch_matches_cublas_and_respects_deterministic_and_m0(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for tiny_gemm dispatch test")
        if torch.cuda.get_device_capability()[0] < 9:
            self.skipTest("tiny_gemm_bf16 requires SM90+")

        torch.manual_seed(0)
        device = torch.device("cuda")
        k, n = 768, 512

        lin = ReplicatedLinear(k, n, bias=False, params_dtype=torch.bfloat16).to(device)
        with torch.no_grad():
            lin.weight.copy_(
                torch.randn(n, k, device=device, dtype=torch.bfloat16) * 0.1
            )

        for m in (0, 1, 4, 16):
            x = torch.randn(m, k, device=device, dtype=torch.bfloat16) * 0.5
            with patch(
                "sglang.srt.models.nemotron_shortcut.batch_invariant_or_deterministic",
                return_value=False,
            ):
                out_fast = _replicated_bf16_linear(lin, x)
            ref = torch.nn.functional.linear(x, lin.weight)
            self.assertEqual(out_fast.shape, (m, n))
            if m > 0:
                torch.testing.assert_close(out_fast, ref, atol=2e-2, rtol=2e-2)

        # Deterministic mode MUST bypass tiny_gemm_bf16.
        x4 = torch.randn(4, k, device=device, dtype=torch.bfloat16)
        with (
            patch(
                "sglang.srt.models.nemotron_shortcut.batch_invariant_or_deterministic",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.gemm.tiny_gemm.tiny_gemm_bf16",
                side_effect=AssertionError(
                    "tiny_gemm_bf16 must be bypassed in deterministic mode"
                ),
            ),
        ):
            out_det = _replicated_bf16_linear(lin, x4)
        self.assertTrue(
            torch.equal(out_det, torch.nn.functional.linear(x4, lin.weight))
        )

        # Verify NemotronShortcutMoE._forward router tiny_gemm_bf16 path & deterministic fallback.
        lin2 = ReplicatedLinear(n, k, bias=False, params_dtype=torch.bfloat16).to(
            device
        )
        with torch.no_grad():
            lin2.weight.copy_(
                torch.randn(k, n, device=device, dtype=torch.bfloat16) * 0.1
            )

        seen_logits = []
        moe = SimpleNamespace(
            layer_id=0,
            gate=lin,
            tiny_router_gemm_max_tokens=16,
            _tiny_fc1_latent_max_tokens=16,
            _tiny_fc2_latent_max_tokens=16,
            _use_fused_ep_routing=False,
            _use_fused_latent_ar_norm=False,
            _use_latent_dp_moe=False,
            _use_row_parallel_fc2=False,
            topk=lambda h, logits: seen_logits.append(logits) or (logits, logits),
            fc1_latent_proj=lin,
            experts=lambda latent, topk_out: latent,
            reduce_routed=False,
            fc2_norm=lambda r: r,
            fc2_latent_proj=lin2,
            shared_experts=lambda s: torch.zeros(
                s.shape[0], k, device=device, dtype=torch.bfloat16
            ),
        )
        moe._run_router = lambda x: NemotronShortcutMoE._run_router(moe, x)
        moe._run_fc2_and_shared = lambda r, s, **kw: (
            NemotronShortcutMoE._run_fc2_and_shared(moe, r, s, **kw)
        )

        moe_out = NemotronShortcutMoE._forward(moe, x4, x4)
        self.assertEqual(moe_out.shape, (4, k))
        ref_logits = torch.mm(x4, lin.weight.t(), out_dtype=torch.float32)
        self.assertEqual(seen_logits[-1].dtype, torch.float32)
        torch.testing.assert_close(seen_logits[-1], ref_logits, atol=2e-2, rtol=2e-2)

    def test_sparse_mqa_draft_extend_cg_gating(self):
        from sglang.srt.environ import envs
        from sglang.srt.speculative.eagle_worker_v2 import (
            _sparse_mqa_draft_extend_cg_enabled,
        )

        with patch(
            "sglang.srt.speculative.eagle_worker_v2.batch_invariant_or_deterministic",
            return_value=False,
        ):
            with envs.SGLANG_MISTRAL5_OPT_INFRA.override(True):
                self.assertTrue(_sparse_mqa_draft_extend_cg_enabled())
            with envs.SGLANG_MISTRAL5_OPT_INFRA.override(False):
                self.assertFalse(_sparse_mqa_draft_extend_cg_enabled())

        with patch(
            "sglang.srt.speculative.eagle_worker_v2.batch_invariant_or_deterministic",
            return_value=True,
        ):
            with envs.SGLANG_MISTRAL5_OPT_INFRA.override(True):
                self.assertFalse(_sparse_mqa_draft_extend_cg_enabled())

    def test_tiny_gemm_scoped_to_sm90_only(self):
        from sglang.srt.models.nemotron_shortcut import _tiny_latent_gemm_max_tokens

        for sm_ver in (80, 100, 120):
            with patch(
                "sglang.kernels.arch.current_arch",
                return_value=SimpleNamespace(cuda=SimpleNamespace(sm_version=sm_ver)),
            ):
                self.assertEqual(
                    _tiny_latent_gemm_max_tokens(768, 4096),
                    0,
                    f"SM{sm_ver} must not use SM90-tuned tiny_gemm thresholds",
                )


if __name__ == "__main__":
    unittest.main()
