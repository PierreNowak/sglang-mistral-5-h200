"""GPU unit tests for SM90 persistent W4A16 MXFP4 fused MoE kernel (decode +
2-CTA prefill), M=0 Attn-DP idle safety, CUDA graph replay, in-place layer
preparation, and layer-gating invariants."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
    Sm90Mxfp4XdecLayerState,
    _load_decode_module,
    _load_prefill_module,
    can_use_sm90_mxfp4_xdec,
    pack_mxfp4_weights,
    prepare_sm90_mxfp4_xdec_layer,
    run_sm90_mxfp4_xdec_moe,
    select_expert_cap,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _dequant_mxfp4_ref(packed_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed_u8.device,
        dtype=torch.float32,
    )
    r, half_k = packed_u8.shape
    codes = torch.stack((packed_u8 & 15, packed_u8 >> 4), dim=-1).reshape(r, half_k * 2)
    vals = lut[codes.long()]
    scales = (
        (sf_u8.to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=1)
    )
    return vals * scales


def _ref_mxfp4_clamped_relu2_moe(
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_f32: list[torch.Tensor],
    w2_f32: list[torch.Tensor],
    num_local_experts: int,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    m, h = x.shape
    out = torch.zeros((m, h), device=x.device, dtype=torch.float32)
    x_f32 = x.float()
    for e in range(num_local_experts):
        mask = topk_ids == e
        if not mask.any():
            continue
        t_idx, k_idx = mask.nonzero(as_tuple=True)
        h1 = x_f32[t_idx] @ w1_f32[e].t()
        c = (16.0 * torch.tanh(h1 / 16.0)).to(torch.bfloat16)
        act = torch.relu(c).square().to(torch.bfloat16).float()
        y = (act @ w2_f32[e].t()).to(torch.bfloat16).float()
        w = topk_weights[t_idx, k_idx].float() * routed_scaling_factor
        out.index_add_(0, t_idx, y * w.unsqueeze(-1))
    return out.to(torch.bfloat16)


class TestSm90Mxfp4W4A16Moe(CustomTestCase):
    def _run_shape(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        batch_sizes: list[int],
    ) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Requires Hopper SM90 GPU")

        torch.manual_seed(0)
        device = torch.device("cuda")
        w1_u8 = torch.randint(
            0,
            256,
            (num_local_experts, intermediate_size, hidden_size // 2),
            dtype=torch.uint8,
            device=device,
        )
        w1_s = torch.randint(
            118,
            128,
            (num_local_experts, intermediate_size, hidden_size // 32),
            dtype=torch.uint8,
            device=device,
        )
        w2_u8 = torch.randint(
            0,
            256,
            (num_local_experts, hidden_size, intermediate_size // 2),
            dtype=torch.uint8,
            device=device,
        )
        w2_s = torch.randint(
            118,
            128,
            (num_local_experts, hidden_size, intermediate_size // 32),
            dtype=torch.uint8,
            device=device,
        )
        # Hoist per-expert dequantization out of the batch loop for fast CI runs.
        w1_f32 = [
            _dequant_mxfp4_ref(w1_u8[e], w1_s[e]) for e in range(num_local_experts)
        ]
        w2_f32 = [
            _dequant_mxfp4_ref(w2_u8[e], w2_s[e]) for e in range(num_local_experts)
        ]

        w1_p, gs1 = pack_mxfp4_weights(
            weight_u8=w1_u8, scale_u8=w1_s, permute_g1_slab=True
        )
        w2_p, gs2 = pack_mxfp4_weights(weight_u8=w2_u8, scale_u8=w2_s)
        expert_cap, max_chunk_m = select_expert_cap(num_local_experts)
        decode_mod = _load_decode_module(hidden_size, intermediate_size, expert_cap)
        prefill_mod = _load_prefill_module(hidden_size, intermediate_size, expert_cap)
        state = Sm90Mxfp4XdecLayerState(
            w13_packed=w1_p,
            gs13=gs1,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            expert_cap=expert_cap,
            max_chunk_m=max_chunk_m,
            top_k=10,
            decode_mod=decode_mod,
            prefill_mod=prefill_mod,
        )

        for m in batch_sizes:
            x = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16)
                * 0.25
            )
            if m == 0:
                topk_ids = torch.empty((0, 10), device=device, dtype=torch.int32)
                topk_weights = torch.empty((0, 10), device=device, dtype=torch.float32)
                out = run_sm90_mxfp4_xdec_moe(
                    state=state,
                    hidden_states=x,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    routed_scaling_factor=1.0,
                )
                self.assertEqual(out.shape, (0, hidden_size))
                continue

            topk_ids = (
                torch.rand((m, num_local_experts), device=device)
                .topk(10, dim=-1)
                .indices.to(torch.int32)
            )
            # Exercise EP non-local experts (-1) on every 3rd slot.
            topk_ids[:, ::3] = -1
            topk_weights = torch.rand((m, 10), device=device, dtype=torch.float32)
            routed_scale = 1.25 if m == 4 else 1.0

            out = run_sm90_mxfp4_xdec_moe(
                state=state,
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                routed_scaling_factor=routed_scale,
            )
            ref = _ref_mxfp4_clamped_relu2_moe(
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                w1_f32=w1_f32,
                w2_f32=w2_f32,
                num_local_experts=num_local_experts,
                routed_scaling_factor=routed_scale,
            )
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            rel = (out.float() - ref.float()).abs().max().item() / (
                ref.float().abs().max().item() + 1e-6
            )
            self.assertGreater(cos, 0.9999, f"m={m}: cos={cos} rel={rel}")
            self.assertLess(rel, 0.015, f"m={m}: cos={cos} rel={rel}")

    def test_nano_shape_decode_chunked_and_prefill(self):
        self._run_shape(768, 4096, 512, [0, 1, 4, 16, 17, 64, 600, 1024])

    def test_flash_shape_decode_and_prefill(self):
        self._run_shape(1536, 7168, 64, [0, 1, 4, 16, 17, 64, 1024])

    def test_decode_cuda_graph_capture_and_replay(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Requires Hopper SM90 GPU")

        device = torch.device("cuda")
        H, I, E, K, M = 768, 4096, 16, 4, 16
        torch.manual_seed(3)
        w1_u8 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
        w1_s = torch.randint(
            118, 128, (E, I, H // 32), dtype=torch.uint8, device=device
        )
        w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
        w2_s = torch.randint(
            118, 128, (E, H, I // 32), dtype=torch.uint8, device=device
        )
        w1_p, gs1 = pack_mxfp4_weights(
            weight_u8=w1_u8, scale_u8=w1_s, permute_g1_slab=True
        )
        w2_p, gs2 = pack_mxfp4_weights(weight_u8=w2_u8, scale_u8=w2_s)
        expert_cap, max_chunk_m = select_expert_cap(E)
        decode_mod = _load_decode_module(H, I, expert_cap)
        state = Sm90Mxfp4XdecLayerState(
            w13_packed=w1_p,
            gs13=gs1,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=expert_cap,
            max_chunk_m=max_chunk_m,
            top_k=K,
            decode_mod=decode_mod,
        )

        x_buf = torch.randn((M, H), device=device, dtype=torch.bfloat16) * 0.25
        ids_buf = (
            torch.rand((M, E), device=device).topk(K, dim=-1).indices.to(torch.int32)
        )
        tw_buf = torch.rand((M, K), device=device, dtype=torch.float32)
        out_buf = torch.empty((M, H), device=device, dtype=torch.bfloat16)

        # Warm up workspace allocation before CUDA graph capture.
        run_sm90_mxfp4_xdec_moe(
            state=state,
            hidden_states=x_buf,
            topk_ids=ids_buf,
            topk_weights=tw_buf,
            out=out_buf,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run_sm90_mxfp4_xdec_moe(
                state=state,
                hidden_states=x_buf,
                topk_ids=ids_buf,
                topk_weights=tw_buf,
                out=out_buf,
            )

        # Replay twice with fresh inputs to prove persistent ctr parity state survives replay.
        for step in range(2):
            x_new = torch.randn((M, H), device=device, dtype=torch.bfloat16) * 0.25
            ids_new = (
                torch.rand((M, E), device=device)
                .topk(K, dim=-1)
                .indices.to(torch.int32)
            )
            tw_new = torch.rand((M, K), device=device, dtype=torch.float32)
            x_buf.copy_(x_new)
            ids_buf.copy_(ids_new)
            tw_buf.copy_(tw_new)
            g.replay()
            torch.cuda.synchronize()
            eager = run_sm90_mxfp4_xdec_moe(
                state=state,
                hidden_states=x_new,
                topk_ids=ids_new,
                topk_weights=tw_new,
            )
            cos = torch.nn.functional.cosine_similarity(
                out_buf.float().flatten(), eager.float().flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.99999, f"replay step={step}: cos={cos}")

    def test_prepare_sm90_mxfp4_xdec_layer_in_place_repack(self):
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Requires Hopper SM90 GPU")

        device = torch.device("cuda")
        H, I, E, K = 768, 4096, 16, 4
        torch.manual_seed(5)
        layer = torch.nn.Module()
        layer.hidden_size = H
        layer.intermediate_size_per_partition = I
        layer.num_local_experts = E
        layer.num_experts = E
        layer.moe_runner_config = SimpleNamespace(top_k=K)
        layer.register_parameter(
            "w13_weight",
            torch.nn.Parameter(
                torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w13_weight_scale",
            torch.nn.Parameter(
                torch.randint(
                    118, 128, (E, I, H // 32), dtype=torch.uint8, device=device
                ),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2_weight",
            torch.nn.Parameter(
                torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device),
                requires_grad=False,
            ),
        )
        layer.register_parameter(
            "w2_weight_scale",
            torch.nn.Parameter(
                torch.randint(
                    118, 128, (E, H, I // 32), dtype=torch.uint8, device=device
                ),
                requires_grad=False,
            ),
        )

        prepare_sm90_mxfp4_xdec_layer(layer)
        self.assertFalse(hasattr(layer, "w13_weight"))
        self.assertFalse(hasattr(layer, "w2_weight"))
        self.assertTrue(hasattr(layer, "w13_xdec_weight"))
        self.assertTrue(hasattr(layer, "w2_xdec_weight"))
        self.assertIsNotNone(layer.sm90_mxfp4_xdec_state.decode_ws)

    def test_can_use_sm90_mxfp4_xdec_gating(self):
        if not torch.cuda.is_available():
            self.skipTest("Requires CUDA device")
        device = torch.device("cuda")
        layer = torch.nn.Module()
        layer.moe_runner_config = SimpleNamespace(
            is_gated=False,
            activation="relu2",
            gemm1_clamp_limit=16.0,
            top_k=10,
            routed_scaling_factor=3.16,
        )
        layer.params_dtype = torch.bfloat16
        layer.with_bias = False
        layer.num_local_experts = 64
        layer.hidden_size = 1536
        layer.intermediate_size_per_partition = 7168
        layer.w13_weight = torch.empty((1,), dtype=torch.uint8, device=device)
        layer.w13_weight_scale = torch.empty((1,), dtype=torch.uint8, device=device)
        layer.w2_weight = torch.empty((1,), dtype=torch.uint8, device=device)
        layer.w2_weight_scale = torch.empty((1,), dtype=torch.uint8, device=device)

        def check_gate(flag=True, deterministic=False, a2a_none=True):
            a2a = SimpleNamespace(is_none=lambda: a2a_none)
            with (
                patch(
                    "sglang.srt.environ.envs.SGLANG_USE_SM90_MXFP4_W4A16_MOE.get",
                    return_value=flag,
                ),
                patch(
                    "sglang.srt.layers.quantization.mxfp8_input.batch_invariant_or_deterministic",
                    return_value=deterministic,
                ),
                patch(
                    "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                    return_value=a2a,
                ),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
            ):
                return can_use_sm90_mxfp4_xdec(layer)

        self.assertTrue(check_gate())
        self.assertFalse(check_gate(deterministic=True))
        self.assertFalse(check_gate(flag=False))
        self.assertFalse(check_gate(a2a_none=False))
        # Reject CPU-resident weights even on an SM90 host.
        saved_w13 = layer.w13_weight
        layer.w13_weight = torch.empty((1,), dtype=torch.uint8, device="cpu")
        self.assertFalse(check_gate())
        # Reject non-MXFP4 (BF16) weights.
        layer.w13_weight = torch.empty((1,), dtype=torch.bfloat16, device=device)
        self.assertFalse(check_gate())
        layer.w13_weight = saved_w13

    def test_prefill_workspace_fixed_no_realloc_and_cg_bypass(self):
        from sglang.kernels.ops.moe import sm90_mxfp4_w4a16_moe as mod

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Requires Hopper SM90 GPU")

        device = torch.device("cuda")
        H, I, E, K = 768, 4096, 16, 4
        torch.manual_seed(1)
        w1_u8 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
        w1_s = torch.randint(
            118, 128, (E, I, H // 32), dtype=torch.uint8, device=device
        )
        w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
        w2_s = torch.randint(
            118, 128, (E, H, I // 32), dtype=torch.uint8, device=device
        )
        w1_p, gs1 = pack_mxfp4_weights(
            weight_u8=w1_u8, scale_u8=w1_s, permute_g1_slab=True
        )
        w2_p, gs2 = pack_mxfp4_weights(weight_u8=w2_u8, scale_u8=w2_s)
        expert_cap, max_chunk_m = select_expert_cap(E)
        decode_mod = _load_decode_module(H, I, expert_cap)
        prefill_mod = _load_prefill_module(H, I, expert_cap)
        state = Sm90Mxfp4XdecLayerState(
            w13_packed=w1_p,
            gs13=gs1,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=expert_cap,
            max_chunk_m=max_chunk_m,
            top_k=K,
            decode_mod=decode_mod,
            prefill_mod=prefill_mod,
        )
        decode_only_state = Sm90Mxfp4XdecLayerState(
            w13_packed=w1_p,
            gs13=gs1,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=expert_cap,
            max_chunk_m=max_chunk_m,
            top_k=K,
            decode_mod=decode_mod,
        )
        ws_before = mod._get_prefill_workspace(
            device=device,
            prefill_mod=prefill_mod,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=expert_cap,
            top_k=K,
            num_global_experts=state.num_global_experts,
        )
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        key = (dev_idx, H, I, expert_cap, K, state.num_global_experts)
        ws_ptrs_before = tuple(
            t.data_ptr() for t in ws_before if isinstance(t, torch.Tensor)
        )

        # M > _PREFILL_MAX_M (8192 + 128 = 8320): must chunk without reallocating
        # or replacing the cached prefill workspace, and match decode numerically.
        M = mod._PREFILL_MAX_M + 128
        x = torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.2
        ids = torch.rand(M, E, device=device).topk(K, dim=-1).indices.to(torch.int32)
        tw = torch.softmax(torch.randn(M, K, device=device, dtype=torch.float32), -1)
        out = run_sm90_mxfp4_xdec_moe(
            state=state, hidden_states=x, topk_ids=ids, topk_weights=tw
        )
        ref_dec = run_sm90_mxfp4_xdec_moe(
            state=decode_only_state, hidden_states=x, topk_ids=ids, topk_weights=tw
        )
        cos = torch.nn.functional.cosine_similarity(
            out.float().flatten(), ref_dec.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.9999, f"chunked prefill M={M}: cos={cos}")
        self.assertIs(mod._PREFILL_WS_CACHE[key], ws_before)
        ws_ptrs_after = tuple(
            t.data_ptr()
            for t in mod._PREFILL_WS_CACHE[key]
            if isinstance(t, torch.Tensor)
        )
        self.assertEqual(ws_ptrs_before, ws_ptrs_after)

        # Under CUDA graph capture with M >= prefill_min_m (2048 >= 1025), 2-CTA
        # prefill must be bypassed cleanly into decode without touching prefill workspace.
        M_cg = 2048
        self.assertGreaterEqual(M_cg, state.prefill_min_m)
        with (
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
            patch.object(
                mod,
                "_get_prefill_workspace",
                side_effect=AssertionError("must bypass prefill under CG capture"),
            ),
        ):
            out_cg = run_sm90_mxfp4_xdec_moe(
                state=state,
                hidden_states=x[:M_cg],
                topk_ids=ids[:M_cg],
                topk_weights=tw[:M_cg],
            )
        cos_cg = torch.nn.functional.cosine_similarity(
            out_cg.float().flatten(), ref_dec[:M_cg].float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_cg, 0.99999, f"cg bypass M={M_cg}: cos={cos_cg}")


if __name__ == "__main__":
    unittest.main()
