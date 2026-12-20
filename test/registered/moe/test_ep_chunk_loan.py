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
"""Unit tests for dynamic one-sided NVLink EP chunk loan kernels and manager guards."""

from __future__ import annotations

import types
import unittest

import torch
import triton

from sglang.kernels.ops.moe.ep_chunk_loan_kernels import (
    _hist_global_phys_ids_kernel,
    _plan_ep_chunk_loan_kernel,
    _remap_ep_loan_kernel,
)
from sglang.srt.layers.moe.ep_chunk_loan import EpChunkLoanManager
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _run_planner_and_remap(
    global_ids: torch.Tensor,
    *,
    ep_size: int = 4,
    e_local: int = 128,
    max_l: int = 4,
    slot_budget: int = 10240 * 12,
    min_save_ms: float = 0.35,
):
    M, topk = global_ids.shape
    num_experts = ep_size * e_local
    dev = global_ids.device
    hist = torch.zeros((num_experts,), dtype=torch.int32, device=dev)
    n_elems = global_ids.numel()
    _hist_global_phys_ids_kernel[(triton.cdiv(n_elems, 1024),)](
        global_ids, hist, n_elems, NUM_EXPERTS=num_experts, BLOCK=1024, num_warps=4
    )
    plan = torch.zeros((max_l + 1, 4), dtype=torch.int32, device=dev)
    _plan_ep_chunk_loan_kernel[(1,)](
        hist,
        plan,
        EP_SIZE=ep_size,
        E_LOCAL=e_local,
        NUM_EXPERTS=num_experts,
        MAX_L=max_l,
        SLOT_BUDGET=slot_budget,
        WAVE_FIXED_MS=1.45,
        ROUTE_US_PER_K=56.0,
        LOAN_FIXED_MS=0.25,
        LOAN_US_PER_K=63.0,
        MIN_SAVE_MS=min_save_ms,
        num_warps=4,
    )
    locals_per_rank = []
    loans_per_rank = []
    for r in range(ep_size):
        loc = torch.empty_like(global_ids)
        ln = torch.empty_like(global_ids)
        _remap_ep_loan_kernel[(triton.cdiv(M, 64),)](
            global_ids,
            plan,
            loc,
            ln,
            M,
            MY_RANK=r,
            EP_START=r * e_local,
            E_LOCAL=e_local,
            TOPK=topk,
            MAX_L=max_l,
            BLOCK_T=64,
            num_warps=4,
        )
        locals_per_rank.append(loc)
        loans_per_rank.append(ln)
    return hist, plan, locals_per_rank, loans_per_rank


class TestEpChunkLoanKernels(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda:0")

    def test_balanced_chunk_issues_zero_loans(self):
        dev = self.device
        M, topk, ep_size, e_local = 32768, 12, 4, 128
        idx = torch.arange(M * topk, dtype=torch.int32, device=dev) % (
            ep_size * e_local
        )
        global_ids = idx.view(M, topk).contiguous()
        hist, plan, _locals_r, loans_r = _run_planner_and_remap(
            global_ids, ep_size=ep_size, e_local=e_local, max_l=4
        )
        self.assertEqual(int(plan[0, 0].item()), 0)
        self.assertEqual(int(hist.sum().item()), M * topk)
        for r in range(ep_size):
            self.assertTrue((loans_r[r] == -1).all().item())

    def test_skewed_chunk_exact_route_conservation_and_padded_rows(self):
        dev = self.device
        M, topk, ep_size, e_local, max_l = 32768, 12, 4, 128, 4
        gen = torch.Generator(device=dev).manual_seed(42)
        global_ids = torch.randint(
            0,
            ep_size * e_local,
            (M, topk),
            dtype=torch.int32,
            device=dev,
            generator=gen,
        )
        # Force 4 hot experts on rank 0 across contiguous token ranges + trailing pad rows.
        global_ids[:20000, 0] = 3
        global_ids[5000:25000, 1] = 17
        global_ids[10000:28000, 2] = 42
        global_ids[:18000, 3] = 99
        global_ids[30000:, :] = -1

        _hist, plan, locals_r, loans_r = _run_planner_and_remap(
            global_ids, ep_size=ep_size, e_local=e_local, max_l=max_l
        )
        n_loans = int(plan[0, 0].item())
        self.assertGreater(n_loans, 0)
        self.assertLessEqual(n_loans, max_l)

        exec_count = torch.zeros_like(global_ids)
        reconstructed_global = torch.full_like(global_ids, -1)
        plan_cpu = plan.cpu().tolist()
        for r in range(ep_size):
            loc_valid = locals_r[r] >= 0
            loan_valid = loans_r[r] >= 0
            self.assertFalse((loc_valid & loan_valid).any().item())
            exec_count += loc_valid.to(torch.int32) + loan_valid.to(torch.int32)
            reconstructed_global = torch.where(
                loc_valid, locals_r[r] + r * e_local, reconstructed_global
            )
            dst_slot_to_eid = {}
            dst_slot = 0
            for s in range(n_loans):
                _src_r, dst_r, eid, _frac_k = plan_cpu[s + 1]
                if dst_r == r:
                    dst_slot_to_eid[dst_slot] = eid
                    dst_slot += 1
            for slot_idx, eid in dst_slot_to_eid.items():
                reconstructed_global = torch.where(
                    loans_r[r] == slot_idx, eid, reconstructed_global
                )

        expected_count = (global_ids >= 0).to(torch.int32)
        self.assertTrue(torch.equal(exec_count, expected_count))
        self.assertTrue(torch.equal(reconstructed_global, global_ids))
        self.assertTrue((exec_count[30000:] == 0).all().item())

        for s in range(n_loans):
            _src_r, dst_r, eid, frac_k = plan_cpu[s + 1]
            tot_e = int((global_ids == eid).sum().item())
            dst_slot = sum(1 for j in range(s) if plan_cpu[j + 1][1] == dst_r)
            moved_e = int((loans_r[dst_r] == dst_slot).sum().item())
            self.assertAlmostEqual(moved_e / tot_e, frac_k / 64.0, delta=0.02)

    def test_manager_registration_and_static_eligibility_guards(self):
        fake_group = types.SimpleNamespace(
            world_size=4, rank_in_group=0, ranks=[0, 1, 2, 3]
        )
        mgr = EpChunkLoanManager(
            ep_group=fake_group,
            device=self.device,
            hidden_size=1536,
            intermediate_size=7168,
            num_local_experts=128,
            num_global_experts=512,
            top_k=12,
            max_l=4,
        )
        mgr.register_layer(0, object())
        with self.assertRaises(RuntimeError):
            mgr.register_layer(0, object())
        mgr._finalized = True
        with self.assertRaises(RuntimeError):
            mgr.register_layer(1, object())
        self.assertFalse(mgr.is_layer_registered(0))

        # Non-power-of-two expert count and top_k > 16 must fail static eligibility.
        bad_e = EpChunkLoanManager(
            ep_group=fake_group,
            device=self.device,
            hidden_size=1536,
            intermediate_size=7168,
            num_local_experts=96,
            num_global_experts=384,
            top_k=12,
            max_l=4,
        )
        ok, reason = bad_e._check_static_eligibility()
        self.assertFalse(ok)
        self.assertIn("non_pow2", reason)

        bad_k = EpChunkLoanManager(
            ep_group=fake_group,
            device=self.device,
            hidden_size=1536,
            intermediate_size=7168,
            num_local_experts=128,
            num_global_experts=512,
            top_k=24,
            max_l=4,
        )
        ok, reason = bad_k._check_static_eligibility()
        self.assertFalse(ok)
        self.assertIn("unsupported_topk", reason)
        mgr.close()

    def test_borrowed_loan_state_moe_numerical_parity(self):
        """Verify 4-slot loan state reusing 128-expert expert_cap & prefill_mod matches full MoE."""
        if torch.cuda.get_device_capability(self.device) != (9, 0):
            self.skipTest("SM90 required for sm90_mxfp4_w4a16_moe")
        from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
            Sm90Mxfp4XdecLayerState,
            _load_decode_module,
            _load_prefill_module,
            pack_mxfp4_weights,
            run_sm90_mxfp4_xdec_moe,
            select_expert_cap,
        )

        dev = self.device
        E_local, H, I, topk, max_l, M = 128, 768, 2048, 12, 4, 8192
        cap, max_cm = select_expert_cap(E_local)
        dmod = _load_decode_module(H, I, cap)
        pmod = _load_prefill_module(H, I, cap)

        gen = torch.Generator(device=dev).manual_seed(11)
        w13_q = torch.randint(
            0, 256, (E_local, I, H // 2), dtype=torch.uint8, device=dev, generator=gen
        )
        s13 = torch.full((E_local, I, H // 32), 124, dtype=torch.uint8, device=dev)
        w2_q = torch.randint(
            0, 256, (E_local, H, I // 2), dtype=torch.uint8, device=dev, generator=gen
        )
        s2 = torch.full((E_local, H, I // 32), 124, dtype=torch.uint8, device=dev)
        w13_p, gs13 = pack_mxfp4_weights(
            weight_u8=w13_q, scale_u8=s13, permute_g1_slab=True
        )
        w2_p, gs2 = pack_mxfp4_weights(weight_u8=w2_q, scale_u8=s2)

        full_st = Sm90Mxfp4XdecLayerState(
            w13_packed=w13_p,
            gs13=gs13,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=E_local,
            num_global_experts=512,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=cap,
            max_chunk_m=max_cm,
            top_k=topk,
            decode_mod=dmod,
            prefill_mod=pmod,
        )
        # Build 4-slot loan state reusing the 128-expert expert_cap & prefill_mod.
        loaned_eids = [3, 17, 42, 99]
        loan_st = Sm90Mxfp4XdecLayerState(
            w13_packed=w13_p[loaned_eids].contiguous(),
            gs13=gs13[loaned_eids].contiguous(),
            w2_packed=w2_p[loaned_eids].contiguous(),
            gs2=gs2[loaned_eids].contiguous(),
            num_local_experts=max_l,
            num_global_experts=512,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=full_st.expert_cap,
            max_chunk_m=full_st.max_chunk_m,
            top_k=topk,
            decode_mod=full_st.decode_mod,
            prefill_mod=full_st.prefill_mod,
        )

        x = torch.randn((M, H), dtype=torch.bfloat16, device=dev, generator=gen) * 0.5
        all_ids = torch.randint(
            0, E_local, (M, topk), dtype=torch.int32, device=dev, generator=gen
        )
        # Force hot routes onto the 4 loaned experts + trailing padded rows.
        all_ids[:4000, 0] = loaned_eids[0]
        all_ids[1000:5000, 1] = loaned_eids[1]
        all_ids[2000:6000, 2] = loaned_eids[2]
        all_ids[:3000, 3] = loaned_eids[3]
        all_ids[7600:, :] = -1
        wts = torch.full((M, topk), 1.0 / topk, dtype=torch.float32, device=dev)

        # Split half of each hot expert's routes into loan_ids [0..3] and mask from local_ids.
        local_ids = all_ids.clone()
        loan_ids = torch.full_like(all_ids, -1)
        even_rows = (torch.arange(M, device=dev) % 2 == 0)[:, None]
        for slot, eid in enumerate(loaned_eids):
            hit = (all_ids == eid) & even_rows
            local_ids = torch.where(hit, -1, local_ids)
            loan_ids = torch.where(hit, slot, loan_ids)

        ref_out = run_sm90_mxfp4_xdec_moe(
            state=full_st, hidden_states=x, topk_ids=all_ids, topk_weights=wts
        )
        main_out = run_sm90_mxfp4_xdec_moe(
            state=full_st, hidden_states=x, topk_ids=local_ids, topk_weights=wts
        )
        loan_out = run_sm90_mxfp4_xdec_moe(
            state=loan_st, hidden_states=x, topk_ids=loan_ids, topk_weights=wts
        )
        combined = main_out + loan_out
        torch.cuda.synchronize(dev)

        cos = torch.nn.functional.cosine_similarity(
            combined.float().flatten(), ref_out.float().flatten(), dim=0
        ).item()
        rel_l2 = (
            (combined.float() - ref_out.float()).norm()
            / (ref_out.float().norm() + 1e-8)
        ).item()
        self.assertGreater(cos, 0.9999)
        self.assertLess(rel_l2, 5e-3)
        self.assertTrue((combined[7600:] == 0).all().item())


if __name__ == "__main__":
    unittest.main()
