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
"""Unit tests for static zero-redundancy L2P permutation in Nemotron Shortcut routing."""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.moe.nemotron_shortcut_routing import (
    nemotron_shortcut_sigmoid_topk_triton,
    unpack_sp_routed_triton,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestNemotronShortcutL2PRouting(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda:0")

    def test_sigmoid_topk_l2p_cuda_and_triton(self):
        """Verify identity L2P == None, random permutation L2P == reference, and padded-row safety."""
        dev = self.device
        torch.manual_seed(123)
        # Test E=512, K=12 (SM90 CUDA path) AND E=256, K=8 (Triton path)
        for num_experts, topk in [(512, 12), (256, 8)]:
            m = 64
            logits = torch.randn((m, num_experts), dtype=torch.float32, device=dev)
            bias = torch.randn((num_experts,), dtype=torch.float32, device=dev) * 0.2
            ep_local = num_experts // 4
            ep_start, ep_end = ep_local, 2 * ep_local
            non_padded = torch.tensor([48], dtype=torch.int32, device=dev)

            ident = torch.arange(num_experts, dtype=torch.int32, device=dev)
            perm = torch.randperm(num_experts, dtype=torch.int32, device=dev)

            # 1. Identity L2P must be bitwise identical to L2P=None
            w_base, i_base = nemotron_shortcut_sigmoid_topk_triton(
                gating_output=logits,
                topk=topk,
                renormalize=True,
                bias=bias,
                bias_space="score",
                routed_scaling_factor=2.5,
                ep_start=ep_start,
                ep_end=ep_end,
                num_token_non_padded=non_padded,
                logical_to_physical=None,
            )
            w_id, i_id = nemotron_shortcut_sigmoid_topk_triton(
                gating_output=logits,
                topk=topk,
                renormalize=True,
                bias=bias,
                bias_space="score",
                routed_scaling_factor=2.5,
                ep_start=ep_start,
                ep_end=ep_end,
                num_token_non_padded=non_padded,
                logical_to_physical=ident,
            )
            self.assertTrue(torch.equal(w_base, w_id))
            self.assertTrue(torch.equal(i_base, i_id))

            # 2. Random permutation L2P must match global logical -> perm -> EP-local
            w_log, i_log = nemotron_shortcut_sigmoid_topk_triton(
                gating_output=logits,
                topk=topk,
                renormalize=True,
                bias=bias,
                bias_space="score",
                routed_scaling_factor=2.5,
                ep_start=0,
                ep_end=-1,
                num_token_non_padded=None,
                logical_to_physical=None,
            )
            w_perm, i_perm = nemotron_shortcut_sigmoid_topk_triton(
                gating_output=logits,
                topk=topk,
                renormalize=True,
                bias=bias,
                bias_space="score",
                routed_scaling_factor=2.5,
                ep_start=ep_start,
                ep_end=ep_end,
                num_token_non_padded=non_padded,
                logical_to_physical=perm,
            )
            ref_phys = perm[i_log.long()]
            ref_loc = torch.where(
                (ref_phys >= ep_start) & (ref_phys < ep_end),
                ref_phys - ep_start,
                -1,
            )
            ref_loc[48:] = -1
            self.assertTrue(torch.equal(w_log, w_perm))
            self.assertTrue(torch.equal(ref_loc, i_perm))

    def test_unpack_sp_routed_l2p_and_negative_id_guard(self):
        """Verify unpack_sp_routed_triton applies L2P before EP-local masking and guards negative ids."""
        dev = self.device
        torch.manual_seed(456)
        m, lat_dim, topk, num_experts = 64, 1536, 12, 512
        latent_in = torch.randn((m, lat_dim), dtype=torch.bfloat16, device=dev)
        weights_in = torch.rand((m, topk), dtype=torch.float32, device=dev)
        ids_in = torch.randint(0, num_experts, (m, topk), dtype=torch.int32, device=dev)
        # Inject pre-masked -1 entries to verify OOB guard!
        ids_in[0, 0] = -1
        ids_in[5, 7] = -1
        packed = torch.cat(
            [
                latent_in,
                weights_in.view(torch.bfloat16),
                ids_in.view(torch.bfloat16),
            ],
            dim=-1,
        ).contiguous()
        non_padded = torch.tensor([50], dtype=torch.int32, device=dev)
        perm = torch.randperm(num_experts, dtype=torch.int32, device=dev)
        ep_start, ep_num_local = 128, 128

        lat_out, w_out, i_out = unpack_sp_routed_triton(
            packed,
            lat_dim=lat_dim,
            topk=topk,
            ep_start=ep_start,
            ep_num_local=ep_num_local,
            map_ep_local=True,
            num_token_non_padded=non_padded,
            logical_to_physical=perm,
        )
        valid = ids_in >= 0
        ref_phys = torch.where(valid, perm[torch.where(valid, ids_in, 0).long()], -1)
        ref_loc = torch.where(
            (ref_phys >= ep_start) & (ref_phys < ep_start + ep_num_local),
            ref_phys - ep_start,
            -1,
        )
        ref_loc[50:] = -1
        ref_w = weights_in.clone()
        ref_w[50:] = 0.0
        ref_lat = latent_in.clone()
        ref_lat[50:] = 0.0
        self.assertTrue(torch.equal(lat_out, ref_lat))
        self.assertTrue(torch.equal(w_out, ref_w))
        self.assertTrue(torch.equal(i_out, ref_loc))


if __name__ == "__main__":
    unittest.main()
