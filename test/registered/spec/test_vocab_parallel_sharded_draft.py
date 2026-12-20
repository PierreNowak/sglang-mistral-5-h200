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
"""Unit tests for vocab-parallel sharded draft proposal and packed-shard verify."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import torch

from sglang.srt.speculative import vocab_parallel_spec_sampling as vp
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@dataclass
class _FakeVocabShard:
    start: int
    valid: int
    vocab_size: int


class _SingleRankTPGroup:
    """TP=1 group used to exercise sharded_sample_draft_proposal end-to-end."""

    def __init__(self):
        self.world_size = 1
        self.rank_in_group = 0
        self.cpu_group = None
        self.device_group = None

    def all_gather_into_tensor(self, out: torch.Tensor, inp: torch.Tensor) -> None:
        out.copy_(inp)


def _emulate_tp_draft_step(
    full_logits: torch.Tensor,
    *,
    v_real: int,
    tp: int,
    temps: torch.Tensor,
    top_ks: torch.Tensor,
    seeds: torch.Tensor,
    step_counter: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_step: int,
    packed_by_rank: list[torch.Tensor],
    tokens_by_rank: list[torch.Tensor],
    topkp_by_rank: list[torch.Tensor],
    has_seeds: bool = True,
) -> None:
    bs = full_logits.shape[0]
    dev = full_logits.device
    v_pad = (v_real + tp - 1) // tp
    c = vp.choose_chunks(bs, 132, max_c=16)
    chunk_span = vp.triton.cdiv(v_pad, c)
    loc_outs = []
    for r in range(tp):
        v_start = r * v_pad
        v_valid = max(0, min(v_pad, v_real - v_start))
        shard = full_logits[:, v_start : v_start + v_valid].contiguous()
        loc = torch.empty((bs, c, 8), dtype=torch.float32, device=dev)
        vp._sharded_draft_sample_chunk_kernel[(bs, c)](
            shard,
            shard.stride(0),
            temps,
            top_ks,
            seeds,
            step_counter,
            seq_lens,
            loc,
            packed_by_rank[r],
            packed_by_rank[r].stride(0),
            v_valid,
            v_pad,
            v_start,
            v_real,
            draft_step,
            C=c,
            CHUNK_SPAN=chunk_span,
            BLOCK=2048,
            TAG_DRAFT_VAL=vp.TAG_DRAFT,
            HAS_SEEDS=has_seeds,
            WRITE_PACKED=True,
            num_warps=8,
        )
        loc_outs.append(loc)
    gathered = torch.stack(loc_outs, dim=0)
    for r in range(tp):
        vp._sharded_draft_merge_kernel[(bs,)](
            gathered,
            gathered.stride(0),
            gathered.stride(1),
            temps,
            top_ks,
            tokens_by_rank[r],
            topkp_by_rank[r],
            packed_by_rank[r][:, v_pad : v_pad + vp.PACKED_DRAFT_STATS_COLS],
            packed_by_rank[r][:, v_pad : v_pad + vp.PACKED_DRAFT_STATS_COLS].stride(0),
            TP=tp,
            C=c,
            WRITE_TOPK_P=True,
            WRITE_INV_T=True,
            num_warps=1,
        )


class TestVocabParallelShardedDraft(CustomTestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required")
        self.device = torch.device("cuda:0")

    def test_packed_draft_and_verify_divisible_and_padded(self):
        """Verify exact stats, materialize_full_draft_probs, greedy exactness,
        and bitwise-identical packed vs full-probs verify for V=262144 and padded V=261143."""
        dev = self.device
        for v_real, tp in [(262144, 4), (261143, 4)]:
            v_pad = (v_real + tp - 1) // tp
            bs, k = 16, 4
            torch.manual_seed(42 + v_real)
            full_draft_logits = (
                torch.randn((bs, k - 1, v_real), dtype=torch.float32, device=dev) * 2.5
            )
            bonus = torch.randn((bs, 1, v_real), dtype=torch.float32, device=dev) * 2.5
            full_target_bf16 = (
                torch.cat(
                    [
                        full_draft_logits + torch.randn_like(full_draft_logits) * 0.4,
                        bonus,
                    ],
                    dim=1,
                )
                .view(bs * k, v_real)
                .to(torch.bfloat16)
            )

            temps = torch.tensor(
                [0.0, 1.0, 1.0, 0.7, 1.3, 1.0, 0.8, 1.0] * 2,
                dtype=torch.float32,
                device=dev,
            )
            top_ks = torch.tensor(
                [-1, 1, -1, -1, -1, 1, -1, -1] * 2, dtype=torch.int32, device=dev
            )
            min_ps = torch.tensor(
                [0.0, 0.0, 0.005, 0.01, 0.005, 0.0, 0.05, 0.0] * 2,
                dtype=torch.float32,
                device=dev,
            )
            seeds = torch.arange(1000, 1000 + bs, dtype=torch.int64, device=dev)
            seq_lens = torch.full((bs,), 512, dtype=torch.int32, device=dev)
            req_ids = torch.arange(bs, dtype=torch.int32, device=dev)

            packed_by_rank = [
                torch.empty(
                    (bs, k - 1, v_pad + vp.PACKED_DRAFT_STATS_COLS),
                    dtype=torch.float32,
                    device=dev,
                )
                for _ in range(tp)
            ]
            tokens_by_rank = [
                torch.empty((k - 1, bs), dtype=torch.int64, device=dev)
                for _ in range(tp)
            ]
            topkp_by_rank = [
                torch.empty((k - 1, bs), dtype=torch.float32, device=dev)
                for _ in range(tp)
            ]
            step_ctr = torch.tensor([7], dtype=torch.int64, device=dev)

            for s in range(k - 1):
                _emulate_tp_draft_step(
                    full_draft_logits[:, s],
                    v_real=v_real,
                    tp=tp,
                    temps=temps,
                    top_ks=top_ks,
                    seeds=seeds,
                    step_counter=step_ctr,
                    seq_lens=seq_lens,
                    draft_step=s,
                    packed_by_rank=[p[:, s] for p in packed_by_rank],
                    tokens_by_rank=[t[s] for t in tokens_by_rank],
                    topkp_by_rank=[p[s] for p in topkp_by_rank],
                )
                step_ctr.add_(1)
                for r in range(1, tp):
                    self.assertTrue(
                        torch.equal(tokens_by_rank[0][s], tokens_by_rank[r][s])
                    )
                    self.assertTrue(
                        torch.allclose(topkp_by_rank[0][s], topkp_by_rank[r][s], atol=0)
                    )

            # Check greedy rows (temp==0 or top_k==1) match exact argmax
            is_greedy = (temps <= 1e-6) | (top_ks == 1)
            for s in range(k - 1):
                ref_argmax = full_draft_logits[:, s].argmax(dim=-1)
                self.assertTrue(
                    torch.equal(tokens_by_rank[0][s][is_greedy], ref_argmax[is_greedy])
                )

            # Check materialize_full_draft_probs accuracy vs torch.softmax
            class _GatherEmu:
                world_size = tp

                def all_gather_into_tensor(self, out, inp):
                    stacked = torch.stack(
                        [p[:, :, :v_pad].contiguous() for p in packed_by_rank], dim=0
                    )
                    out.copy_(stacked.view_as(out))

            mat_probs = vp.materialize_full_draft_probs(
                packed_draft_q=packed_by_rank[0],
                tp_group=_GatherEmu(),
                v_pad=v_pad,
                v_real=v_real,
            )
            eff_t = torch.where(is_greedy, torch.ones_like(temps), temps)
            ref_probs = torch.softmax(full_draft_logits / eff_t[:, None, None], dim=-1)
            max_diff = (mat_probs - ref_probs).abs().max().item()
            self.assertLess(max_diff, 1e-5, f"V={v_real} max_diff={max_diff}")

            # Verify packed-shard verify (DRAFT_IS_PROBS=False) matches full-probs
            # verify (DRAFT_IS_PROBS=True) BITWISE IDENTICALLY across all rows!
            candidates = torch.cat(
                [
                    torch.full((bs, 1), 17, dtype=torch.int64, device=dev),
                    tokens_by_rank[0].t().contiguous(),
                ],
                dim=1,
            )
            retrieve_index = torch.arange(bs * k, dtype=torch.int32, device=dev).view(
                bs, k
            )
            c1 = vp.choose_chunks(bs * k, 132, max_c=8)
            c2 = vp._choose_chunks_aligned4(bs * (k - 1), 132, max_c=8)
            c3 = vp.choose_chunks(bs, 132, max_c=16)

            def _run_verify(draft_is_probs: bool):
                verify_step = torch.tensor([11], dtype=torch.int64, device=dev)
                r1_list, r2_list, r3_list = [], [], []
                for r in range(tp):
                    v_start = r * v_pad
                    v_valid = max(0, min(v_pad, v_real - v_start))
                    t_shard = full_target_bf16[
                        :, v_start : v_start + v_valid
                    ].contiguous()
                    r1 = torch.empty((bs * k, c1, 4), dtype=torch.float32, device=dev)
                    vp._verify_r1_chunk_kernel[(bs * k, c1)](
                        t_shard,
                        t_shard.stride(0),
                        candidates[:, 1:],
                        candidates[:, 1:].stride(0),
                        temps,
                        top_ks,
                        r1,
                        v_valid,
                        v_start,
                        v_real,
                        K=k,
                        C1=c1,
                        CHUNK_SPAN=vp.triton.cdiv(v_valid, c1),
                        BLOCK=2048,
                        num_warps=8,
                    )
                    r1_list.append(r1)
                g1 = torch.stack(r1_list, dim=0)
                for r in range(tp):
                    v_start = r * v_pad
                    v_valid = max(0, min(v_pad, v_real - v_start))
                    t_shard = full_target_bf16[
                        :, v_start : v_start + v_valid
                    ].contiguous()
                    r2 = torch.empty(
                        (bs * (k - 1), c2), dtype=torch.float32, device=dev
                    )
                    vp._verify_r2_chunk_kernel[(bs * (k - 1), c2)](
                        t_shard,
                        t_shard.stride(0),
                        g1,
                        g1.stride(0),
                        g1.stride(1),
                        temps,
                        top_ks,
                        min_ps,
                        r2,
                        v_valid,
                        v_start,
                        v_real,
                        K=k,
                        TP=tp,
                        C1=c1,
                        C2=c2,
                        CHUNK_SPAN=vp.triton.cdiv(v_valid, c2),
                        BLOCK=2048,
                        HAS_MIN_P=True,
                        num_warps=8,
                    )
                    r2_list.append(r2)
                g2 = torch.stack(r2_list, dim=0)
                for r in range(tp):
                    v_start = r * v_pad
                    v_valid = max(0, min(v_pad, v_real - v_start))
                    t_shard = full_target_bf16[
                        :, v_start : v_start + v_valid
                    ].contiguous()
                    r3 = torch.empty((bs, c3, 4), dtype=torch.float32, device=dev)
                    ds = (
                        mat_probs if draft_is_probs else packed_by_rank[r][:, :, :v_pad]
                    )
                    qs = (
                        torch.zeros((1,), dtype=torch.float32, device=dev)
                        if draft_is_probs
                        else packed_by_rank[r][:, :, v_pad : v_pad + 4]
                    )
                    vp._verify_r3_chunk_kernel[(bs, c3)](
                        t_shard,
                        t_shard.stride(0),
                        ds,
                        ds.stride(0),
                        ds.stride(1),
                        g1,
                        g1.stride(0),
                        g1.stride(1),
                        g2,
                        g2.stride(0),
                        g2.stride(1),
                        qs,
                        0 if draft_is_probs else qs.stride(0),
                        0 if draft_is_probs else qs.stride(1),
                        candidates[:, 1:],
                        candidates[:, 1:].stride(0),
                        temps,
                        top_ks,
                        min_ps,
                        seeds,
                        verify_step,
                        req_ids,
                        seq_lens,
                        r3,
                        v_valid,
                        v_start,
                        v_real,
                        K=k,
                        TP=tp,
                        C1=c1,
                        C2=c2,
                        C3=c3,
                        CHUNK_SPAN=vp.triton.cdiv(v_valid, c3),
                        BLOCK=2048,
                        TAG_COIN_VAL=vp.TAG_COIN,
                        TAG_RESID_VAL=vp.TAG_RESID,
                        TAG_PF_VAL=vp.TAG_PFALLBACK,
                        HAS_MIN_P=True,
                        HAS_SEEDS=True,
                        DRAFT_IS_PROBS=draft_is_probs,
                        USE_Q_INV_T=(not draft_is_probs),
                        num_warps=8,
                    )
                    r3_list.append(r3)
                g3 = torch.stack(r3_list, dim=0)
                pred = torch.full((bs * k,), -1, dtype=torch.int32, device=dev)
                acc_len = torch.empty((bs,), dtype=torch.int32, device=dev)
                num_corr = torch.empty((bs,), dtype=torch.int32, device=dev)
                acc_idx = torch.full((bs, k), -1, dtype=torch.int32, device=dev)
                ds0 = mat_probs if draft_is_probs else packed_by_rank[0][:, :, :v_pad]
                qs0 = (
                    torch.zeros((1,), dtype=torch.float32, device=dev)
                    if draft_is_probs
                    else packed_by_rank[0][:, :, v_pad : v_pad + 4]
                )
                vp._verify_finalize_kernel[(bs,)](
                    g1,
                    g1.stride(0),
                    g1.stride(1),
                    g2,
                    g2.stride(0),
                    g2.stride(1),
                    g3,
                    g3.stride(0),
                    g3.stride(1),
                    qs0,
                    0 if draft_is_probs else qs0.stride(0),
                    0 if draft_is_probs else qs0.stride(1),
                    ds0,
                    ds0.stride(0),
                    ds0.stride(1),
                    candidates[:, 1:],
                    candidates[:, 1:].stride(0),
                    retrieve_index,
                    retrieve_index.stride(0),
                    temps,
                    top_ks,
                    min_ps,
                    seeds,
                    verify_step,
                    req_ids,
                    seq_lens,
                    pred,
                    acc_len,
                    num_corr,
                    acc_idx,
                    acc_idx.stride(0),
                    v_real,
                    K=k,
                    TP=tp,
                    C1=c1,
                    C2=c2,
                    C3=c3,
                    TAG_COIN_VAL=vp.TAG_COIN,
                    HAS_MIN_P=True,
                    HAS_SEEDS=True,
                    DRAFT_IS_PROBS=draft_is_probs,
                    HAS_RETRIEVE_IDX=True,
                    WRITE_NUM_CORRECT=True,
                    num_warps=1,
                )
                return pred, acc_len, num_corr, acc_idx

            p_full, al_full, nc_full, ai_full = _run_verify(True)
            p_pack, al_pack, nc_pack, ai_pack = _run_verify(False)
            self.assertTrue(torch.equal(al_full, al_pack))
            self.assertTrue(torch.equal(nc_full, nc_pack))
            self.assertTrue(torch.equal(ai_full, ai_pack))
            mask = ai_full >= 0
            self.assertTrue(
                torch.equal(p_full[ai_full[mask].long()], p_pack[ai_pack[mask].long()])
            )

    def test_draft_sampler_empirical_distribution_chi_square(self):
        """Chi-square goodness-of-fit test for sharded_sample_draft_proposal
        against exact softmax(logits / T) for BOTH seeded and unseeded rows."""
        dev = self.device
        v_real = 16
        tp_group = _SingleRankTPGroup()
        vp.init_spec_tiny_gather_workspace(
            tp_group=tp_group, device=dev, num_draft_tokens=4, max_bs=128
        )
        vocab_shard = _FakeVocabShard(start=0, valid=v_real, vocab_size=v_real)
        logits_1 = torch.tensor(
            [
                2.0,
                1.5,
                1.2,
                0.9,
                0.7,
                0.5,
                0.3,
                0.1,
                -0.1,
                -0.3,
                -0.5,
                -0.7,
                -0.9,
                -1.2,
                -1.5,
                -2.0,
            ],
            dtype=torch.float32,
            device=dev,
        )
        temp_val = 1.15
        expected_p = torch.softmax(logits_1 / temp_val, dim=-1).cpu()

        bs = 64
        n_iters = 200  # 12,800 draws per mode
        n_draws = bs * n_iters
        logits_b = logits_1.unsqueeze(0).expand(bs, v_real).contiguous()
        temps = torch.full((bs,), temp_val, dtype=torch.float32, device=dev)
        top_ks = torch.full((bs,), -1, dtype=torch.int32, device=dev)

        for mode, seeds in [
            ("seeded", torch.arange(100, 100 + bs, dtype=torch.int64, device=dev)),
            ("unseeded", torch.full((bs,), -1, dtype=torch.int64, device=dev)),
        ]:
            counts = torch.zeros(v_real, dtype=torch.int64)
            for it in range(n_iters):
                positions = torch.full((bs,), 10 + it, dtype=torch.int32, device=dev)
                _, _, tok = vp.sharded_sample_draft_proposal(
                    shard_logits=logits_b,
                    vocab_shard=vocab_shard,
                    v_pad=v_real,
                    temperatures=temps,
                    top_ks=top_ks,
                    sampling_seeds=seeds,
                    positions=positions,
                    draft_step=it % 3,
                    tp_group=tp_group,
                    num_draft_tokens=4,
                    write_packed=False,
                )
                counts += torch.bincount(tok.view(-1).cpu(), minlength=v_real)
            exp = expected_p * n_draws
            chi2 = float(((counts.float() - exp).pow(2) / exp).sum().item())
            # df = 15: 99.9% upper critical value is 37.70
            self.assertLess(
                chi2,
                37.70,
                f"{mode} chi2={chi2:.2f} too large (counts={counts.tolist()}, exp={[round(x, 1) for x in exp.tolist()]})",
            )

    def test_full_logits_slice_fallback_matches_direct_shard_bitwise(self):
        """Verify slicing full logits into a local shard and invoking
        sharded_sample_draft_proposal produces bitwise identical tokens and q."""
        dev = self.device
        v_real = 1024
        tp_group = _SingleRankTPGroup()
        ws = vp.init_spec_tiny_gather_workspace(
            tp_group=tp_group, device=dev, num_draft_tokens=4, max_bs=64
        )
        vocab_shard = _FakeVocabShard(start=0, valid=v_real, vocab_size=v_real)
        torch.manual_seed(99)
        bs = 8
        full_logits = torch.randn((bs, v_real), dtype=torch.float32, device=dev) * 2.0
        temps = torch.tensor([0.0, 1.0, 0.7, 1.2] * 2, dtype=torch.float32, device=dev)
        top_ks = torch.tensor([-1, 1, -1, -1] * 2, dtype=torch.int32, device=dev)
        seeds = torch.arange(1, bs + 1, dtype=torch.int64, device=dev)
        positions = torch.full((bs,), 42, dtype=torch.int32, device=dev)

        saved_ctr = ws.draft_step_counter.clone()
        q_direct, p_direct, tok_direct = vp.sharded_sample_draft_proposal(
            shard_logits=full_logits,
            vocab_shard=vocab_shard,
            v_pad=v_real,
            temperatures=temps,
            top_ks=top_ks,
            sampling_seeds=seeds,
            positions=positions,
            draft_step=0,
            tp_group=tp_group,
            num_draft_tokens=4,
            write_packed=True,
        )
        ws.draft_step_counter.copy_(saved_ctr)
        sliced = full_logits[:, 0:v_real]
        q_fb, p_fb, tok_fb = vp.sharded_sample_draft_proposal(
            shard_logits=sliced,
            vocab_shard=vocab_shard,
            v_pad=v_real,
            temperatures=temps,
            top_ks=top_ks,
            sampling_seeds=seeds,
            positions=positions,
            draft_step=0,
            tp_group=tp_group,
            num_draft_tokens=4,
            write_packed=True,
        )
        self.assertTrue(torch.equal(tok_direct, tok_fb))
        self.assertTrue(torch.equal(p_direct, p_fb))
        self.assertTrue(torch.equal(q_direct, q_fb))

    def test_sharded_rejection_sampling_applies_default_simulate_acc_len(self):
        """Regression test: SIMULATE_ACC_LEN defaults to -1 (disabled), not 0."""
        from types import SimpleNamespace
        from unittest import mock

        from sglang.srt.speculative import eagle_utils, spec_utils

        fake_spec = SimpleNamespace(
            speculative_use_rejection_sampling=True,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        fake_verify = SimpleNamespace(
            tree_topk=1,
            draft_probs=torch.zeros((1,), device=self.device),
        )
        fake_parallel = SimpleNamespace(tp_group=object())
        with (
            mock.patch.object(eagle_utils, "get_spec", return_value=fake_spec),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=fake_parallel,
            ),
            mock.patch(
                "sglang.srt.speculative.vocab_parallel_spec_sampling."
                "has_spec_tiny_gather_workspace",
                return_value=True,
            ),
            mock.patch.object(
                eagle_utils.envs.SGLANG_MISTRAL5_OPT_SPEC_SAMPLING,
                "get",
                return_value=True,
            ),
        ):
            m5_cfg = SimpleNamespace(model_type="mistral_large_5_text")
            with mock.patch.object(spec_utils, "SIMULATE_ACC_LEN", -1):
                self.assertTrue(
                    eagle_utils._sharded_rejection_sampling_applies(
                        verify_input=fake_verify,
                        watermark=False,
                        simulated_acc_len=None,
                        hf_config=m5_cfg,
                    )
                )
                # Missing hf_config fails closed to avoid leaking onto non-Mistral-5 models.
                self.assertFalse(
                    eagle_utils._sharded_rejection_sampling_applies(
                        verify_input=fake_verify,
                        watermark=False,
                        simulated_acc_len=None,
                        hf_config=None,
                    )
                )
            with mock.patch.object(spec_utils, "SIMULATE_ACC_LEN", 2.0):
                self.assertFalse(
                    eagle_utils._sharded_rejection_sampling_applies(
                        verify_input=fake_verify,
                        watermark=False,
                        simulated_acc_len=None,
                        hf_config=m5_cfg,
                    )
                )


if __name__ == "__main__":
    unittest.main()
