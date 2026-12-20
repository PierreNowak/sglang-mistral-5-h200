# SPDX-License-Identifier: Apache-2.0
"""Unit tests for portable CUDA FP8 Sparse-MQA K=4 union verify kernel and
segmented bit-plane deduplication (`sparse_mqa_fp8_union_verify.cuh` and
`sparse_mqa_union_bitplane.cuh`)."""

import math
import unittest

import torch

from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
    _jit_sparse_mqa_fp8_union_verify,
    _jit_sparse_mqa_union_bitplane,
    build_sparse_mqa_inv_page,
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fp8_union_verify_fwd,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="stage-b", runner_config="1-gpu-large")

HEAD_DIM = 256
PAGE_SIZE = 64
K_TOK = 4


def _dequant_kv_fp64(kv_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize [N, 1, 528] fp8_ds_mla rows to FP64 (K, V) of shape [N, 256]."""
    fp8 = kv_u8[:, 0, :512].view(torch.float8_e4m3fn).to(torch.float64)
    scales = kv_u8[:, 0, 512:528].contiguous().view(torch.float32).to(torch.float64)
    k0 = fp8[:, 0:128] * scales[:, 0:1]
    k1 = fp8[:, 128:256] * scales[:, 1:2]
    v0 = fp8[:, 256:384] * scales[:, 2:3]
    v1 = fp8[:, 384:512] * scales[:, 3:4]
    return torch.cat([k0, k1], dim=-1), torch.cat([v0, v1], dim=-1)


def _fp64_reference(
    q: torch.Tensor,
    kv_u8: torch.Tensor,
    slots: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact FP64 reference matching Triton sparse MQA semantics."""
    s_q, h_q, d = q.shape
    dev = q.device
    out_ref = torch.zeros((s_q, h_q, d), dtype=torch.bfloat16, device=dev)
    max_ref = torch.full((s_q, h_q), float("-inf"), dtype=torch.float32, device=dev)
    lse_ref = torch.full((s_q, h_q), float("inf"), dtype=torch.float32, device=dev)

    for row in range(s_q):
        k_lim = (
            int(topk_length[row].item()) if topk_length is not None else slots.shape[1]
        )
        row_slots = slots[row, :k_lim]
        valid = row_slots[(row_slots >= PAGE_SIZE) & (row_slots < kv_u8.shape[0])]
        # Deduplicate while preserving unique slots (same as bitplane union)
        if valid.numel() == 0:
            continue
        valid = torch.unique(valid)
        k_f64, v_f64 = _dequant_kv_fp64(kv_u8[valid])
        q_f64 = q[row].to(torch.float64)  # [H, 256]
        logits = (q_f64 @ k_f64.T) * float(sm_scale)  # [H, U]
        m = logits.max(dim=-1).values
        probs = torch.exp(logits - m.unsqueeze(-1))
        denom = probs.sum(dim=-1)
        out_f64 = (probs @ v_f64) / denom.unsqueeze(-1)
        out_ref[row] = out_f64.to(torch.bfloat16)
        max_ref[row] = m.to(torch.float32)
        lse_ref[row] = (m + torch.log(denom)).to(torch.float32)
    return out_ref, max_ref, lse_ref


def _make_fp8_kv(
    num_slots: int,
    device: torch.device,
    *,
    scale_mode: str = "ue8m0",
    exp_range: tuple[int, int] = (-8, 3),
    seed: int = 0,
) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    kv = torch.empty((num_slots, 1, 528), dtype=torch.uint8, device=device)
    vals = torch.randn((num_slots, 512), generator=g, device=device) * 0.5
    kv[:, 0, :512] = vals.to(torch.float8_e4m3fn).view(torch.uint8)
    if scale_mode == "ue8m0":
        exps = torch.randint(
            exp_range[0], exp_range[1], (num_slots, 4), generator=g, device=device
        )
        scales = (2.0 ** exps.float()).to(torch.float32)
    else:
        scales = torch.full((num_slots, 4), 0.1, dtype=torch.float32, device=device)
    kv[:, 0, 512:528] = scales.view(torch.uint8)
    return kv


def _build_verify_inputs(
    bs: int,
    h_q: int,
    kv_len: int,
    topk: int,
    target_u: int,
    device: torch.device,
    *,
    scale_mode: str = "ue8m0",
    exp_range: tuple[int, int] = (-8, 3),
    q_scale: float = 0.2,
    seed: int = 42,
):
    g = torch.Generator(device=device).manual_seed(seed)
    s_q = bs * K_TOK
    kv_pages = max(1, (kv_len + PAGE_SIZE - 1) // PAGE_SIZE)
    max_slots = (bs * kv_pages + 4) * PAGE_SIZE
    kv = _make_fp8_kv(
        max_slots, device, scale_mode=scale_mode, exp_range=exp_range, seed=seed
    )

    page_table = torch.arange(
        1, bs * kv_pages + 1, dtype=torch.int32, device=device
    ).view(bs, kv_pages)
    seq_lens = torch.full((bs,), kv_len, dtype=torch.int32, device=device)
    inv_page = torch.full(
        ((max_slots // PAGE_SIZE) + 4,), -1, dtype=torch.int32, device=device
    )
    build_sparse_mqa_inv_page(page_table, seq_lens, inv_page)

    slots = torch.full((s_q, topk), -1, dtype=torch.int32, device=device)
    if target_u > 0 and kv_len > 0:
        eff_u = min(target_u, kv_len, 4 * topk)
        # Distribute eff_u unique positions across the 4 verify tokens.
        eff_k = min(topk, eff_u)
        n_extra = min(eff_k, (eff_u - eff_k + 2) // 3) if eff_u > eff_k else 0
        n_common = eff_k - n_extra
        perm = torch.randperm(kv_len, generator=g, device=device, dtype=torch.int32)
        for b in range(bs):
            off = (b * kv_pages + 1) * PAGE_SIZE
            common = perm[:n_common] + off
            cursor = n_common
            for k in range(K_TOK):
                take = min(n_extra, eff_u - cursor)
                if take > 0:
                    extra = perm[cursor : cursor + take] + off
                    cursor += take
                    row_pos = torch.cat([common, extra])
                else:
                    row_pos = common
                slots[b * K_TOK + k, : row_pos.numel()] = row_pos
                if cursor >= eff_u and k < K_TOK - 1:
                    # Pad remaining tokens with valid entries from perm[:eff_u]
                    rem = eff_k - row_pos.numel()
                    if rem > 0:
                        slots[b * K_TOK + k, row_pos.numel() : eff_k] = perm[:rem] + off

    q = (
        torch.randn((s_q, h_q, HEAD_DIM), generator=g, device=device).to(torch.bfloat16)
        * q_scale
    )
    return q, kv, slots, inv_page, page_table, seq_lens


class TestSparseMQAUnionVerifyCuda(CustomTestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp8_e4m3fn_dequant_exhaustive_bit_exact(self):
        """All 254 non-NaN FP8 e4m3fn codes (incl. subnormals) x scales 2^-30..2^6."""
        dev = torch.device("cuda")
        codes = torch.arange(256, dtype=torch.uint8, device=dev)
        exps = torch.arange(-30, 7, dtype=torch.float32, device=dev)
        scales = 2.0**exps
        out_u16 = torch.empty((scales.numel(), 256), dtype=torch.uint16, device=dev)

        _jit_sparse_mqa_fp8_union_verify().run_deq_fp8_test(codes, scales, out_u16)
        torch.cuda.synchronize()

        # Reference in FP64 -> BF16
        fp8_vals = codes.view(torch.float8_e4m3fn).to(torch.float64)
        ref_bf16 = (scales.to(torch.float64)[:, None] * fp8_vals[None, :]).to(
            torch.bfloat16
        )
        ref_i16 = ref_bf16.view(torch.int16)
        got_i16 = out_u16.view(torch.int16)

        # Exclude 0x7F (+NaN) and 0xFF (-NaN)
        valid_mask = (codes != 0x7F) & (codes != 0xFF)
        mismatches = (got_i16[:, valid_mask] != ref_i16[:, valid_mask]).sum().item()
        self.assertEqual(
            mismatches, 0, "Bitwise mismatch in FP8 e4m3fn -> BF16 dequant"
        )

        # Explicitly verify subnormals (0x01..0x07, 0x81..0x87) are non-zero at scale=2^-30
        sub_codes = torch.tensor(
            list(range(1, 8)) + list(range(0x81, 0x88)), dtype=torch.long, device=dev
        )
        got_sub = got_i16[0, sub_codes].view(torch.bfloat16)
        self.assertTrue(
            torch.all(got_sub != 0),
            "FP8 e4m3fn subnormals were flushed to zero at scale=2^-30",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_union_bitplane_k4_segmented_bitwise_parity(self):
        """Segmented bitplane across R in {1,2,4,8} matches single-CTA union_bitplane_k4."""
        dev = torch.device("cuda")
        bp_mod = _jit_sparse_mqa_union_bitplane()

        for bs, kv_len, topk, win_max in [
            (1, 1, 16, 4096),
            (2, 63, 64, 4096),
            (2, 64, 64, 4096),
            (4, 2048, 512, 4096),
            (4, 36000, 2048, 32768),
            (2, 140000, 1024, 32768),  # Multi-window path
        ]:
            q, kv, slots, inv_page, pt, seq_lens = _build_verify_inputs(
                bs, 8, kv_len, topk, min(kv_len, topk * 2), dev, seed=100 + kv_len
            )
            # Inject padded request (seq_len=0) and physical page 0 padding slots
            if bs >= 2:
                seq_lens[-1] = 0
                slots[0, -1] = 5  # physical page 0 -> must be ignored
                slots[1, -2] = -1
            topk_lens = torch.full((bs * K_TOK,), topk, dtype=torch.int32, device=dev)
            if topk > 8:
                topk_lens[0] = topk // 2
                topk_lens[1] = 0

            ref_up = torch.empty((bs, 4 * topk), dtype=torch.int32, device=dev)
            ref_uc = torch.zeros((bs,), dtype=torch.int32, device=dev)
            bp_mod.union_bitplane_k4(
                slots, topk_lens, inv_page, pt, seq_lens, ref_up, ref_uc, 131072, True
            )

            for num_segs in (1, 2, 4, 8):
                seg_up = torch.empty(
                    (bs, num_segs, 4 * topk), dtype=torch.int32, device=dev
                )
                seg_uc = torch.zeros((bs, num_segs), dtype=torch.int32, device=dev)
                bp_mod.union_bitplane_k4_segmented(
                    slots,
                    topk_lens,
                    inv_page,
                    pt,
                    seq_lens,
                    seg_up,
                    seg_uc,
                    win_max,
                    True,
                )
                for b in range(bs):
                    parts = [
                        seg_up[b, r, : int(seg_uc[b, r].item())]
                        for r in range(num_segs)
                    ]
                    got = (
                        torch.cat(parts)
                        if parts
                        else torch.empty((0,), dtype=torch.int32, device=dev)
                    )
                    ref = ref_up[b, : int(ref_uc[b].item())]
                    self.assertTrue(
                        torch.equal(got, ref),
                        f"Mismatch for bs={bs} kv_len={kv_len} R={num_segs} b={b}: "
                        f"got len={got.numel()} ref len={ref.numel()}",
                    )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fp64_and_triton_parity_u_sweep(self):
        """FP64 + Triton parity across U in {0, 1, 63, 64, 512, 2048, 2787, 8192}."""
        dev = torch.device("cuda")
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)

        for h_q in (8, 16):
            for target_u in (0, 1, 63, 64, 512, 2048, 2787, 8192):
                kv_len = max(128, target_u + 128)
                topk = 2048 if target_u > 512 else 512
                q, kv, slots, inv_page, pt, seq_lens = _build_verify_inputs(
                    2, h_q, kv_len, topk, target_u, dev, seed=200 + h_q * 10 + target_u
                )
                out_c, max_c, lse_c = triton_sparse_mqa_fp8_union_verify_fwd(
                    q, kv, slots, inv_page, pt, seq_lens, sm_scale, use_cuda=True
                )
                out_fp64, max_fp64, lse_fp64 = _fp64_reference(q, kv, slots, sm_scale)

                if target_u == 0:
                    self.assertTrue(torch.all(out_c == 0))
                    self.assertTrue(torch.all(torch.isposinf(lse_c)))
                    self.assertTrue(torch.all(torch.isneginf(max_c)))
                    continue

                out_diff = (out_c.float() - out_fp64.float()).abs().max().item()
                lse_diff = (lse_c - lse_fp64).abs().max().item()
                max_diff = (max_c - max_fp64).abs().max().item()
                self.assertLess(
                    out_diff,
                    2e-3,
                    f"FP64 out mismatch H={h_q} U={target_u}: {out_diff}",
                )
                self.assertLess(
                    lse_diff,
                    1e-3,
                    f"FP64 lse mismatch H={h_q} U={target_u}: {lse_diff}",
                )
                self.assertLess(
                    max_diff,
                    1e-3,
                    f"FP64 max mismatch H={h_q} U={target_u}: {max_diff}",
                )

                # Also verify direct num_splits=1 write path & Triton fallback (H=8 and H=16)
                if target_u <= 512:
                    out_s1, max_s1, lse_s1 = triton_sparse_mqa_fp8_union_verify_fwd(
                        q,
                        kv,
                        slots,
                        inv_page,
                        pt,
                        seq_lens,
                        sm_scale,
                        num_splits=1,
                        use_cuda=True,
                    )
                    self.assertLess(
                        (out_s1.float() - out_fp64.float()).abs().max().item(), 2e-3
                    )
                    self.assertLess((lse_s1 - lse_fp64).abs().max().item(), 1e-3)
                    self.assertLess((max_s1 - max_fp64).abs().max().item(), 1e-3)

                    out_tr, max_tr, lse_tr = triton_sparse_mqa_fp8_union_verify_fwd(
                        q,
                        kv,
                        slots,
                        inv_page,
                        pt,
                        seq_lens,
                        sm_scale,
                        use_cuda=False,
                    )
                    self.assertLess(
                        (out_c.float() - out_tr.float()).abs().max().item(), 2e-3
                    )
                    self.assertLess((lse_c - lse_tr).abs().max().item(), 2e-3)
                    self.assertLess((max_c - max_tr).abs().max().item(), 2e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_batch_and_scale_regimes_parity(self):
        """Parity across Flash H=8 (B=1,4,16,32) and Nano H=16 (B=1,4,16,64), plus extreme scales."""
        dev = torch.device("cuda")
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)

        cases = [
            (8, 1, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (8, 4, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (8, 16, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (8, 32, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (16, 1, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (16, 4, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (16, 16, 4096, 2048, 2787, "ue8m0", (-8, 3), 0.2),
            (16, 64, 4096, 2048, 1600, "ue8m0", (-8, 3), 0.2),
            # Non-power-of-two scale (0.1) & extreme exponent / Q magnitude
            (8, 4, 2048, 512, 700, "const01", (-8, 3), 0.2),
            (16, 4, 2048, 512, 700, "const01", (-8, 3), 0.2),
            (8, 2, 2048, 512, 700, "ue8m0", (-25, -18), 1e3),
            (16, 2, 2048, 512, 700, "ue8m0", (2, 6), 1e-4),
        ]
        for idx, (h_q, bs, kv_len, topk, target_u, smode, erng, q_sc) in enumerate(
            cases
        ):
            q, kv, slots, inv_page, pt, seq_lens = _build_verify_inputs(
                bs,
                h_q,
                kv_len,
                topk,
                target_u,
                dev,
                scale_mode=smode,
                exp_range=erng,
                q_scale=q_sc,
                seed=500 + idx,
            )
            out_c, max_c, lse_c = triton_sparse_mqa_fp8_union_verify_fwd(
                q, kv, slots, inv_page, pt, seq_lens, sm_scale, use_cuda=True
            )
            out_t, max_t, lse_t = triton_sparse_mqa_fp8_fwd(
                q, kv, slots.unsqueeze(1), sm_scale
            )
            out_diff = (out_c.float() - out_t.float()).abs().max().item()
            lse_diff = (lse_c - lse_t).abs().max().item()
            max_diff = (max_c - max_t).abs().max().item()
            out_mag = out_t.float().abs().max().item()
            tol = 2e-3 if out_mag <= 1.0 else max(2e-3, 0.008 * out_mag)
            self.assertLess(
                out_diff,
                tol,
                f"Case {idx} H={h_q} B={bs} smode={smode}: out_diff={out_diff} tol={tol}",
            )
            self.assertLess(
                lse_diff,
                2e-3,
                f"Case {idx} H={h_q} B={bs} smode={smode}: lse diff={lse_diff}",
            )
            self.assertLess(
                max_diff,
                2e-3,
                f"Case {idx} H={h_q} B={bs} smode={smode}: max diff={max_diff}",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_edge_cases_masked_padded_empty_splits_and_fallback(self):
        """All-masked rows, padded CUDA-graph requests (seq_len=0), empty splits, H=4 fallback."""
        dev = torch.device("cuda")
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)

        for h_q in (4, 8, 16):
            bs, kv_len, topk = 4, 1024, 256
            q, kv, slots, inv_page, pt, seq_lens = _build_verify_inputs(
                bs, h_q, kv_len, topk, 320, dev, seed=900 + h_q
            )
            # Req 0: token 1 & 3 completely masked (topk_len = 0), token 2 all -1 slots
            topk_lens = torch.full((bs * K_TOK,), topk, dtype=torch.int32, device=dev)
            topk_lens[1] = 0
            topk_lens[3] = 0
            slots[2].fill_(-1)
            # Req 1: very small U (only 17 entries -> empty splits when num_splits=16)
            slots[4:8].fill_(-1)
            slots[4, :17] = pt[1, 0] * PAGE_SIZE + torch.arange(
                17, dtype=torch.int32, device=dev
            )
            # Req 2: padded CUDA-graph request (seq_len = 0)
            seq_lens[2] = 0
            slots[8:12].fill_(-1)
            # Req 3: mix of physical page 0 padding slots and valid slots
            slots[12, :10] = torch.arange(10, dtype=torch.int32, device=dev)

            inv_page.fill_(-1)
            build_sparse_mqa_inv_page(pt, seq_lens, inv_page)

            out_c, max_c, lse_c = triton_sparse_mqa_fp8_union_verify_fwd(
                q,
                kv,
                slots,
                inv_page,
                pt,
                seq_lens,
                sm_scale,
                topk_length=topk_lens,
                num_splits=16,
                use_cuda=True,
            )
            out_ref, max_ref, lse_ref = _fp64_reference(
                q, kv, slots, sm_scale, topk_length=topk_lens
            )

            # Empty / masked rows: out == 0, lse == +inf, max_logits == -inf
            for empty_row in (1, 2, 3, 5, 6, 7, 8, 9, 10, 11):
                self.assertTrue(
                    torch.all(out_c[empty_row] == 0),
                    f"H={h_q} row={empty_row} should be zero",
                )
                self.assertTrue(
                    torch.all(torch.isposinf(lse_c[empty_row])),
                    f"H={h_q} row={empty_row} lse should be +inf",
                )
                self.assertTrue(
                    torch.all(torch.isneginf(max_c[empty_row])),
                    f"H={h_q} row={empty_row} max should be -inf",
                )

            # Active rows match FP64 reference
            for active_row in (0, 4, 12, 13, 14, 15):
                diff = (
                    (out_c[active_row].float() - out_ref[active_row].float())
                    .abs()
                    .max()
                    .item()
                )
                # Allow 2e-3 abs floor or 1 BF16 ULP (2^-7) for larger-magnitude small-U rows
                row_mag = out_ref[active_row].float().abs().max().item()
                row_tol = max(2e-3, 0.008 * row_mag)
                self.assertLess(
                    diff,
                    row_tol,
                    f"H={h_q} active row={active_row} diff={diff} tol={row_tol}",
                )
                self.assertLess(
                    (lse_c[active_row] - lse_ref[active_row]).abs().max().item(), 1e-3
                )
                self.assertLess(
                    (max_c[active_row] - max_ref[active_row]).abs().max().item(), 1e-3
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_graph_capture_and_in_place_mutation_replay(self):
        """CUDA graph capture + in-place mutation of q, slots, req_seq_lens -> bit-identical to eager."""
        dev = torch.device("cuda")
        sm_scale = 1.0 / math.sqrt(HEAD_DIM)

        for h_q in (8, 16):
            bs, kv_len, topk = 8, 4096, 2048
            q, kv, slots, inv_page, pt, seq_lens = _build_verify_inputs(
                bs, h_q, kv_len, topk, 1200, dev, seed=1200 + h_q
            )
            topk_lens = torch.full((bs * K_TOK,), topk, dtype=torch.int32, device=dev)
            out_g = torch.empty_like(q)

            # Warmup outside capture so JIT load and SMEM attributes are initialized
            triton_sparse_mqa_fp8_union_verify_fwd(
                q,
                kv,
                slots,
                inv_page,
                pt,
                seq_lens,
                sm_scale,
                topk_length=topk_lens,
                out=out_g,
                use_cuda=True,
            )
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                inv_page.fill_(-1)
                build_sparse_mqa_inv_page(pt, seq_lens, inv_page)
                _, max_g, lse_g = triton_sparse_mqa_fp8_union_verify_fwd(
                    q,
                    kv,
                    slots,
                    inv_page,
                    pt,
                    seq_lens,
                    sm_scale,
                    topk_length=topk_lens,
                    out=out_g,
                    use_cuda=True,
                )

            # Mutate q, slots, req_seq_lens, topk_lens across varying U_b (0, small, med, large)
            for step, (new_u, zero_reqs) in enumerate(
                [
                    (0, list(range(bs))),
                    (17, [1, 3, 5, 7]),
                    (600, [0, 7]),
                    (2787, []),
                ]
            ):
                q_new, _, slots_new, _, _, seq_new = _build_verify_inputs(
                    bs, h_q, kv_len, topk, new_u, dev, seed=2000 + h_q * 10 + step
                )
                for zr in zero_reqs:
                    seq_new[zr] = 0
                q.copy_(q_new)
                slots.copy_(slots_new)
                seq_lens.copy_(seq_new)
                topk_lens.fill_(min(topk, max(1, new_u)))

                g.replay()
                torch.cuda.synchronize()

                # Fresh eager run on identical mutated tensors
                inv_eager = torch.full_like(inv_page, -1)
                build_sparse_mqa_inv_page(pt, seq_lens, inv_eager)
                out_e, max_e, lse_e = triton_sparse_mqa_fp8_union_verify_fwd(
                    q,
                    kv,
                    slots,
                    inv_eager,
                    pt,
                    seq_lens,
                    sm_scale,
                    topk_length=topk_lens,
                    use_cuda=True,
                )
                torch.cuda.synchronize()

                self.assertTrue(
                    torch.equal(out_g, out_e),
                    f"Graph replay out != eager for H={h_q} step={step} U={new_u}",
                )
                self.assertTrue(
                    torch.equal(lse_g, lse_e),
                    f"Graph replay lse != eager for H={h_q} step={step} U={new_u}",
                )
                self.assertTrue(
                    torch.equal(max_g, max_e),
                    f"Graph replay max != eager for H={h_q} step={step} U={new_u}",
                )


if __name__ == "__main__":
    unittest.main()
