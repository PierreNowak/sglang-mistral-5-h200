# Serving Mistral 5 (NemoChonk) on NVIDIA Hopper (H200 / SM90)

Mistral 5 (`MistralLarge5ForConditionalGeneration`) runs out-of-the-box on Hopper
(SM90) GPUs with automatic launch defaults for attention (`sparse_mqa`), KV cache
(`fp8_e4m3`, 64-token pages), FP32 LM head (`--enable-fp32-lm-head`), and W4A16
MXFP4 MoE (`--moe-runner-backend humming`, accelerated by the SM90 persistent
W4A16 MXFP4 fused MoE kernel).

## Quick Launch Commands

### Mistral 5 Nano (1x H200)

```bash
python3 -m sglang.launch_server \
  --model-path <path-to-mistral-5-nano> \
  --tp 1 \
  --speculative-algorithm EAGLE \
  --speculative-use-rejection-sampling \
  --max-running-requests 96 \
  --max-mamba-cache-size 512
```

### Mistral 5 Flash (4x H200 or 8x H200)

```bash
# 4x H200 (TP4 + EP4)
python3 -m sglang.launch_server \
  --model-path <path-to-mistral-5-flash> \
  --tp 4 --ep-size 4 \
  --speculative-algorithm EAGLE \
  --speculative-use-rejection-sampling \
  --max-running-requests 96 \
  --max-mamba-cache-size 512

# 8x H200 (TP8 + EP8, lowest latency)
python3 -m sglang.launch_server \
  --model-path <path-to-mistral-5-flash> \
  --tp 8 --ep-size 8 \
  --speculative-algorithm EAGLE \
  --speculative-use-rejection-sampling \
  --max-running-requests 96 \
  --max-mamba-cache-size 512

# 8x H200 (DP2 x TP4 + EP8, highest throughput at high concurrency)
python3 -m sglang.launch_server \
  --model-path <path-to-mistral-5-flash> \
  --tp 8 --attn-dp-size 2 --ep-size 8 \
  --speculative-algorithm EAGLE \
  --speculative-use-rejection-sampling \
  --max-running-requests 96 \
  --max-mamba-cache-size 512
```

When `--speculative-algorithm EAGLE` (or `NEXTN`) is passed, SGLang
automatically configures the checkpoint's repeated MTP draft layer (`depth=3`),
chain decoding (`topk=1`), and Hopper draft MoE backend (`humming`). Passing
`--speculative-use-rejection-sampling` preserves exact sampling at `T=1.0,
top_p=1.0, min_p=0.005`, and `--max-running-requests 96 --max-mamba-cache-size
512` lifts SGLang's default `max_running_requests=48` speculative cap for
high-concurrency workloads (`C >= 64`).

## Hopper Precision Contract

- **MXFP8 trunk linears**: Dequantized once at weight-load time from E4M3 +
  per-32 UE8M0 scales into exact BF16 (`Mxfp8DequantBf16LinearMethod`), so all
  Hopper trunk GEMMs run on SM90 cuBLAS / `tiny_gemm_bf16` with identical
  weight values.
- **MXFP4 routed experts**: Non-gated soft-clamped squared ReLU (`limit=16.0`)
  experts run in W4A16 (E2M1 weights + per-32 UE8M0 scales × BF16 activations)
  using the SM90 persistent fused MoE kernel (decode + 2-CTA prefill), falling
  back automatically to Humming for unlisted shapes or deterministic mode with
  zero dual weight storage.
- **Sparse-MQA attention**: Uses DeepGEMM FP8 paged MQA indexer scoring +
  FlashInfer top-k + Triton Sparse-MQA (automatically selected on SM90 when
  FlashMLA lacks SM100 sparse-MQA kernels).
- **LM head & router**: Unembedding logits and MoE router logits accumulate in
  FP32.

## Deterministic Inference Mode

All Hopper optimizations introduced by this stack default-enable strictly on SM90
and automatically fall back to their baseline paths whenever
`batch_invariant_or_deterministic()` (`--enable-deterministic-inference` or
batch-invariant mode) is active:

- Disables Triton WideResidual, router, and clamped-ReLU^2 fusions.
- Falls back from the persistent SM90 W4A16 MXFP4 MoE kernel to Humming.
- Disables `tiny_gemm_bf16` and `draft_extend` CUDA graphs for
  `SparseMqaAttnBackend`.

## Environment Kill Switches

All six domain optimization switches default to enabled (`1`) and can be
independently toggled off (`0`) for A/B profiling or debugging. Setting all six
to `0` runs pure Hopper enablement (Humming W4A16 MoE, Triton Sparse-MQA,
upstream GDP, standard EAGLE):

| Environment Variable | Default | Controls |
| --- | --- | --- |
| `SGLANG_MISTRAL5_OPT_INFRA` | `1` | SM90 model infra (MXFP8 exact W8A16, `tiny_gemm_bf16`, breakable prefill CG, `draft_extend` CG, CUDA graph push-flush, Mamba prompt-end checkpoint) |
| `SGLANG_MISTRAL5_OPT_MOE` | `1` | SM90 persistent W4A16 MXFP4 fused MoE (decode + 2-CTA prefill + EP32K single-wave + topk=12 finalize) |
| `SGLANG_MISTRAL5_OPT_DIST` | `1` | SM90 distributed/EP & trunk fusions (Triton WideResidual/Router/ReLU^2, Push-AR WideResidual, Latent RS / Row-Parallel `fc2` / DP MoE / AR+Norm, Zero-Copy SP prefill, Dynamic NVLink EP Chunk Loan `L=4`, Static L2P) |
| `SGLANG_MISTRAL5_OPT_GDP` | `1` | SM90 GDP kernels & overlap (CUDA intra prefill, fused prep/conv/`in_proj`, `cu_seqlens_cpu`, Verify Replay v2 / WY-TC / Auto-PDL / V-split / Arena, SP A2A `out_proj`, `chunk_h`-first GDP-MoE prefill overlap) |
| `SGLANG_MISTRAL5_OPT_SPARSE_MQA` | `1` | SM90 Sparse-MQA & Indexer (CUDA FP8 union verify + bitplane, WGMMA union prefill, contiguous gather, fused indexer/store, `dsv4` `topk_v2`, zig-zag TP indexer sharding, FP32/dim-0 multimem AG) |
| `SGLANG_MISTRAL5_OPT_SPEC_SAMPLING` | `1` | Speculative sampling (cross-arch vocab-parallel sharded verify & draft proposal, draft-only `Fp8ShadowLMHead`, SM90 cluster `softmax_jit` + fused `min_p`) |

### Cross-Switch Dependencies

All standalone `OPT_INFRA=1` + single-domain combinations and all-OFF (`0`)
combinations are safe. Two cross-domain optimizations require multiple switches
and automatically disable when any prerequisite switch is off:

- **`chunk_h`-first GDP-MoE prefill overlap**: requires `SGLANG_MISTRAL5_OPT_DIST=1`, `SGLANG_MISTRAL5_OPT_MOE=1`, and `SGLANG_MISTRAL5_OPT_GDP=1`.
- **Input-side SP All-to-All `out_proj` (`SP-A2A`)**: requires `SGLANG_MISTRAL5_OPT_DIST=1` (for SP prefill) and `SGLANG_MISTRAL5_OPT_GDP=1`.
- **Dynamic NVLink EP Chunk Loan (`L=4`)**: requires `SGLANG_MISTRAL5_OPT_DIST=1` and `SGLANG_MISTRAL5_OPT_MOE=1` (on SM90 `TP=EP>1`, non-DP).

### Deployment Configuration Knobs

| Environment Variable | Default | Controls |
| --- | --- | --- |
| `SGLANG_OPT_REPLICATED_EMBEDDING` | `0` | Opt-in full-table replicated `VocabParallelEmbedding` (eliminates post-embed TP AllReduce at the cost of `(V - V/TP)*H*2` B per rank; active when `SGLANG_MISTRAL5_OPT_DIST=1` and `1`) |
| `SGLANG_MISTRAL5_STATIC_EPLB_PATH` | `""` | Optional calibration JSON path for zero-cost static load-time EPLB expert permutation (active when `SGLANG_MISTRAL5_OPT_DIST=1` and non-empty) |
