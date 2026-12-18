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

All optimizations default to enabled (`1`) and can be independently toggled off
(`0`) for A/B profiling or debugging:

| Environment Variable | Default | Controls |
| --- | --- | --- |
| `SGLANG_OPT_NEMOTRON_SHORTCUT_FUSED_WIDE_RESIDUAL` | `1` | Fused Triton WideResidual read / dual-read / write+read+RMSNorm |
| `SGLANG_OPT_NEMOTRON_SHORTCUT_FUSED_ROUTER` | `1` | Fused Triton FP32 sigmoid + bias Top-K router |
| `SGLANG_OPT_CLAMPED_RELU2_TRITON` | `1` | Fused Triton soft-clamped ReLU^2 activation |
| `SGLANG_OPT_SM90_MXFP4_W4A16_MOE` | `1` | SM90 persistent W4A16 MXFP4 fused MoE kernel |
| `SGLANG_OPT_SM90_MXFP4_W4A16_PREFILL` | `1` | 2-CTA cluster prefill path of SM90 W4A16 MXFP4 MoE |
| `SGLANG_OPT_SPARSE_MQA_DRAFT_EXTEND_CG` | `1` | `draft_extend` CUDA graph capture for `SparseMqaAttnBackend` |
| `SGLANG_OPT_NEMOTRON_SHORTCUT_TINY_GEMM` | `1` | Small-M `tiny_gemm_bf16` dispatch for router and latent projections |
| `SGLANG_OPT_GDP_FUSED_VERIFY_SEED` | `1` | Single-pass Triton GDP verify state seeding and index hoisting |
