// SPDX-License-Identifier: Apache-2.0
// Native SM90 MXFP8 (E4M3 weights + per-32 UE8M0 scales) W8A16 GEMM for small/medium M.
// Zero weight re-quantization loss: every weight is dequantized identically to
// bf16(e4m3) * 2^(scale_u8 - 127) in registers and accumulated in FP32 via BF16 MMA.

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>

#include <cooperative_groups.h>
#include <cstdint>
#include <cuda_bf16.h>

namespace sglang {
namespace mxfp8_w8a16 {

constexpr uint32_t kBlock = 128;
constexpr uint32_t kStep = 64;
constexpr uint32_t kFeatures = 16;

struct Config {
  uint32_t warps;
  uint32_t split;
  uint32_t row_tiles;
  uint32_t min_ctas;
  bool pdl;
};

constexpr Config tuned_config(uint32_t n, uint32_t k_blocks, uint32_t k_tokens) {
  // For k_tokens == 32, keep row_tiles == 1 and split == 1 to bound registers & smem (16 KB).
  if (k_tokens >= 32) {
    if (k_blocks >= 24) {
      return {8, 1, 1, 2, true};
    }
    return {k_blocks < 8 ? k_blocks : 8, 1, 1, 2, true};
  }
  // Small-M (M <= 16) tuned configs for Mistral 5 Nano SM90 MXFP8 trunk shapes.
  // Keep row_tiles == 1 when k_tokens == 16 to avoid register spill under min_ctas == 2.
  if (n == 12288 && k_blocks == 24) return k_tokens > 8 ? Config{8, 1, 1, 2, true} : Config{8, 1, 2, 2, true};
  if (n == 3072 && k_blocks == 96) return {8, 2, 1, 2, true};
  if (n == 3072 && k_blocks == 48) return {8, 2, 1, 2, true};
  if (n == 3072 && k_blocks == 32) return {8, 2, 1, 2, true};
  if ((n == 4096 || n == 4608) && k_blocks == 24) return k_tokens > 8 ? Config{8, 1, 1, 2, true} : Config{8, 1, 2, 2, true};
  if (n == 512 && k_blocks == 24) return {8, 3, 1, 1, true};
  if (k_blocks >= 32) {
    const uint32_t split = (k_blocks / 16) > 4 ? 4 : (k_blocks / 16);
    return {8, split < 1 ? 1 : split, 1, 1, true};
  }
  if (k_blocks >= 8) {
    return {8, 1, 1, 2, true};
  }
  return {k_blocks, 1, 1, 1, true};
}

SGL_DEVICE void mma_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

SGL_DEVICE void cluster_arrive_relaxed() {
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}

SGL_DEVICE void cluster_arrive_release() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}

SGL_DEVICE void cluster_wait() {
  asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
}

// Fast BF16x2 scale decode for UE8M0 exponent byte e (scale = 2^(e - 127)),
// folded with E4M3->BF16 rebase 2^120 => 2^(e - 7), exact normal BF16 for 8 <= e <= 134.
SGL_DEVICE __nv_bfloat162 decode_ue8m0_folded(uint32_t e) {
  const uint16_t exp_bf16 = static_cast<uint16_t>((e + 120u) << 7);
  return __halves2bfloat162(__ushort_as_bfloat16(exp_bf16), __ushort_as_bfloat16(exp_bf16));
}

// Branchless exact E4M3 -> BF16*scale for 8 <= e <= 134 (verified at weight load time).
// Exactly 3 instructions (same as dsv3_fused_a_gemm_fp8::widen) with zero register bloat.
SGL_DEVICE uint32_t widen_with_scale_fast(uint32_t q, __nv_bfloat162 folded_sc) {
  const uint32_t bits = ((q >> 4) & 0x07f007f0u) | (q & 0x80008000u);
  const __nv_bfloat162 r = __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&bits), folded_sc);
  return *reinterpret_cast<const uint32_t*>(&r);
}

SGL_DEVICE void dequant_with_scale_fast(uint32_t w, __nv_bfloat162 folded_sc, uint32_t& lo, uint32_t& hi) {
  lo = widen_with_scale_fast(__byte_perm(w, 0, 0x1404), folded_sc);
  hi = widen_with_scale_fast(__byte_perm(w, 0, 0x3424), folded_sc);
}

SGL_DEVICE uint4 load_stream(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr));
  return v;
}

SGL_DEVICE uint4 load_activation(const void* ptr) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(ptr)
               : "memory");
  return v;
}

SGL_DEVICE uint32_t word(const uint4& v, uint32_t i) {
  return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

template <uint32_t kRowTiles, uint32_t kTiles>
struct Stage {
  uint4 w[kRowTiles][2][2];
  uint4 x[kTiles][2][2];
  // Packed 4 UE8M0 scale bytes per K=128 block (one per 32-element MXFP8 group), for rows g and g+8.
  uint32_t s0[kRowTiles];
  uint32_t s1[kRowTiles];
};

template <uint32_t K, uint32_t kRowTiles, uint32_t kTiles>
struct GmemLoaderA {
  static constexpr uint32_t kScaleStrideRow = K / kBlock;  // number of uint32_t (4 bytes) per row

  SGL_DEVICE GmemLoaderA(const fp8_e4m3_t* weight, const uint32_t* scales_u32, uint32_t n, uint32_t g, uint32_t t)
      : row_(weight + static_cast<size_t>(n + g) * K),
        scales_(scales_u32 + static_cast<size_t>(n + g) * kScaleStrideRow),
        t_(t) {}

  SGL_DEVICE void load(Stage<kRowTiles, kTiles>& s, uint32_t kb) const {
#pragma unroll
    for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
      for (uint32_t step = 0; step < 2; ++step) {
        const fp8_e4m3_t* p = row_ + static_cast<size_t>(r * kFeatures) * K + kb * kBlock + step * kStep + t_ * 16;
        s.w[r][step][0] = load_stream(p);
        s.w[r][step][1] = load_stream(p + 8 * K);
      }
      const uint32_t* sp = scales_ + static_cast<size_t>(r * kFeatures) * kScaleStrideRow + kb;
      s.s0[r] = __ldg(sp);
      s.s1[r] = __ldg(sp + 8 * kScaleStrideRow);
    }
  }

 private:
  const fp8_e4m3_t* row_;
  const uint32_t* scales_;
  uint32_t t_;
};

template <uint32_t K, uint32_t kRowTiles, uint32_t kTiles>
struct GmemLoaderB {
  SGL_DEVICE GmemLoaderB(const bf16_t* input, uint32_t m_start, uint32_t m_total, uint32_t g, uint32_t t)
      : input_(input), m_start_(m_start), m_total_(m_total), g_(g), t_(t) {}

  SGL_DEVICE void load(Stage<kRowTiles, kTiles>& s, uint32_t kb) const {
#pragma unroll
    for (uint32_t tile = 0; tile < kTiles; ++tile) {
      const uint32_t token = m_start_ + tile * 8 + g_;
#pragma unroll
      for (uint32_t step = 0; step < 2; ++step) {
        if (token < m_total_) {
          const bf16_t* p = input_ + static_cast<size_t>(token) * K + kb * kBlock + step * kStep + t_ * 16;
          s.x[tile][step][0] = load_activation(p);
          s.x[tile][step][1] = load_activation(p + 8);
        } else {
          s.x[tile][step][0] = make_uint4(0, 0, 0, 0);
          s.x[tile][step][1] = make_uint4(0, 0, 0, 0);
        }
      }
    }
  }

 private:
  const bf16_t* input_;
  uint32_t m_start_;
  uint32_t m_total_;
  uint32_t g_;
  uint32_t t_;
};

template <uint32_t N, uint32_t kTokens, uint32_t kWarps, uint32_t kSplit, uint32_t kRowTiles>
struct MmaComputer {
  static constexpr uint32_t kTiles = kTokens / 8;
  static constexpr uint32_t kRows = kRowTiles * kFeatures;
  static constexpr uint32_t kOutputs = kTokens * kRows;

  SGL_DEVICE MmaComputer(char* smem, uint32_t warp, uint32_t lane, uint32_t rank, uint32_t t)
      : partial_(reinterpret_cast<float (*)[kOutputs]>(smem)), warp_(warp), lane_(lane), rank_(rank), t_(t) {}

  SGL_DEVICE void accumulate(const Stage<kRowTiles, kTiles>& s) {
    const uint32_t t_grp = t_ >> 1;  // 0 for t=0,1 (elems 0..31); 1 for t=2,3 (elems 32..63)
#pragma unroll
    for (uint32_t step = 0; step < 2; ++step) {
      const uint32_t shift = (step * 2 + t_grp) * 8;
      __nv_bfloat162 sc0[kRowTiles], sc1[kRowTiles];
#pragma unroll
      for (uint32_t r = 0; r < kRowTiles; ++r) {
        sc0[r] = decode_ue8m0_folded((s.s0[r] >> shift) & 0xffu);
        sc1[r] = decode_ue8m0_folded((s.s1[r] >> shift) & 0xffu);
      }
#pragma unroll
      for (uint32_t j = 0; j < 4; ++j) {
#pragma unroll
        for (uint32_t r = 0; r < kRowTiles; ++r) {
          uint32_t a[4];
          dequant_with_scale_fast(word(s.w[r][step][0], j), sc0[r], a[0], a[2]);
          dequant_with_scale_fast(word(s.w[r][step][1], j), sc1[r], a[1], a[3]);
#pragma unroll
          for (uint32_t tile = 0; tile < kTiles; ++tile) {
            const uint32_t b[2] = {
                word(s.x[tile][step][j / 2], (2 * j) % 4),
                word(s.x[tile][step][j / 2], (2 * j + 1) % 4)};
            mma_bf16(total_[r][tile], a, b);
          }
        }
      }
    }
  }

  SGL_DEVICE void epi(bf16_t* out, uint32_t n, uint32_t m_start, uint32_t m_valid) {
    float* mine = partial_[warp_];
#pragma unroll
    for (uint32_t r = 0; r < kRowTiles; ++r) {
#pragma unroll
      for (uint32_t tile = 0; tile < kTiles; ++tile) {
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
          const uint32_t feature = r * kFeatures + lane_ / 4 + (j / 2) * 8;
          const uint32_t token = tile * 8 + (lane_ % 4) * 2 + j % 2;
          mine[token * kRows + feature] = total_[r][tile][j];
        }
      }
    }
    __syncthreads();
    const auto sum_warps = [&](uint32_t i) {
      float sum = 0.0f;
#pragma unroll
      for (uint32_t w = 0; w < kWarps; ++w) {
        sum += partial_[w][i];
      }
      return sum;
    };
    if constexpr (kSplit == 1) {
      for (uint32_t i = threadIdx.x; i < m_valid * kRows; i += kWarps * 32) {
        out[static_cast<size_t>(m_start + i / kRows) * N + n + i % kRows] = device::cast<bf16_t>(sum_warps(i));
      }
    } else {
      cluster_wait();
      float* slice = cooperative_groups::this_cluster().map_shared_rank(partial_[kWarps + rank_], 0);
      for (uint32_t i = threadIdx.x; i < m_valid * kRows; i += kWarps * 32) {
        slice[i] = sum_warps(i);
      }
      cluster_arrive_release();
      cluster_wait();
      if (rank_ == 0) {
        for (uint32_t i = threadIdx.x; i < m_valid * kRows; i += kWarps * 32) {
          float sum = 0.0f;
#pragma unroll
          for (uint32_t s = 0; s < kSplit; ++s) {
            sum += partial_[kWarps + s][i];
          }
          out[static_cast<size_t>(m_start + i / kRows) * N + n + i % kRows] = device::cast<bf16_t>(sum);
        }
      }
    }
  }

 private:
  float (*partial_)[kOutputs];
  uint32_t warp_;
  uint32_t lane_;
  uint32_t rank_;
  uint32_t t_;
  float total_[kRowTiles][kTiles][4]{};
};

template <
    uint32_t K,
    uint32_t N,
    uint32_t kTokens,
    uint32_t kWarps,
    uint32_t kSplit,
    uint32_t kRowTiles,
    bool kUsePDL,
    uint32_t kMinCtas>
__global__ __launch_bounds__(kWarps * 32, kMinCtas) __cluster_dims__(kSplit, 1, 1) void kernel(
    bf16_t* __restrict__ out,
    const bf16_t* __restrict__ input,
    const fp8_e4m3_t* __restrict__ weight,
    const uint32_t* __restrict__ scales_u32,
    uint32_t m_total) {
  constexpr uint32_t kTiles = kTokens / 8;
  constexpr uint32_t kRows = kRowTiles * kFeatures;
  constexpr uint32_t kBlocks = K / kBlock;
  extern __shared__ __align__(16) char smem[];
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t g = lane / 4;
  const uint32_t t = lane % 4;
  const uint32_t rank = blockIdx.x % kSplit;
  const uint32_t n = (blockIdx.x / kSplit) * kRows;
  const uint32_t m_start = blockIdx.y * kTokens;
  const uint32_t m_valid = (m_total - m_start) < kTokens ? (m_total - m_start) : kTokens;

  GmemLoaderA<K, kRowTiles, kTiles> a_loader(weight, scales_u32, n, g, t);
  GmemLoaderB<K, kRowTiles, kTiles> b_loader(input, m_start, m_total, g, t);
  MmaComputer<N, kTokens, kWarps, kSplit, kRowTiles> mma_computer(smem, warp, lane, rank, t);
  if constexpr (kSplit > 1) {
    cluster_arrive_relaxed();
  }

  static_assert(kSplit * kWarps <= kBlocks, "every warp owns at least one K block");
  const uint32_t first_base = rank * kWarps + warp;
  uint32_t base = first_base;
#pragma unroll 1
  do {
    Stage<kRowTiles, kTiles> stage;
    if (base == first_base) {
      device::PDLWaitPrimary<kUsePDL>();
    }
    a_loader.load(stage, base);
    b_loader.load(stage, base);
    mma_computer.accumulate(stage);
    base += kSplit * kWarps;
  } while (base < kBlocks);
  mma_computer.epi(out, n, m_start, m_valid);
  device::PDLTriggerSecondary<kUsePDL>();
}

}  // namespace mxfp8_w8a16

template <uint32_t K, uint32_t N, bool kUsePDL>
struct SM90Mxfp8W8A16GemmKernel {
  static_assert(K > 0 && K % 128 == 0);
  static_assert(N > 0 && N % 16 == 0);

  static void run(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView weight,
      const tvm::ffi::TensorView scales_u8,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto m = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLCUDA>();
    TensorMatcher({m, K}).with_dtype<bf16_t>().with_device(device).ensure_alignment(16).verify(input);
    TensorMatcher({N, K}).with_dtype<fp8_e4m3_t>().with_device(device).ensure_alignment(16).verify(weight);
    TensorMatcher({N, K / 32}).with_dtype<uint8_t>().with_device(device).ensure_alignment(4).verify(scales_u8);
    TensorMatcher({m, N}).with_dtype<bf16_t>().with_device(device).verify(out);
    const uint32_t m_val = static_cast<uint32_t>(m.unwrap());
    CHECK_HOST(m_val >= 1) << "num_tokens must be >= 1";

    const auto launch = [&]<uint32_t kTokens>() {
      constexpr auto kConfig = mxfp8_w8a16::tuned_config(N, K / mxfp8_w8a16::kBlock, kTokens);
      static_assert(N % (mxfp8_w8a16::kFeatures * kConfig.row_tiles) == 0);
      constexpr size_t kSmemBytes = (kConfig.split == 1 ? kConfig.warps : kConfig.warps + kConfig.split) * kTokens *
                                    kConfig.row_tiles * mxfp8_w8a16::kFeatures * sizeof(float);
      constexpr bool kPdl = kUsePDL && kConfig.pdl;
      auto kernel = mxfp8_w8a16::kernel<
          K,
          N,
          kTokens,
          kConfig.warps,
          kConfig.split,
          kConfig.row_tiles,
          kPdl,
          kConfig.min_ctas>;
      RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
      const dim3 grid(
          N / (mxfp8_w8a16::kFeatures * kConfig.row_tiles) * kConfig.split,
          (m_val + kTokens - 1) / kTokens,
          1);
      LaunchKernel(grid, kConfig.warps * 32, device.unwrap(), kSmemBytes)
          .enable_pdl(kPdl)(
              kernel,
              static_cast<bf16_t*>(out.data_ptr()),
              static_cast<const bf16_t*>(input.data_ptr()),
              static_cast<const fp8_e4m3_t*>(weight.data_ptr()),
              static_cast<const uint32_t*>(scales_u8.data_ptr()),
              m_val);
    };

    if (m_val <= 8) {
      launch.template operator()<8>();
    } else if (m_val <= 16) {
      launch.template operator()<16>();
    } else {
      launch.template operator()<32>();
    }
  }
};

}  // namespace sglang
