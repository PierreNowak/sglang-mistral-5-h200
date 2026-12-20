/*
 * Copyright 2026 SGLang Team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Portable cross-architecture (SM80 / SM90 / SM100 / SM103) CUDA FP8
 * Sparse-MQA K=4 union verify attention kernel + parallel L2-hot merge kernel.
 *
 * Consumes packed union entries `(phys_slot << 4) | mask4` over 528-byte
 * `fp8_ds_mla` KV cache rows `[K0(128) | K1(128) | V0(128) | V1(128) | 4 fp32 scales]`.
 *
 * Portable SM80+ primitives (`cp.async.cg`, `ldmatrix.x4`, `movmatrix.m8n8.trans`,
 * `mma.sync.m16n8k16`) with 2-stage KV pipelining and LPT split scheduling.
 */
#ifndef SGLANG_SPARSE_MQA_FP8_UNION_VERIFY_CUH_
#define SGLANG_SPARSE_MQA_FP8_UNION_VERIFY_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sglang {
namespace sparse_mqa_fp8_union_verify {

using u32 = uint32_t;
using i64 = int64_t;

static constexpr int kKTok = 4;
static constexpr int kHeadDim = 256;
static constexpr int kKvRowBytes = 528;
static constexpr float kPow2_120 = 1329227995784915872903807060280344576.0f;  // 2^120
static constexpr float kLogE2 = 0.6931471805599453f;
static constexpr int kMaxSegs = 8;

__device__ __forceinline__ u32 smem_u32(const void* p) {
  return static_cast<u32>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async_cg_16(u32 dst, const void* src, int src_size) {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(dst), "l"(src), "r"(src_size) : "memory");
#else
  (void)dst;
  (void)src;
  (void)src_size;
  __trap();
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#else
  __trap();
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
#else
  __trap();
#endif
}

__device__ __forceinline__ void ldmatrix_x4(u32& r0, u32& r1, u32& r2, u32& r3, u32 smem_addr) {
#if __CUDA_ARCH__ >= 800
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
#else
  r0 = r1 = r2 = r3 = 0;
  (void)smem_addr;
  __trap();
#endif
}

__device__ __forceinline__ uint4 lds_u32x4(u32 smem_addr) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
               : "r"(smem_addr));
  return r;
}

__device__ __forceinline__ u32 lds_u32(u32 smem_addr) {
  u32 r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(smem_addr));
  return r;
}

__device__ __forceinline__ float lds_f32(u32 smem_addr) {
  float r;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(r) : "r"(smem_addr));
  return r;
}

__device__ __forceinline__ void sts_u32(u32 smem_addr, u32 val) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(smem_addr), "r"(val) : "memory");
}

__device__ __forceinline__ u32 movmatrix_trans_b16(u32 src) {
#if __CUDA_ARCH__ >= 800
  u32 dst;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(dst) : "r"(src));
  return dst;
#else
  (void)src;
  __trap();
  return 0;
#endif
}

__device__ __forceinline__ void
mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ void
mma_m16n8k16_f16(float& d0, float& d1, float& d2, float& d3, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
  __trap();
#endif
}

__device__ __forceinline__ float fast_exp2f(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ u32 make_bf16x2_mul(float scale) {
  __nv_bfloat16 b = __float2bfloat16_rn(scale * kPow2_120);
  uint16_t u = *reinterpret_cast<const uint16_t*>(&b);
  return static_cast<u32>(u) | (static_cast<u32>(u) << 16);
}

__device__ __forceinline__ u32 make_f16x2_splat(float val) {
  __half h = __float2half_rn(val);
  uint16_t u = *reinterpret_cast<const uint16_t*>(&h);
  return static_cast<u32>(u) | (static_cast<u32>(u) << 16);
}

// Portable FP8 e4m3fn -> BF16 dequant (bit-exact for UE8M0 power-of-two scales < 2^8 on SM80+).
__device__ __forceinline__ void deq_fp8x4_to_bf16x2x2(u32 packed4, u32 mul_bf16x2, u32& out_lo, u32& out_hi) {
  u32 t0, t1;
  asm("prmt.b32 %0, %1, 0, 0x1404;" : "=r"(t0) : "r"(packed4));
  asm("prmt.b32 %0, %1, 0, 0x3424;" : "=r"(t1) : "r"(packed4));
  u32 s0 = (t0 >> 4) & 0x07F007F0u;
  u32 s1 = (t1 >> 4) & 0x07F007F0u;
  u32 raw0, raw1;
  asm("lop3.b32 %0, %1, %2, 0x80008000, 0xEC;" : "=r"(raw0) : "r"(t0), "r"(s0));
  asm("lop3.b32 %0, %1, %2, 0x80008000, 0xEC;" : "=r"(raw1) : "r"(t1), "r"(s1));
#if __CUDA_ARCH__ >= 900
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out_lo) : "r"(raw0), "r"(mul_bf16x2));
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out_hi) : "r"(raw1), "r"(mul_bf16x2));
#elif __CUDA_ARCH__ >= 800
  constexpr u32 kNegZero = 0x80008000u;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out_lo) : "r"(raw0), "r"(mul_bf16x2), "r"(kNegZero));
  asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(out_hi) : "r"(raw1), "r"(mul_bf16x2), "r"(kNegZero));
#else
  out_lo = raw0;
  out_hi = raw1;
  __trap();
#endif
}

__device__ __forceinline__ void cvt_fp8x4_to_f16x2x2(u32 packed4, u32& out_lo, u32& out_hi) {
#if __CUDA_ARCH__ >= 890
  const uint16_t lo16 = static_cast<uint16_t>(packed4 & 0xFFFFu);
  const uint16_t hi16 = static_cast<uint16_t>(packed4 >> 16);
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_lo) : "h"(lo16));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_hi) : "h"(hi16));
#else
  out_lo = 0;
  out_hi = 0;
  (void)packed4;
#endif
}

__device__ __forceinline__ u32 mul_f16x2(u32 a, u32 b) {
  u32 r;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ int sw_q_chunk(int row, int c) {
  return c ^ (row & 7);
}

__device__ __forceinline__ int sw_p_chunk_64(int row, int c) {
  return c ^ (row & 7);
}

template <int M, int NUM_P_BUFS>
struct UnionVerifySmem {
  __align__(128) uint4 sK[2][64][16];
  __align__(128) uint4 sV[2][64][16];
  __align__(16) float sScale[2][64][4];
  __align__(16) uint32_t sMask[2][64];
  __align__(128) uint4 sQ[M][32];
  __align__(128) uint4 sP[NUM_P_BUFS][M][8];
  __align__(16) float sRedMax[M][5];
  __align__(16) float sRedSum[M][5];
  __align__(16) float sM[M];
  __align__(16) float sL[M];
  __align__(16) float sAlpha[M];
  __align__(16) float sQScale[M];
  __align__(16) float sVScaleAcc[2];
  __align__(16) float sVScaleNext[2];
  __align__(16) float sVInvNew[2];
  __align__(16) float sVRescale[2];
  __align__(16) int sPs[kMaxSegs + 1];
  int sKBegin;
  int sKEnd;
  int sNTiles;
};

// 2-stage pipelined BLOCK_N=64 Sparse-MQA K=4 union verify attention kernel.
// Grid: (B, num_splits) with LPT split ordering so longer splits (base+1 tiles)
// land on slot 0 of SMs and shorter splits (base tiles) pair onto slot 1.
// H=8 (M=32): ~93 KB SMEM, 2 CTAs/SM. H=16 (M=64): ~111 KB SMEM, 2 CTAs/SM.
template <int H_Q>
__global__ void __launch_bounds__(256, 2) sparse_mqa_fp8_union_verify_attn_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,  // [B*4, H_Q, 256]
    i64 sq_tok,
    i64 sq_h,
    const uint8_t* __restrict__ kv_ptr,  // [num_slots, 528]
    i64 skv_row,
    const int32_t* __restrict__ union_entry,  // [B, R, cap_r]
    i64 su_seg,
    const int32_t* __restrict__ union_count,  // [B, R]
    int num_segs,
    float* __restrict__ mid_out,          // [B, S, M, 256] (if S > 1)
    float* __restrict__ mid_lse,          // [B, S, M]      (log2 domain, if S > 1)
    float* __restrict__ mid_max,          // [B, S, M]      (log2 domain, if S > 1)
    __nv_bfloat16* __restrict__ out_ptr,  // [B*4, H_Q, 256] (if S == 1)
    i64 so_tok,
    i64 so_h,
    float* __restrict__ max_logits_ptr,  // [B*4, H_Q] (if S == 1)
    float* __restrict__ lse_ptr,         // [B*4, H_Q] (if S == 1)
    i64 sl_tok,
    i64 sl_h,
    float sm_scale_log2,
    int num_splits) {
  static_assert(H_Q == 8 || H_Q == 16, "H_Q must be 8 or 16");
  constexpr int BLOCK_N = 64;
  constexpr int M = kKTok * H_Q;
  constexpr int kMTiles = M / 16;            // 2 (H=8) or 4 (H=16)
  constexpr int kMTilesPerWm = kMTiles / 2;  // 1 (H=8) or 2 (H=16)
  constexpr int kNumPBufs = (H_Q == 8) ? 2 : 1;

  extern __shared__ char smem_raw[];
  using Smem = UnionVerifySmem<M, kNumPBufs>;
  Smem& sm = *reinterpret_cast<Smem*>(smem_raw);

  // Grid is (B, num_splits); LPT ordering puts longer splits (base+1 tiles) first
  // so slot 0 of SMs gets base+1 tiles and slot 1 gets base tiles (balanced SM load).
  const int b = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  if (tid == 0) {
    int acc_c = 0;
    sm.sPs[0] = 0;
    const int32_t* cnt_b = union_count + static_cast<i64>(b) * num_segs;
    for (int r = 0; r < num_segs; ++r) {
      acc_c += cnt_b[r];
      sm.sPs[r + 1] = acc_c;
    }
    for (int r = num_segs + 1; r <= kMaxSegs; ++r) {
      sm.sPs[r] = 0x7FFFFFFF;
    }
    const int n_tiles_total = (acc_c + BLOCK_N - 1) >> 6;
    const int base_tiles = n_tiles_total / num_splits;
    const int rem_tiles = n_tiles_total - base_tiles * num_splits;
    const int t_lo = s * base_tiles + min(s, rem_tiles);
    const int n_t = base_tiles + (s < rem_tiles ? 1 : 0);
    sm.sKBegin = t_lo << 6;
    sm.sKEnd = min((t_lo + n_t) << 6, acc_c);
    sm.sNTiles = n_t;
  }
  if (tid < M) {
    sm.sM[tid] = -INFINITY;
    sm.sL[tid] = 0.0f;
  }
  if (tid < 2) {
    sm.sVScaleAcc[tid] = 0.0f;
  }
  __syncthreads();

  if (sm.sNTiles <= 0 || sm.sKBegin >= sm.sKEnd) {
    const int d_base = warp_id * 32;
    if (num_splits == 1) {
      const uint2 z2 = make_uint2(0u, 0u);
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int r0 = mt * 16 + g;
        const int r1 = r0 + 8;
        const int cur_q0 = b * kKTok + (r0 / H_Q);
        const int h0 = r0 % H_Q;
        const int cur_q1 = b * kKTok + (r1 / H_Q);
        const int h1 = r1 % H_Q;
        __nv_bfloat16* o0 = out_ptr + cur_q0 * so_tok + h0 * so_h + d_base;
        __nv_bfloat16* o1 = out_ptr + cur_q1 * so_tok + h1 * so_h + d_base;
        *reinterpret_cast<uint2*>(o0 + 4 * t) = z2;
        *reinterpret_cast<uint2*>(o0 + 16 + 4 * t) = z2;
        *reinterpret_cast<uint2*>(o1 + 4 * t) = z2;
        *reinterpret_cast<uint2*>(o1 + 16 + 4 * t) = z2;
        if (warp_id == 0 && t == 0) {
          lse_ptr[cur_q0 * sl_tok + h0 * sl_h] = INFINITY;
          max_logits_ptr[cur_q0 * sl_tok + h0 * sl_h] = -INFINITY;
          lse_ptr[cur_q1 * sl_tok + h1 * sl_h] = INFINITY;
          max_logits_ptr[cur_q1 * sl_tok + h1 * sl_h] = -INFINITY;
        }
      }
    } else {
      const i64 bs_base = static_cast<i64>(blockIdx.x) * num_splits + static_cast<int>(blockIdx.y);
      if (tid < M) {
        mid_lse[bs_base * M + tid] = -INFINITY;
        mid_max[bs_base * M + tid] = -INFINITY;
      }
    }
    return;
  }

  // Stage Q into sQ with K-matched permutation + swizzle (once per CTA).
  {
    constexpr int kQWork = M * 16;
#pragma unroll
    for (int idx = tid; idx < kQWork; idx += 256) {
      const int t_q = idx & 3;
      const int rs = idx >> 2;
      const int slab = rs & 3;
      const int row = rs >> 2;
      const int cur_q = b * kKTok + (row / H_Q);
      const int h = row % H_Q;
      const __nv_bfloat16* q_row = q_ptr + cur_q * sq_tok + h * sq_h + slab * 64 + t_q * 16;
      const uint4 v0 = *reinterpret_cast<const uint4*>(q_row);
      const uint4 v1 = *reinterpret_cast<const uint4*>(q_row + 8);
      const u32 pairs[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
      const int c_base = slab * 8;
#if __CUDA_ARCH__ >= 890
      float amax = 0.0f;
#pragma unroll
      for (int lc = 0; lc < 8; ++lc) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pairs[lc]);
        const float2 f2 = __bfloat1622float2(b2);
        amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
      }
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
      amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 8));
      const u32 e_bits = __float_as_uint(amax) & 0x7F800000u;
      const float q_scale = (e_bits == 0u) ? 1.0f : __uint_as_float(e_bits);
      const float q_inv = (e_bits == 0u) ? 0.0f : __frcp_rn(q_scale);
      if ((idx & 15) == 0) {
        sm.sQScale[row] = q_scale * sm_scale_log2;
      }
#pragma unroll
      for (int lc = 0; lc < 8; ++lc) {
        const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&pairs[lc]);
        const float2 f2 = __bfloat1622float2(b2);
        const __half2 h2 = __floats2half2_rn(f2.x * q_inv, f2.y * q_inv);
        reinterpret_cast<u32*>(&sm.sQ[row][sw_q_chunk(row, c_base + lc)])[t_q] = *reinterpret_cast<const u32*>(&h2);
      }
#else
#pragma unroll
      for (int lc = 0; lc < 8; ++lc) {
        reinterpret_cast<u32*>(&sm.sQ[row][sw_q_chunk(row, c_base + lc)])[t_q] = pairs[lc];
      }
#endif
    }
  }

  auto issue_tile = [&](int tile_idx, int stage) {
    const int k_warp_base = sm.sKBegin + (tile_idx << 6) + (warp_id << 3);
    const int k_end_loc = sm.sKEnd;
    int my_pk = 0;
    if (lane < 8) {
      const int k = k_warp_base + lane;
      if (k < k_end_loc) {
        int seg = 0;
        int p_off = 0;
        const int p1 = sm.sPs[1];
        const int p2 = sm.sPs[2];
        const int p3 = sm.sPs[3];
        if (k >= p1) {
          seg = 1;
          p_off = p1;
        }
        if (k >= p2) {
          seg = 2;
          p_off = p2;
        }
        if (k >= p3) {
          seg = 3;
          p_off = p3;
        }
        if (num_segs > 4) {
          const int p4 = sm.sPs[4];
          const int p5 = sm.sPs[5];
          const int p6 = sm.sPs[6];
          const int p7 = sm.sPs[7];
          if (k >= p4) {
            seg = 4;
            p_off = p4;
          }
          if (k >= p5) {
            seg = 5;
            p_off = p5;
          }
          if (k >= p6) {
            seg = 6;
            p_off = p6;
          }
          if (k >= p7) {
            seg = 7;
            p_off = p7;
          }
        }
        my_pk = union_entry[(static_cast<i64>(blockIdx.x) * num_segs + seg) * su_seg + (k - p_off)];
      }
    }

    const int my_kv_byte_off = lane * 16;
    const bool is_v_lane = (lane >= 16);
    const int my_c = lane & 15;
    const u32 st_kv_base =
        (is_v_lane ? smem_u32(&sm.sV[stage][warp_id * 8][0]) : smem_u32(&sm.sK[stage][warp_id * 8][0]));
    const u32 st_sc_base = smem_u32(&sm.sScale[stage][warp_id * 8][0]);
    const u32 st_mk_base = smem_u32(&sm.sMask[stage][warp_id * 8]);

#pragma unroll(H_Q == 8 ? 8 : 1)
    for (int it_k = 0; it_k < 8; ++it_k) {
      const int pk = __shfl_sync(0xFFFFFFFFu, my_pk, it_k);
      const bool valid = (pk != 0);
      const uint8_t* row_ptr = kv_ptr + static_cast<i64>(pk >> 4) * skv_row;
      const int src_sz = valid ? 16 : 0;
      const int sw_c = is_v_lane ? (my_c ^ it_k) : (my_c ^ ((it_k & 1) << 2));
      cp_async_cg_16(st_kv_base + static_cast<u32>(it_k * 256 + sw_c * 16), row_ptr + my_kv_byte_off, src_sz);
      if (lane == 0) {
        cp_async_cg_16(st_sc_base + static_cast<u32>(it_k * 16), row_ptr + 512, src_sz);
        sts_u32(st_mk_base + static_cast<u32>(it_k * 4), static_cast<u32>(pk & 0xF));
      }
    }
    cp_async_commit();
  };

  issue_tile(0, 0);

  // PV O accumulators: [kMTiles][4 n8-tiles][4 floats]
  float acc[kMTiles][4][4];
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int n8 = 0; n8 < 4; ++n8) {
      acc[mt][n8][0] = 0.0f;
      acc[mt][n8][1] = 0.0f;
      acc[mt][n8][2] = 0.0f;
      acc[mt][n8][3] = 0.0f;
    }
  }

  const int wm = warp_id >> 2;
  const int wn = warp_id & 3;
  const int qk_n0 = wn * 16;
  const int mat_idx = lane >> 3;
  const int r_in_mat = lane & 7;
  const int pv_vh = warp_id >> 2;
  const int pv_v_scale_idx = 2 + pv_vh;
  const int pv_c0 = warp_id * 2;
  const int my_p_buf = (kNumPBufs == 2) ? pv_vh : 0;
  constexpr u32 kPBufBytes = static_cast<u32>(M * 8 * 16);

  for (int it = 0; it < sm.sNTiles; ++it) {
    const int cur = it & 1;
    const int nxt = cur ^ 1;

    cp_async_wait<0>();
    __syncthreads();
    if (it + 1 < sm.sNTiles) {
      issue_tile(it + 1, nxt);
    }

#if __CUDA_ARCH__ >= 890
    // ==================== SM89+ FP16-MMA QK ====================
    float S0[kMTilesPerWm][2][4];

    if constexpr (kMTilesPerWm == 1) {
      // H=8: software-pipeline next slab K and next ks Q loads across HMMAs.
      const u32 ke0 = smem_u32(&sm.sK[cur][qk_n0 + g][t ^ ((g & 1) << 2)]);
      const u32 ko0 = smem_u32(&sm.sK[cur][qk_n0 + g][(4 + t) ^ ((g & 1) << 2)]);
      float S1[2][4];
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        S0[0][ni][0] = 0.0f;
        S0[0][ni][1] = 0.0f;
        S0[0][ni][2] = 0.0f;
        S0[0][ni][3] = 0.0f;
        S1[ni][0] = 0.0f;
        S1[ni][1] = 0.0f;
        S1[ni][2] = 0.0f;
        S1[ni][3] = 0.0f;
      }
      uint4 kraw0 = lds_u32x4(ke0);
      uint4 kraw1 = lds_u32x4(ke0 + 8u * 256u);
      const int q_row = wm * 16 + ((mat_idx & 1) << 3) + r_in_mat;

#pragma unroll
      for (int slab = 0; slab < 4; ++slab) {
        uint4 nkraw0, nkraw1;
        if (slab < 3) {
          const u32 nbase = ((slab + 1) & 1) ? ko0 : ke0;
          const u32 nhi = ((slab + 1) >= 2) ? 128u : 0u;
          nkraw0 = lds_u32x4(nbase + nhi);
          nkraw1 = lds_u32x4(nbase + nhi + 8u * 256u);
        }
        auto& Sdst = (slab < 2) ? S0[0] : S1;
        u32 a0, a1, a2, a3;
        ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sm.sQ[q_row][sw_q_chunk(q_row, slab * 8 + (mat_idx >> 1))]));
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const u32 kw0 = (ks == 0) ? kraw0.x : (ks == 1) ? kraw0.y : (ks == 2) ? kraw0.z : kraw0.w;
          const u32 kw1 = (ks == 0) ? kraw1.x : (ks == 1) ? kraw1.y : (ks == 2) ? kraw1.z : kraw1.w;
          u32 b0_0, b1_0, b0_1, b1_1;
          cvt_fp8x4_to_f16x2x2(kw0, b0_0, b1_0);
          cvt_fp8x4_to_f16x2x2(kw1, b0_1, b1_1);
          u32 na0, na1, na2, na3;
          if (ks < 3) {
            const int nqc = slab * 8 + (ks + 1) * 2 + (mat_idx >> 1);
            ldmatrix_x4(na0, na1, na2, na3, smem_u32(&sm.sQ[q_row][sw_q_chunk(q_row, nqc)]));
          }
          mma_m16n8k16_f16(Sdst[0][0], Sdst[0][1], Sdst[0][2], Sdst[0][3], a0, a1, a2, a3, b0_0, b1_0);
          mma_m16n8k16_f16(Sdst[1][0], Sdst[1][1], Sdst[1][2], Sdst[1][3], a0, a1, a2, a3, b0_1, b1_1);
          if (ks < 3) {
            a0 = na0;
            a1 = na1;
            a2 = na2;
            a3 = na3;
          }
        }
        if (slab < 3) {
          kraw0 = nkraw0;
          kraw1 = nkraw1;
        }
      }

      const u32 sc_k_cur = smem_u32(&sm.sScale[cur][qk_n0 + 2 * t][0]);
      const u32 mk_cur = smem_u32(&sm.sMask[cur][qk_n0 + 2 * t]);
      const int m_tile = wm;
      const int r0 = m_tile * 16 + g;
      const int r1 = r0 + 8;
      const u32 bit0 = 1u << (2 * m_tile);
      const u32 bit1 = 1u << (2 * m_tile + 1);
      const float qs0 = sm.sQScale[r0];
      const float qs1 = sm.sQScale[r1];
      float rmax0 = -INFINITY;
      float rmax1 = -INFINITY;
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const u32 ma = mk_cur + static_cast<u32>(ni * 32);
        const u32 mk0 = lds_u32(ma);
        const u32 mk1 = lds_u32(ma + 4u);
        const u32 sc_base = sc_k_cur + static_cast<u32>(ni * 128);
        const float sk0_0 = lds_f32(sc_base);
        const float sk1_0 = lds_f32(sc_base + 4u);
        const float sk0_1 = lds_f32(sc_base + 16u);
        const float sk1_1 = lds_f32(sc_base + 20u);
        const float v00 = (S0[0][ni][0] * sk0_0 + S1[ni][0] * sk1_0) * qs0;
        const float v01 = (S0[0][ni][1] * sk0_1 + S1[ni][1] * sk1_1) * qs0;
        const float v10 = (S0[0][ni][2] * sk0_0 + S1[ni][2] * sk1_0) * qs1;
        const float v11 = (S0[0][ni][3] * sk0_1 + S1[ni][3] * sk1_1) * qs1;
        S0[0][ni][0] = (mk0 & bit0) ? v00 : -INFINITY;
        S0[0][ni][1] = (mk1 & bit0) ? v01 : -INFINITY;
        S0[0][ni][2] = (mk0 & bit1) ? v10 : -INFINITY;
        S0[0][ni][3] = (mk1 & bit1) ? v11 : -INFINITY;
        rmax0 = fmaxf(rmax0, fmaxf(S0[0][ni][0], S0[0][ni][1]));
        rmax1 = fmaxf(rmax1, fmaxf(S0[0][ni][2], S0[0][ni][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
      if (t == 0) {
        sm.sRedMax[r0][wn] = rmax0;
        sm.sRedMax[r1][wn] = rmax1;
      }
    } else {
      // H=16: share kraw0/kraw1 across m_loc=0,1 (half LDS.128 & F2FP), combine per ni.
      float S1[2][2][4];
#pragma unroll
      for (int m_loc = 0; m_loc < 2; ++m_loc) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
          S0[m_loc][ni][0] = 0.0f;
          S0[m_loc][ni][1] = 0.0f;
          S0[m_loc][ni][2] = 0.0f;
          S0[m_loc][ni][3] = 0.0f;
          S1[m_loc][ni][0] = 0.0f;
          S1[m_loc][ni][1] = 0.0f;
          S1[m_loc][ni][2] = 0.0f;
          S1[m_loc][ni][3] = 0.0f;
        }
      }
      auto run_h16_slab = [&](int slab, float (&Sdst)[2][2][4]) {
        const u32 kbase = smem_u32(&sm.sK[cur][qk_n0 + g][(((slab & 1) ? 4 : 0) + t) ^ ((g & 1) << 2)]);
        const u32 khi = (slab >= 2) ? 128u : 0u;
        const uint4 kraw0 = lds_u32x4(kbase + khi);
        const uint4 kraw1 = lds_u32x4(kbase + khi + 8u * 256u);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          const u32 kw0 = (ks == 0) ? kraw0.x : (ks == 1) ? kraw0.y : (ks == 2) ? kraw0.z : kraw0.w;
          const u32 kw1 = (ks == 0) ? kraw1.x : (ks == 1) ? kraw1.y : (ks == 2) ? kraw1.z : kraw1.w;
          u32 b0_0, b1_0, b0_1, b1_1;
          cvt_fp8x4_to_f16x2x2(kw0, b0_0, b1_0);
          cvt_fp8x4_to_f16x2x2(kw1, b0_1, b1_1);
          const int q_c = slab * 8 + ks * 2 + (mat_idx >> 1);
#pragma unroll
          for (int m_loc = 0; m_loc < 2; ++m_loc) {
            const int m_tile = wm * 2 + m_loc;
            const int q_row = m_tile * 16 + ((mat_idx & 1) << 3) + r_in_mat;
            u32 a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sm.sQ[q_row][sw_q_chunk(q_row, q_c)]));
            mma_m16n8k16_f16(
                Sdst[m_loc][0][0], Sdst[m_loc][0][1], Sdst[m_loc][0][2], Sdst[m_loc][0][3], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_f16(
                Sdst[m_loc][1][0], Sdst[m_loc][1][1], Sdst[m_loc][1][2], Sdst[m_loc][1][3], a0, a1, a2, a3, b0_1, b1_1);
          }
        }
      };
      run_h16_slab(0, S0);
      run_h16_slab(1, S0);
      run_h16_slab(2, S1);
      run_h16_slab(3, S1);

      const u32 sc_k_cur = smem_u32(&sm.sScale[cur][qk_n0 + 2 * t][0]);
      const u32 mk_cur = smem_u32(&sm.sMask[cur][qk_n0 + 2 * t]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const u32 ma = mk_cur + static_cast<u32>(ni * 32);
        const u32 mk0 = lds_u32(ma);
        const u32 mk1 = lds_u32(ma + 4u);
        const u32 sc_base = sc_k_cur + static_cast<u32>(ni * 128);
        const float sk0_0 = lds_f32(sc_base);
        const float sk1_0 = lds_f32(sc_base + 4u);
        const float sk0_1 = lds_f32(sc_base + 16u);
        const float sk1_1 = lds_f32(sc_base + 20u);
#pragma unroll
        for (int m_loc = 0; m_loc < 2; ++m_loc) {
          const int m_tile = wm * 2 + m_loc;
          const int r0 = m_tile * 16 + g;
          const int r1 = r0 + 8;
          const u32 bit = 1u << m_tile;
          const float qs0 = sm.sQScale[r0];
          const float qs1 = sm.sQScale[r1];
          const float v00 = (S0[m_loc][ni][0] * sk0_0 + S1[m_loc][ni][0] * sk1_0) * qs0;
          const float v01 = (S0[m_loc][ni][1] * sk0_1 + S1[m_loc][ni][1] * sk1_1) * qs0;
          const float v10 = (S0[m_loc][ni][2] * sk0_0 + S1[m_loc][ni][2] * sk1_0) * qs1;
          const float v11 = (S0[m_loc][ni][3] * sk0_1 + S1[m_loc][ni][3] * sk1_1) * qs1;
          S0[m_loc][ni][0] = (mk0 & bit) ? v00 : -INFINITY;
          S0[m_loc][ni][1] = (mk1 & bit) ? v01 : -INFINITY;
          S0[m_loc][ni][2] = (mk0 & bit) ? v10 : -INFINITY;
          S0[m_loc][ni][3] = (mk1 & bit) ? v11 : -INFINITY;
        }
      }
#pragma unroll
      for (int m_loc = 0; m_loc < 2; ++m_loc) {
        const int m_tile = wm * 2 + m_loc;
        const int r0 = m_tile * 16 + g;
        const int r1 = r0 + 8;
        float rmax0 = fmaxf(fmaxf(S0[m_loc][0][0], S0[m_loc][0][1]), fmaxf(S0[m_loc][1][0], S0[m_loc][1][1]));
        float rmax1 = fmaxf(fmaxf(S0[m_loc][0][2], S0[m_loc][0][3]), fmaxf(S0[m_loc][1][2], S0[m_loc][1][3]));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
        rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
        rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
        if (t == 0) {
          sm.sRedMax[r0][wn] = rmax0;
          sm.sRedMax[r1][wn] = rmax1;
        }
      }
    }

    // Per-tile max |sv0|, |sv1| + __frcp_rn in warps 0 & 1 (overlaps with QK->Softmax sync).
    if (warp_id < 2) {
      const int v_col = 2 + warp_id;
      float vmax = fmaxf(fabsf(sm.sScale[cur][lane][v_col]), fabsf(sm.sScale[cur][lane + 32][v_col]));
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
      }
      if (lane == 0) {
        const float v_old = sm.sVScaleAcc[warp_id];
        const float v_new = fmaxf(v_old, vmax);
        const float inv_vn = (v_new > 0.0f) ? __frcp_rn(v_new) : 0.0f;
        sm.sVInvNew[warp_id] = inv_vn;
        sm.sVRescale[warp_id] = (v_old > 0.0f && v_new > 0.0f) ? (v_old * inv_vn) : 0.0f;
        sm.sVScaleNext[warp_id] = v_new;
      }
    }
    __syncthreads();

    // ==================== SM89+ SOFTMAX + P STORE ====================
    const float inv_vn0 = sm.sVInvNew[0];
    const float inv_vn1 = sm.sVInvNew[1];

    float sv0_k0[2], sv0_k1[2], sv1_k0[2], sv1_k1[2];
    if constexpr (kNumPBufs == 2) {
      const u32 sc_k_cur = smem_u32(&sm.sScale[cur][qk_n0 + 2 * t][0]);
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const u32 sc_base = sc_k_cur + static_cast<u32>(ni * 128);
        sv0_k0[ni] = lds_f32(sc_base + 8u) * inv_vn0;
        sv1_k0[ni] = lds_f32(sc_base + 12u) * inv_vn1;
        sv0_k1[ni] = lds_f32(sc_base + 24u) * inv_vn0;
        sv1_k1[ni] = lds_f32(sc_base + 28u) * inv_vn1;
      }
    }

#pragma unroll
    for (int m_loc = 0; m_loc < kMTilesPerWm; ++m_loc) {
      const int m_tile = wm * kMTilesPerWm + m_loc;
      const int r0 = m_tile * 16 + g;
      const int r1 = r0 + 8;

      const float mold0 = sm.sM[r0];
      const float mold1 = sm.sM[r1];
      const float tmax0 =
          fmaxf(fmaxf(sm.sRedMax[r0][0], sm.sRedMax[r0][1]), fmaxf(sm.sRedMax[r0][2], sm.sRedMax[r0][3]));
      const float tmax1 =
          fmaxf(fmaxf(sm.sRedMax[r1][0], sm.sRedMax[r1][1]), fmaxf(sm.sRedMax[r1][2], sm.sRedMax[r1][3]));
      const float mnew0 = fmaxf(mold0, tmax0);
      const float mnew1 = fmaxf(mold1, tmax1);
      const float msafe0 = (mnew0 == -INFINITY) ? 0.0f : mnew0;
      const float msafe1 = (mnew1 == -INFINITY) ? 0.0f : mnew1;

      float rsum0 = 0.0f;
      float rsum1 = 0.0f;
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const float p00 = (S0[m_loc][ni][0] == -INFINITY) ? 0.0f : fast_exp2f(S0[m_loc][ni][0] - msafe0);
        const float p01 = (S0[m_loc][ni][1] == -INFINITY) ? 0.0f : fast_exp2f(S0[m_loc][ni][1] - msafe0);
        const float p10 = (S0[m_loc][ni][2] == -INFINITY) ? 0.0f : fast_exp2f(S0[m_loc][ni][2] - msafe1);
        const float p11 = (S0[m_loc][ni][3] == -INFINITY) ? 0.0f : fast_exp2f(S0[m_loc][ni][3] - msafe1);
        rsum0 += p00 + p01;
        rsum1 += p10 + p11;

        const int pc = wn * 2 + ni;
        const u32 pa0_dst = smem_u32(&sm.sP[0][r0][sw_p_chunk_64(r0, pc)]) + static_cast<u32>(t * 4);
        const u32 pa1_dst = smem_u32(&sm.sP[0][r1][sw_p_chunk_64(r1, pc)]) + static_cast<u32>(t * 4);
        if constexpr (kNumPBufs == 2) {
          const __half2 h0_0 = __floats2half2_rn(p00 * sv0_k0[ni], p01 * sv0_k1[ni]);
          const __half2 h0_1 = __floats2half2_rn(p10 * sv0_k0[ni], p11 * sv0_k1[ni]);
          const __half2 h1_0 = __floats2half2_rn(p00 * sv1_k0[ni], p01 * sv1_k1[ni]);
          const __half2 h1_1 = __floats2half2_rn(p10 * sv1_k0[ni], p11 * sv1_k1[ni]);
          sts_u32(pa0_dst, *reinterpret_cast<const u32*>(&h0_0));
          sts_u32(pa1_dst, *reinterpret_cast<const u32*>(&h0_1));
          sts_u32(pa0_dst + kPBufBytes, *reinterpret_cast<const u32*>(&h1_0));
          sts_u32(pa1_dst + kPBufBytes, *reinterpret_cast<const u32*>(&h1_1));
        } else {
          const __half2 h_0 = __floats2half2_rn(p00, p01);
          const __half2 h_1 = __floats2half2_rn(p10, p11);
          sts_u32(pa0_dst, *reinterpret_cast<const u32*>(&h_0));
          sts_u32(pa1_dst, *reinterpret_cast<const u32*>(&h_1));
        }
      }

      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
      if (t == 0) {
        sm.sRedSum[r0][wn] = rsum0;
        sm.sRedSum[r1][wn] = rsum1;
        if (wn == 0) {
          sm.sAlpha[r0] = (mold0 == -INFINITY) ? 0.0f : fast_exp2f(mold0 - msafe0);
          sm.sAlpha[r1] = (mold1 == -INFINITY) ? 0.0f : fast_exp2f(mold1 - msafe1);
          sm.sM[r0] = mnew0;
          sm.sM[r1] = mnew1;
        }
      }
    }
    __syncthreads();

    if (tid < M) {
      sm.sL[tid] = sm.sL[tid] * sm.sAlpha[tid] + sm.sRedSum[tid][0] + sm.sRedSum[tid][1] + sm.sRedSum[tid][2] +
                   sm.sRedSum[tid][3];
    }
    if (tid < 2) {
      sm.sVScaleAcc[tid] = sm.sVScaleNext[tid];
    }

    // ==================== SM89+ SOFTWARE-PIPELINED FP16-MMA PV ====================
    const float v_rescale = sm.sVRescale[pv_vh];
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const float a0 = sm.sAlpha[mt * 16 + g] * v_rescale;
      const float a1 = sm.sAlpha[mt * 16 + g + 8] * v_rescale;
#pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        acc[mt][n8][0] *= a0;
        acc[mt][n8][1] *= a0;
        acc[mt][n8][2] *= a1;
        acc[mt][n8][3] *= a1;
      }
    }

    const u32 v_base_0 = smem_u32(&sm.sV[cur][g][pv_c0 ^ g]) + static_cast<u32>(t * 4);
    const u32 v_base_1 = smem_u32(&sm.sV[cur][g][(pv_c0 + 1) ^ g]) + static_cast<u32>(t * 4);
    const u32 sc_v_cur = smem_u32(&sm.sScale[cur][g][pv_v_scale_idx]);
    const float inv_vn = (pv_vh == 0) ? inv_vn0 : inv_vn1;

    if constexpr (kMTilesPerWm == 1) {
      // H=8: prefetch next ks V raw loads while running HMMAs.
      u32 vraw0_t = lds_u32(v_base_0);
      u32 vraw0_b = lds_u32(v_base_0 + 2048u);
      u32 vraw1_t = lds_u32(v_base_1);
      u32 vraw1_b = lds_u32(v_base_1 + 2048u);

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        u32 nv0_t, nv0_b, nv1_t, nv1_b;
        if (ks < 3) {
          const u32 nks_off = static_cast<u32>((ks + 1) * 4096);
          nv0_t = lds_u32(v_base_0 + nks_off);
          nv0_b = lds_u32(v_base_0 + nks_off + 2048u);
          nv1_t = lds_u32(v_base_1 + nks_off);
          nv1_b = lds_u32(v_base_1 + nks_off + 2048u);
        }

        u32 t0l, t0h, b0l, b0h, t1l, t1h, b1l, b1h;
        cvt_fp8x4_to_f16x2x2(vraw0_t, t0l, t0h);
        cvt_fp8x4_to_f16x2x2(vraw0_b, b0l, b0h);
        cvt_fp8x4_to_f16x2x2(vraw1_t, t1l, t1h);
        cvt_fp8x4_to_f16x2x2(vraw1_b, b1l, b1h);

        const u32 vb0_0 = movmatrix_trans_b16(t0l);
        const u32 vb1_0 = movmatrix_trans_b16(b0l);
        const u32 vb0_1 = movmatrix_trans_b16(t0h);
        const u32 vb1_1 = movmatrix_trans_b16(b0h);
        const u32 vb0_2 = movmatrix_trans_b16(t1l);
        const u32 vb1_2 = movmatrix_trans_b16(b1l);
        const u32 vb0_3 = movmatrix_trans_b16(t1h);
        const u32 vb1_3 = movmatrix_trans_b16(b1h);

        const int p_c = ks * 2 + (mat_idx >> 1);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          const int p_row = mt * 16 + ((mat_idx & 1) << 3) + r_in_mat;
          u32 pa0, pa1, pa2, pa3;
          ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&sm.sP[my_p_buf][p_row][sw_p_chunk_64(p_row, p_c)]));
          mma_m16n8k16_f16(
              acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], pa0, pa1, pa2, pa3, vb0_0, vb1_0);
          mma_m16n8k16_f16(
              acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], pa0, pa1, pa2, pa3, vb0_1, vb1_1);
          mma_m16n8k16_f16(
              acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], pa0, pa1, pa2, pa3, vb0_2, vb1_2);
          mma_m16n8k16_f16(
              acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], pa0, pa1, pa2, pa3, vb0_3, vb1_3);
        }

        if (ks < 3) {
          vraw0_t = nv0_t;
          vraw0_b = nv0_b;
          vraw1_t = nv1_t;
          vraw1_b = nv1_b;
        }
      }
    } else {
      // H=16: stream V directly per ks.
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const u32 ks_off = static_cast<u32>(ks * 4096);
        const u32 ks_sc_off = static_cast<u32>(ks * 256);
        const u32 vmul_top = make_f16x2_splat(lds_f32(sc_v_cur + ks_sc_off) * inv_vn);
        const u32 vmul_bot = make_f16x2_splat(lds_f32(sc_v_cur + ks_sc_off + 128u) * inv_vn);
        const u32 vraw0_t = lds_u32(v_base_0 + ks_off);
        const u32 vraw0_b = lds_u32(v_base_0 + ks_off + 2048u);
        const u32 vraw1_t = lds_u32(v_base_1 + ks_off);
        const u32 vraw1_b = lds_u32(v_base_1 + ks_off + 2048u);

        u32 t0l, t0h, b0l, b0h, t1l, t1h, b1l, b1h;
        cvt_fp8x4_to_f16x2x2(vraw0_t, t0l, t0h);
        cvt_fp8x4_to_f16x2x2(vraw0_b, b0l, b0h);
        cvt_fp8x4_to_f16x2x2(vraw1_t, t1l, t1h);
        cvt_fp8x4_to_f16x2x2(vraw1_b, b1l, b1h);

        t0l = mul_f16x2(t0l, vmul_top);
        t0h = mul_f16x2(t0h, vmul_top);
        b0l = mul_f16x2(b0l, vmul_bot);
        b0h = mul_f16x2(b0h, vmul_bot);
        t1l = mul_f16x2(t1l, vmul_top);
        t1h = mul_f16x2(t1h, vmul_top);
        b1l = mul_f16x2(b1l, vmul_bot);
        b1h = mul_f16x2(b1h, vmul_bot);

        const u32 vb0_0 = movmatrix_trans_b16(t0l);
        const u32 vb1_0 = movmatrix_trans_b16(b0l);
        const u32 vb0_1 = movmatrix_trans_b16(t0h);
        const u32 vb1_1 = movmatrix_trans_b16(b0h);
        const u32 vb0_2 = movmatrix_trans_b16(t1l);
        const u32 vb1_2 = movmatrix_trans_b16(b1l);
        const u32 vb0_3 = movmatrix_trans_b16(t1h);
        const u32 vb1_3 = movmatrix_trans_b16(b1h);

        const int p_c = ks * 2 + (mat_idx >> 1);
#pragma unroll
        for (int mt = 0; mt < kMTiles; ++mt) {
          const int p_row = mt * 16 + ((mat_idx & 1) << 3) + r_in_mat;
          u32 pa0, pa1, pa2, pa3;
          ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&sm.sP[my_p_buf][p_row][sw_p_chunk_64(p_row, p_c)]));
          mma_m16n8k16_f16(
              acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], pa0, pa1, pa2, pa3, vb0_0, vb1_0);
          mma_m16n8k16_f16(
              acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], pa0, pa1, pa2, pa3, vb0_1, vb1_1);
          mma_m16n8k16_f16(
              acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], pa0, pa1, pa2, pa3, vb0_2, vb1_2);
          mma_m16n8k16_f16(
              acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], pa0, pa1, pa2, pa3, vb0_3, vb1_3);
        }
      }
    }

#else
    // ==================== SM80 PORTABLE BF16-MMA FALLBACK ====================
    float S[kMTilesPerWm][2][4];
#pragma unroll
    for (int m_loc = 0; m_loc < kMTilesPerWm; ++m_loc) {
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        S[m_loc][ni][0] = 0.0f;
        S[m_loc][ni][1] = 0.0f;
        S[m_loc][ni][2] = 0.0f;
        S[m_loc][ni][3] = 0.0f;
      }
    }

    u32 kmul_k0[2], kmul_k1[2];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const int kn = qk_n0 + ni * 8 + g;
      kmul_k0[ni] = make_bf16x2_mul(sm.sScale[cur][kn][0]);
      kmul_k1[ni] = make_bf16x2_mul(sm.sScale[cur][kn][1]);
    }

#pragma unroll
    for (int slab = 0; slab < 4; ++slab) {
      const u32 kbase = smem_u32(&sm.sK[cur][qk_n0 + g][(((slab & 1) ? 4 : 0) + t) ^ ((g & 1) << 2)]);
      const u32 khi = (slab >= 2) ? 128u : 0u;
      const uint4 kraw0 = lds_u32x4(kbase + khi);
      const uint4 kraw1 = lds_u32x4(kbase + khi + 8u * 256u);
      const u32 km0 = (slab < 2) ? kmul_k0[0] : kmul_k1[0];
      const u32 km1 = (slab < 2) ? kmul_k0[1] : kmul_k1[1];

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const u32 kw0 = (ks == 0) ? kraw0.x : (ks == 1) ? kraw0.y : (ks == 2) ? kraw0.z : kraw0.w;
        const u32 kw1 = (ks == 0) ? kraw1.x : (ks == 1) ? kraw1.y : (ks == 2) ? kraw1.z : kraw1.w;
        u32 b0_0, b1_0, b0_1, b1_1;
        deq_fp8x4_to_bf16x2x2(kw0, km0, b0_0, b1_0);
        deq_fp8x4_to_bf16x2x2(kw1, km1, b0_1, b1_1);
        const int q_c = slab * 8 + ks * 2 + (mat_idx >> 1);
#pragma unroll
        for (int m_loc = 0; m_loc < kMTilesPerWm; ++m_loc) {
          const int m_tile = wm * kMTilesPerWm + m_loc;
          const int q_row = m_tile * 16 + ((mat_idx & 1) << 3) + r_in_mat;
          u32 a0, a1, a2, a3;
          ldmatrix_x4(a0, a1, a2, a3, smem_u32(&sm.sQ[q_row][sw_q_chunk(q_row, q_c)]));
          mma_m16n8k16_bf16(S[m_loc][0][0], S[m_loc][0][1], S[m_loc][0][2], S[m_loc][0][3], a0, a1, a2, a3, b0_0, b1_0);
          mma_m16n8k16_bf16(S[m_loc][1][0], S[m_loc][1][1], S[m_loc][1][2], S[m_loc][1][3], a0, a1, a2, a3, b0_1, b1_1);
        }
      }
    }

    u32 m_k0[2], m_k1[2];
    const u32 mk_cur = smem_u32(&sm.sMask[cur][qk_n0 + 2 * t]);
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
      const u32 ma = mk_cur + static_cast<u32>(ni * 32);
      m_k0[ni] = lds_u32(ma);
      m_k1[ni] = lds_u32(ma + 4u);
    }

#pragma unroll
    for (int m_loc = 0; m_loc < kMTilesPerWm; ++m_loc) {
      const int m_tile = wm * kMTilesPerWm + m_loc;
      const int r0 = m_tile * 16 + g;
      const int r1 = r0 + 8;
      const int tok0 = (H_Q == 8) ? (2 * m_tile) : m_tile;
      const int tok1 = (H_Q == 8) ? (2 * m_tile + 1) : m_tile;
      const u32 bit0 = 1u << tok0;
      const u32 bit1 = 1u << tok1;
      float rmax0 = -INFINITY, rmax1 = -INFINITY;
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        S[m_loc][ni][0] = (m_k0[ni] & bit0) ? (S[m_loc][ni][0] * sm_scale_log2) : -INFINITY;
        S[m_loc][ni][1] = (m_k1[ni] & bit0) ? (S[m_loc][ni][1] * sm_scale_log2) : -INFINITY;
        S[m_loc][ni][2] = (m_k0[ni] & bit1) ? (S[m_loc][ni][2] * sm_scale_log2) : -INFINITY;
        S[m_loc][ni][3] = (m_k1[ni] & bit1) ? (S[m_loc][ni][3] * sm_scale_log2) : -INFINITY;
        rmax0 = fmaxf(rmax0, fmaxf(S[m_loc][ni][0], S[m_loc][ni][1]));
        rmax1 = fmaxf(rmax1, fmaxf(S[m_loc][ni][2], S[m_loc][ni][3]));
      }
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 1));
      rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xFFFFFFFFu, rmax0, 2));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 1));
      rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xFFFFFFFFu, rmax1, 2));
      if (t == 0) {
        sm.sRedMax[r0][wn] = rmax0;
        sm.sRedMax[r1][wn] = rmax1;
      }
    }
    __syncthreads();

#pragma unroll
    for (int m_loc = 0; m_loc < kMTilesPerWm; ++m_loc) {
      const int m_tile = wm * kMTilesPerWm + m_loc;
      const int r0 = m_tile * 16 + g;
      const int r1 = r0 + 8;
      const float mold0 = sm.sM[r0];
      const float mold1 = sm.sM[r1];
      const float tmax0 =
          fmaxf(fmaxf(sm.sRedMax[r0][0], sm.sRedMax[r0][1]), fmaxf(sm.sRedMax[r0][2], sm.sRedMax[r0][3]));
      const float tmax1 =
          fmaxf(fmaxf(sm.sRedMax[r1][0], sm.sRedMax[r1][1]), fmaxf(sm.sRedMax[r1][2], sm.sRedMax[r1][3]));
      const float mnew0 = fmaxf(mold0, tmax0);
      const float mnew1 = fmaxf(mold1, tmax1);
      const float msafe0 = (mnew0 == -INFINITY) ? 0.0f : mnew0;
      const float msafe1 = (mnew1 == -INFINITY) ? 0.0f : mnew1;
      float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const float p00 = (S[m_loc][ni][0] == -INFINITY) ? 0.0f : fast_exp2f(S[m_loc][ni][0] - msafe0);
        const float p01 = (S[m_loc][ni][1] == -INFINITY) ? 0.0f : fast_exp2f(S[m_loc][ni][1] - msafe0);
        const float p10 = (S[m_loc][ni][2] == -INFINITY) ? 0.0f : fast_exp2f(S[m_loc][ni][2] - msafe1);
        const float p11 = (S[m_loc][ni][3] == -INFINITY) ? 0.0f : fast_exp2f(S[m_loc][ni][3] - msafe1);
        rsum0 += p00 + p01;
        rsum1 += p10 + p11;
        const __nv_bfloat162 b2_0 = __floats2bfloat162_rn(p00, p01);
        const __nv_bfloat162 b2_1 = __floats2bfloat162_rn(p10, p11);
        const int pc = wn * 2 + ni;
        const u32 pa0_dst = smem_u32(&sm.sP[0][r0][sw_p_chunk_64(r0, pc)]) + static_cast<u32>(t * 4);
        const u32 pa1_dst = smem_u32(&sm.sP[0][r1][sw_p_chunk_64(r1, pc)]) + static_cast<u32>(t * 4);
        sts_u32(pa0_dst, *reinterpret_cast<const u32*>(&b2_0));
        sts_u32(pa1_dst, *reinterpret_cast<const u32*>(&b2_1));
        if constexpr (kNumPBufs == 2) {
          sts_u32(pa0_dst + kPBufBytes, *reinterpret_cast<const u32*>(&b2_0));
          sts_u32(pa1_dst + kPBufBytes, *reinterpret_cast<const u32*>(&b2_1));
        }
      }
      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xFFFFFFFFu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xFFFFFFFFu, rsum1, 2);
      if (t == 0) {
        sm.sRedSum[r0][wn] = rsum0;
        sm.sRedSum[r1][wn] = rsum1;
        if (wn == 0) {
          sm.sAlpha[r0] = (mold0 == -INFINITY) ? 0.0f : fast_exp2f(mold0 - msafe0);
          sm.sAlpha[r1] = (mold1 == -INFINITY) ? 0.0f : fast_exp2f(mold1 - msafe1);
          sm.sM[r0] = mnew0;
          sm.sM[r1] = mnew1;
        }
      }
    }
    __syncthreads();

    if (tid < M) {
      sm.sL[tid] = sm.sL[tid] * sm.sAlpha[tid] + sm.sRedSum[tid][0] + sm.sRedSum[tid][1] + sm.sRedSum[tid][2] +
                   sm.sRedSum[tid][3];
    }

#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const float a0 = sm.sAlpha[mt * 16 + g];
      const float a1 = sm.sAlpha[mt * 16 + g + 8];
#pragma unroll
      for (int n8 = 0; n8 < 4; ++n8) {
        acc[mt][n8][0] *= a0;
        acc[mt][n8][1] *= a0;
        acc[mt][n8][2] *= a1;
        acc[mt][n8][3] *= a1;
      }
    }

    const u32 v_base_0 = smem_u32(&sm.sV[cur][g][pv_c0 ^ g]) + static_cast<u32>(t * 4);
    const u32 v_base_1 = smem_u32(&sm.sV[cur][g][(pv_c0 + 1) ^ g]) + static_cast<u32>(t * 4);
    const u32 sc_v_cur = smem_u32(&sm.sScale[cur][g][pv_v_scale_idx]);

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
      const u32 ks_off = static_cast<u32>(ks * 4096);
      const u32 ks_sc_off = static_cast<u32>(ks * 256);
      const u32 vmul_top = make_bf16x2_mul(lds_f32(sc_v_cur + ks_sc_off));
      const u32 vmul_bot = make_bf16x2_mul(lds_f32(sc_v_cur + ks_sc_off + 128u));
      const u32 vraw0_t = lds_u32(v_base_0 + ks_off);
      const u32 vraw0_b = lds_u32(v_base_0 + ks_off + 2048u);
      const u32 vraw1_t = lds_u32(v_base_1 + ks_off);
      const u32 vraw1_b = lds_u32(v_base_1 + ks_off + 2048u);
      u32 t0l, t0h, b0l, b0h, t1l, t1h, b1l, b1h;
      deq_fp8x4_to_bf16x2x2(vraw0_t, vmul_top, t0l, t0h);
      deq_fp8x4_to_bf16x2x2(vraw0_b, vmul_bot, b0l, b0h);
      deq_fp8x4_to_bf16x2x2(vraw1_t, vmul_top, t1l, t1h);
      deq_fp8x4_to_bf16x2x2(vraw1_b, vmul_bot, b1l, b1h);
      const u32 vb0_0 = movmatrix_trans_b16(t0l);
      const u32 vb1_0 = movmatrix_trans_b16(b0l);
      const u32 vb0_1 = movmatrix_trans_b16(t0h);
      const u32 vb1_1 = movmatrix_trans_b16(b0h);
      const u32 vb0_2 = movmatrix_trans_b16(t1l);
      const u32 vb1_2 = movmatrix_trans_b16(b1l);
      const u32 vb0_3 = movmatrix_trans_b16(t1h);
      const u32 vb1_3 = movmatrix_trans_b16(b1h);
      const int p_c = ks * 2 + (mat_idx >> 1);
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
        const int p_row = mt * 16 + ((mat_idx & 1) << 3) + r_in_mat;
        u32 pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, smem_u32(&sm.sP[my_p_buf][p_row][sw_p_chunk_64(p_row, p_c)]));
        mma_m16n8k16_bf16(acc[mt][0][0], acc[mt][0][1], acc[mt][0][2], acc[mt][0][3], pa0, pa1, pa2, pa3, vb0_0, vb1_0);
        mma_m16n8k16_bf16(acc[mt][1][0], acc[mt][1][1], acc[mt][1][2], acc[mt][1][3], pa0, pa1, pa2, pa3, vb0_1, vb1_1);
        mma_m16n8k16_bf16(acc[mt][2][0], acc[mt][2][1], acc[mt][2][2], acc[mt][2][3], pa0, pa1, pa2, pa3, vb0_2, vb1_2);
        mma_m16n8k16_bf16(acc[mt][3][0], acc[mt][3][1], acc[mt][3][2], acc[mt][3][3], pa0, pa1, pa2, pa3, vb0_3, vb1_3);
      }
    }
#endif
  }
  __syncthreads();

  // ==================== EPILOGUE ====================
  const int d_base = warp_id * 32;
#if __CUDA_ARCH__ >= 890
  const float v_final_scale = sm.sVScaleAcc[pv_vh];
#else
  const float v_final_scale = 1.0f;
#endif

  if (num_splits == 1) {
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const int r0 = mt * 16 + g;
      const int r1 = r0 + 8;
      const float l0 = sm.sL[r0];
      const float l1 = sm.sL[r1];
      const bool v0 = (l0 > 0.0f);
      const bool v1 = (l1 > 0.0f);
      const float inv0 = v0 ? (v_final_scale * __frcp_rn(l0)) : 0.0f;
      const float inv1 = v1 ? (v_final_scale * __frcp_rn(l1)) : 0.0f;

      const int cur_q0 = static_cast<int>(blockIdx.x) * kKTok + (r0 / H_Q);
      const int h0 = r0 % H_Q;
      const int cur_q1 = static_cast<int>(blockIdx.x) * kKTok + (r1 / H_Q);
      const int h1 = r1 % H_Q;
      __nv_bfloat16* o0 = out_ptr + cur_q0 * so_tok + h0 * so_h + d_base;
      __nv_bfloat16* o1 = out_ptr + cur_q1 * so_tok + h1 * so_h + d_base;

#pragma unroll
      for (int ch = 0; ch < 2; ++ch) {
        const __nv_bfloat162 b0_lo =
            __floats2bfloat162_rn(acc[mt][ch * 2 + 0][0] * inv0, acc[mt][ch * 2 + 0][1] * inv0);
        const __nv_bfloat162 b0_hi =
            __floats2bfloat162_rn(acc[mt][ch * 2 + 1][0] * inv0, acc[mt][ch * 2 + 1][1] * inv0);
        const __nv_bfloat162 b1_lo =
            __floats2bfloat162_rn(acc[mt][ch * 2 + 0][2] * inv1, acc[mt][ch * 2 + 0][3] * inv1);
        const __nv_bfloat162 b1_hi =
            __floats2bfloat162_rn(acc[mt][ch * 2 + 1][2] * inv1, acc[mt][ch * 2 + 1][3] * inv1);
        *reinterpret_cast<uint2*>(o0 + ch * 16 + 4 * t) =
            make_uint2(*reinterpret_cast<const u32*>(&b0_lo), *reinterpret_cast<const u32*>(&b0_hi));
        *reinterpret_cast<uint2*>(o1 + ch * 16 + 4 * t) =
            make_uint2(*reinterpret_cast<const u32*>(&b1_lo), *reinterpret_cast<const u32*>(&b1_hi));
      }

      if (warp_id == 0 && t == 0) {
        const float m0 = sm.sM[r0];
        const float m1 = sm.sM[r1];
        const i64 lo0 = cur_q0 * sl_tok + h0 * sl_h;
        const i64 lo1 = cur_q1 * sl_tok + h1 * sl_h;
        lse_ptr[lo0] = v0 ? (m0 + __log2f(l0)) * kLogE2 : INFINITY;
        max_logits_ptr[lo0] = v0 ? m0 * kLogE2 : -INFINITY;
        lse_ptr[lo1] = v1 ? (m1 + __log2f(l1)) * kLogE2 : INFINITY;
        max_logits_ptr[lo1] = v1 ? m1 * kLogE2 : -INFINITY;
      }
    }
    return;
  }

  const i64 bs_base = static_cast<i64>(blockIdx.x) * num_splits + static_cast<int>(blockIdx.y);
  float* mo_bs = mid_out + bs_base * (M * kHeadDim);
  float* ml_bs = mid_lse + bs_base * M;
  float* mm_bs = mid_max + bs_base * M;

#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
    const int r0 = mt * 16 + g;
    const int r1 = r0 + 8;
    const float l0 = sm.sL[r0];
    const float l1 = sm.sL[r1];
    const bool v0 = (l0 > 0.0f);
    const bool v1 = (l1 > 0.0f);
    const float inv0 = v0 ? (v_final_scale * __frcp_rn(l0)) : 0.0f;
    const float inv1 = v1 ? (v_final_scale * __frcp_rn(l1)) : 0.0f;
    float* mo0 = mo_bs + r0 * kHeadDim + d_base;
    float* mo1 = mo_bs + r1 * kHeadDim + d_base;

#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      *reinterpret_cast<float4*>(mo0 + ch * 16 + 4 * t) = make_float4(
          acc[mt][ch * 2 + 0][0] * inv0,
          acc[mt][ch * 2 + 0][1] * inv0,
          acc[mt][ch * 2 + 1][0] * inv0,
          acc[mt][ch * 2 + 1][1] * inv0);
      *reinterpret_cast<float4*>(mo1 + ch * 16 + 4 * t) = make_float4(
          acc[mt][ch * 2 + 0][2] * inv1,
          acc[mt][ch * 2 + 0][3] * inv1,
          acc[mt][ch * 2 + 1][2] * inv1,
          acc[mt][ch * 2 + 1][3] * inv1);
    }

    if (warp_id == 0 && t == 0) {
      const float m0 = sm.sM[r0];
      const float m1 = sm.sM[r1];
      ml_bs[r0] = v0 ? (m0 + __log2f(l0)) : -INFINITY;
      mm_bs[r0] = v0 ? m0 : -INFINITY;
      ml_bs[r1] = v1 ? (m1 + __log2f(l1)) : -INFINITY;
      mm_bs[r1] = v1 ? m1 : -INFINITY;
    }
  }
}

// High-parallelism L2-hot CUDA merge kernel.
// STRIPES = 2 (128 threads/CTA, 1 row/CTA -> 1024-4096 CTAs for high occupancy when bs > 8)
// STRIPES = 4 (256 threads/CTA, 1 row/CTA -> 4 split-stripes for low-batch latency when bs <= 8).
template <int H_Q, int STRIPES>
__global__ void __launch_bounds__(STRIPES * 64, 4) sparse_mqa_union_merge_kernel(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_lse,
    const float* __restrict__ mid_max,
    __nv_bfloat16* __restrict__ out_ptr,
    i64 so_tok,
    i64 so_h,
    float* __restrict__ max_logits_ptr,
    float* __restrict__ lse_ptr,
    i64 sl_tok,
    i64 sl_h,
    int num_splits) {
  constexpr int M = kKTok * H_Q;
  constexpr int kMaxSplits = 64;
  __shared__ float sW[kMaxSplits];
  __shared__ float sInvW;
  __shared__ float4 sPart[STRIPES][64];

  const int r = blockIdx.x;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const i64 b_split_base = static_cast<i64>(b) * num_splits;

  if (tid < 32) {
    const int lane = tid;
    float lmax = -INFINITY;
    float mmax = -INFINITY;
    float sl0 = -INFINITY;
    float sl1 = -INFINITY;
    if (lane < num_splits) {
      const i64 idx0 = (b_split_base + lane) * M + r;
      sl0 = mid_lse[idx0];
      lmax = sl0;
      mmax = mid_max[idx0];
    }
    if (lane + 32 < num_splits) {
      const i64 idx1 = (b_split_base + lane + 32) * M + r;
      sl1 = mid_lse[idx1];
      lmax = fmaxf(lmax, sl1);
      mmax = fmaxf(mmax, mid_max[idx1]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
      mmax = fmaxf(mmax, __shfl_xor_sync(0xFFFFFFFFu, mmax, off));
    }
    const bool has_valid = (lmax > -INFINITY);
    const float safe_max = has_valid ? lmax : 0.0f;
    float w0 = (lane < num_splits && sl0 > -INFINITY) ? fast_exp2f(sl0 - safe_max) : 0.0f;
    float w1 = (lane + 32 < num_splits && sl1 > -INFINITY) ? fast_exp2f(sl1 - safe_max) : 0.0f;
    if (lane < num_splits) sW[lane] = w0;
    if (lane + 32 < num_splits) sW[lane + 32] = w1;
    float wsum = w0 + w1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    }
    if (lane == 0) {
      const bool ok = (wsum > 0.0f);
      sInvW = ok ? __frcp_rn(wsum) : 0.0f;
      const int cur_q = b * kKTok + (r / H_Q);
      const int h = r % H_Q;
      const i64 lo = cur_q * sl_tok + h * sl_h;
      lse_ptr[lo] = ok ? (safe_max + __log2f(wsum)) * kLogE2 : INFINITY;
      max_logits_ptr[lo] = ok ? mmax * kLogE2 : -INFINITY;
    }
  }
  __syncthreads();

  const int stripe = tid >> 6;
  const int d4 = tid & 63;
  const int d_off = d4 * 4;
  const float inv_w = sInvW;
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (inv_w > 0.0f) {
    const float* row_base = mid_out + (b_split_base * M + r) * kHeadDim + d_off;
    const i64 sp_stride = static_cast<i64>(M) * kHeadDim;
#pragma unroll 4
    for (int sp = stripe; sp < num_splits; sp += STRIPES) {
      const float w = sW[sp];
      if (w > 0.0f) {
        const float4 tv = *reinterpret_cast<const float4*>(row_base + sp * sp_stride);
        acc.x += w * tv.x;
        acc.y += w * tv.y;
        acc.z += w * tv.z;
        acc.w += w * tv.w;
      }
    }
  }
  sPart[stripe][d4] = acc;
  __syncthreads();
  if (stripe == 0) {
    float4 tot = sPart[0][d4];
#pragma unroll
    for (int st = 1; st < STRIPES; ++st) {
      const float4 p = sPart[st][d4];
      tot.x += p.x;
      tot.y += p.y;
      tot.z += p.z;
      tot.w += p.w;
    }
    const __nv_bfloat162 b_lo = __floats2bfloat162_rn(tot.x * inv_w, tot.y * inv_w);
    const __nv_bfloat162 b_hi = __floats2bfloat162_rn(tot.z * inv_w, tot.w * inv_w);
    const int cur_q = b * kKTok + (r / H_Q);
    const int h = r % H_Q;
    *reinterpret_cast<uint2*>(out_ptr + cur_q * so_tok + h * so_h + d_off) =
        make_uint2(*reinterpret_cast<const u32*>(&b_lo), *reinterpret_cast<const u32*>(&b_hi));
  }
}

// 4-row-per-CTA merge kernel for large batches (bs * M > 1024, e.g. H=16 B=64).
template <int H_Q>
__global__ void __launch_bounds__(256, 4) sparse_mqa_union_merge_4row_kernel(
    const float* __restrict__ mid_out,
    const float* __restrict__ mid_lse,
    const float* __restrict__ mid_max,
    __nv_bfloat16* __restrict__ out_ptr,
    i64 so_tok,
    i64 so_h,
    float* __restrict__ max_logits_ptr,
    float* __restrict__ lse_ptr,
    i64 sl_tok,
    i64 sl_h,
    int num_splits) {
  constexpr int M = kKTok * H_Q;
  constexpr int kMaxSplits = 64;
  __shared__ float sW[4][kMaxSplits];
  __shared__ float sInvW[4];

  const int r_base = blockIdx.x * 4;
  const int b = blockIdx.y;
  const int tid = threadIdx.x;
  const i64 b_split_base = static_cast<i64>(b) * num_splits;

  if (tid < 128) {
    const int rl = tid >> 5;
    const int lane = tid & 31;
    const int r = r_base + rl;
    float lmax = -INFINITY;
    float mmax = -INFINITY;
    float sl0 = -INFINITY;
    float sl1 = -INFINITY;
    if (lane < num_splits) {
      const i64 idx0 = (b_split_base + lane) * M + r;
      sl0 = mid_lse[idx0];
      lmax = sl0;
      mmax = mid_max[idx0];
    }
    if (lane + 32 < num_splits) {
      const i64 idx1 = (b_split_base + lane + 32) * M + r;
      sl1 = mid_lse[idx1];
      lmax = fmaxf(lmax, sl1);
      mmax = fmaxf(mmax, mid_max[idx1]);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      lmax = fmaxf(lmax, __shfl_xor_sync(0xFFFFFFFFu, lmax, off));
      mmax = fmaxf(mmax, __shfl_xor_sync(0xFFFFFFFFu, mmax, off));
    }
    const bool has_valid = (lmax > -INFINITY);
    const float safe_max = has_valid ? lmax : 0.0f;
    float w0 = (lane < num_splits && sl0 > -INFINITY) ? fast_exp2f(sl0 - safe_max) : 0.0f;
    float w1 = (lane + 32 < num_splits && sl1 > -INFINITY) ? fast_exp2f(sl1 - safe_max) : 0.0f;
    if (lane < num_splits) sW[rl][lane] = w0;
    if (lane + 32 < num_splits) sW[rl][lane + 32] = w1;
    float wsum = w0 + w1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
    }
    if (lane == 0) {
      const bool ok = (wsum > 0.0f);
      sInvW[rl] = ok ? __frcp_rn(wsum) : 0.0f;
      const int cur_q = b * kKTok + (r / H_Q);
      const int h = r % H_Q;
      const i64 lo = cur_q * sl_tok + h * sl_h;
      lse_ptr[lo] = ok ? (safe_max + __log2f(wsum)) * kLogE2 : INFINITY;
      max_logits_ptr[lo] = ok ? mmax * kLogE2 : -INFINITY;
    }
  }
  __syncthreads();

  const int rl = tid >> 6;
  const int d_off = (tid & 63) * 4;
  const int r = r_base + rl;
  const float inv_w = sInvW[rl];
  float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (inv_w > 0.0f) {
    const float* row_base = mid_out + (b_split_base * M + r) * kHeadDim + d_off;
    const i64 sp_stride = static_cast<i64>(M) * kHeadDim;
#pragma unroll 4
    for (int sp = 0; sp < num_splits; ++sp) {
      const float w = sW[rl][sp];
      if (w > 0.0f) {
        const float4 tv = *reinterpret_cast<const float4*>(row_base + sp * sp_stride);
        acc.x += w * tv.x;
        acc.y += w * tv.y;
        acc.z += w * tv.z;
        acc.w += w * tv.w;
      }
    }
  }
  const __nv_bfloat162 b_lo = __floats2bfloat162_rn(acc.x * inv_w, acc.y * inv_w);
  const __nv_bfloat162 b_hi = __floats2bfloat162_rn(acc.z * inv_w, acc.w * inv_w);
  const int cur_q = b * kKTok + (r / H_Q);
  const int h = r % H_Q;
  *reinterpret_cast<uint2*>(out_ptr + cur_q * so_tok + h * so_h + d_off) =
      make_uint2(*reinterpret_cast<const u32*>(&b_lo), *reinterpret_cast<const u32*>(&b_hi));
}

__global__ void deq_fp8_e4m3_test_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    uint16_t* __restrict__ out_bf16_u16,
    int num_scales) {
  const int s_idx = blockIdx.x;
  const int tid = threadIdx.x;
  if (s_idx >= num_scales || tid >= 64) return;
  const u32 mul = make_bf16x2_mul(scales[s_idx]);
  const u32 packed4 = reinterpret_cast<const u32*>(codes)[tid];
  u32 lo, hi;
  deq_fp8x4_to_bf16x2x2(packed4, mul, lo, hi);
  u32* dst = reinterpret_cast<u32*>(out_bf16_u16 + static_cast<i64>(s_idx) * 256);
  dst[tid * 2 + 0] = lo;
  dst[tid * 2 + 1] = hi;
}

template <int H_Q>
inline void configure_union_verify_smem_for_h() {
  static bool configured[32] = {};
  constexpr int M = kKTok * H_Q;
  constexpr int kNumPBufs = (H_Q == 8) ? 2 : 1;
  int dev = 0;
  CHECK_CUDA(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 32 && !configured[dev]) {
    CHECK_CUDA(cudaFuncSetAttribute(
        sparse_mqa_fp8_union_verify_attn_kernel<H_Q>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        sizeof(UnionVerifySmem<M, kNumPBufs>)));
    configured[dev] = true;
  }
}

template <int H_Q>
inline void launch_attn_and_merge(
    const __nv_bfloat16* q_ptr,
    i64 sq_tok,
    i64 sq_h,
    const uint8_t* kv_ptr,
    i64 skv_row,
    const int32_t* union_entry,
    i64 su_seg,
    const int32_t* union_count,
    int num_segs,
    float* mid_out,
    float* mid_lse,
    float* mid_max,
    __nv_bfloat16* out_ptr,
    i64 so_tok,
    i64 so_h,
    float* max_logits_ptr,
    float* lse_ptr,
    i64 sl_tok,
    i64 sl_h,
    float sm_scale_log2,
    int num_splits,
    int bs,
    cudaStream_t stream) {
  constexpr int M = kKTok * H_Q;
  constexpr int kNumPBufs = (H_Q == 8) ? 2 : 1;
  constexpr int kSmemBytes = sizeof(UnionVerifySmem<M, kNumPBufs>);
  configure_union_verify_smem_for_h<H_Q>();
  // Grid (bs, num_splits) for wave-balanced SM scheduling across all splits.
  dim3 grid(bs, num_splits);
  sparse_mqa_fp8_union_verify_attn_kernel<H_Q><<<grid, 256, kSmemBytes, stream>>>(
      q_ptr,
      sq_tok,
      sq_h,
      kv_ptr,
      skv_row,
      union_entry,
      su_seg,
      union_count,
      num_segs,
      mid_out,
      mid_lse,
      mid_max,
      out_ptr,
      so_tok,
      so_h,
      max_logits_ptr,
      lse_ptr,
      sl_tok,
      sl_h,
      sm_scale_log2,
      num_splits);
  CHECK_CUDA(cudaGetLastError());

  if (num_splits > 1) {
    if (bs <= 8) {
      dim3 mgrid(M, bs);
      sparse_mqa_union_merge_kernel<H_Q, 4><<<mgrid, 256, 0, stream>>>(
          mid_out, mid_lse, mid_max, out_ptr, so_tok, so_h, max_logits_ptr, lse_ptr, sl_tok, sl_h, num_splits);
    } else if (bs * M <= 1024) {
      dim3 mgrid(M, bs);
      sparse_mqa_union_merge_kernel<H_Q, 2><<<mgrid, 128, 0, stream>>>(
          mid_out, mid_lse, mid_max, out_ptr, so_tok, so_h, max_logits_ptr, lse_ptr, sl_tok, sl_h, num_splits);
    } else {
      dim3 mgrid(M / 4, bs);
      sparse_mqa_union_merge_4row_kernel<H_Q><<<mgrid, 256, 0, stream>>>(
          mid_out, mid_lse, mid_max, out_ptr, so_tok, so_h, max_logits_ptr, lse_ptr, sl_tok, sl_h, num_splits);
    }
    CHECK_CUDA(cudaGetLastError());
  }
}

inline void
run_deq_fp8_test(tvm::ffi::TensorView codes, tvm::ffi::TensorView scales, tvm::ffi::TensorView out_bf16_u16) {
  const int num_scales = static_cast<int>(scales.size(0));
  cudaStream_t stream =
      static_cast<cudaStream_t>(TVMFFIEnvGetStream(codes.device().device_type, codes.device().device_id));
  deq_fp8_e4m3_test_kernel<<<num_scales, 64, 0, stream>>>(
      static_cast<const uint8_t*>(codes.data_ptr()),
      static_cast<const float*>(scales.data_ptr()),
      static_cast<uint16_t*>(out_bf16_u16.data_ptr()),
      num_scales);
  CHECK_CUDA(cudaGetLastError());
}

inline void run_union_verify_fwd(
    tvm::ffi::TensorView q,
    tvm::ffi::TensorView kv,
    tvm::ffi::TensorView union_entry,
    tvm::ffi::TensorView union_count,
    tvm::ffi::TensorView mid_out,
    tvm::ffi::TensorView mid_lse,
    tvm::ffi::TensorView mid_max,
    tvm::ffi::TensorView out,
    tvm::ffi::TensorView max_logits,
    tvm::ffi::TensorView lse,
    double sm_scale_log2,
    int64_t num_splits_in) {
  CHECK_HOST(q.dtype().code == kDLBfloat && q.dtype().bits == 16) << "q must be bfloat16";
  CHECK_HOST(out.dtype().code == kDLBfloat && out.dtype().bits == 16) << "out must be bfloat16";
  CHECK_HOST(kv.dtype().code == kDLUInt && kv.dtype().bits == 8) << "kv must be uint8";
  CHECK_HOST(union_entry.dtype().code == kDLInt && union_entry.dtype().bits == 32) << "union_entry must be int32";
  CHECK_HOST(union_count.dtype().code == kDLInt && union_count.dtype().bits == 32) << "union_count must be int32";
  CHECK_HOST(max_logits.dtype().code == kDLFloat && max_logits.dtype().bits == 32) << "max_logits must be float32";
  CHECK_HOST(lse.dtype().code == kDLFloat && lse.dtype().bits == 32) << "lse must be float32";
  CHECK_HOST(q.ndim() == 3 && q.size(2) == kHeadDim && q.stride(2) == 1) << "q must be [T, H, 256] contiguous on dim 2";
  CHECK_HOST(kv.ndim() == 3 && kv.size(1) == 1 && kv.size(2) == kKvRowBytes && kv.stride(2) == 1)
      << "kv must be [num_slots, 1, 528] uint8";
  CHECK_HOST(union_entry.ndim() == 3 && union_entry.stride(2) == 1) << "union_entry must be [B, R, cap_r] int32";
  CHECK_HOST(union_count.ndim() == 2 && union_count.stride(1) == 1) << "union_count must be [B, R] int32";
  const int bs = static_cast<int>(union_entry.size(0));
  const int num_segs = static_cast<int>(union_entry.size(1));
  const int h_q = static_cast<int>(q.size(1));
  const int num_splits = static_cast<int>(num_splits_in);
  CHECK_HOST(num_segs >= 1 && num_segs <= kMaxSegs) << "num_segs must be in [1, 8]";
  CHECK_HOST(union_entry.stride(0) == static_cast<int64_t>(num_segs) * union_entry.stride(1))
      << "union_entry dim 0 must be contiguous over num_segs";
  CHECK_HOST(union_count.size(0) == bs && union_count.size(1) == num_segs && union_count.stride(0) == num_segs)
      << "union_count must be contiguous [B, R]";
  CHECK_HOST(q.size(0) == bs * kKTok) << "q.size(0) must be 4 * B";
  CHECK_HOST(h_q == 8 || h_q == 16) << "h_q must be 8 or 16";
  CHECK_HOST(
      out.ndim() == 3 && out.size(0) == q.size(0) && out.size(1) == h_q && out.size(2) == kHeadDim &&
      out.stride(2) == 1)
      << "out shape/stride mismatch";
  CHECK_HOST(
      max_logits.ndim() == 2 && max_logits.size(0) == q.size(0) && max_logits.size(1) == h_q && lse.ndim() == 2 &&
      lse.size(0) == q.size(0) && lse.size(1) == h_q && max_logits.stride(0) == lse.stride(0) &&
      max_logits.stride(1) == lse.stride(1))
      << "max_logits/lse shape/stride mismatch";
  CHECK_HOST(num_splits >= 1 && num_splits <= 64) << "num_splits must be in [1, 64]";
  if (num_splits > 1) {
    const int64_t m_rows = static_cast<int64_t>(kKTok) * h_q;
    CHECK_HOST(
        mid_out.dtype().code == kDLFloat && mid_out.dtype().bits == 32 && mid_out.is_contiguous() &&
        mid_out.numel() >= static_cast<int64_t>(bs) * num_splits * m_rows * kHeadDim)
        << "mid_out buffer too small or non-contiguous";
    CHECK_HOST(
        mid_lse.dtype().code == kDLFloat && mid_lse.dtype().bits == 32 && mid_lse.is_contiguous() &&
        mid_lse.numel() >= static_cast<int64_t>(bs) * num_splits * m_rows)
        << "mid_lse buffer too small or non-contiguous";
    CHECK_HOST(
        mid_max.dtype().code == kDLFloat && mid_max.dtype().bits == 32 && mid_max.is_contiguous() &&
        mid_max.numel() >= static_cast<int64_t>(bs) * num_splits * m_rows)
        << "mid_max buffer too small or non-contiguous";
  }
  CHECK_HOST(reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0 && kv.stride(0) % 16 == 0)
      << "kv must be 16-byte aligned";
  if (bs <= 0) return;

  cudaStream_t stream = static_cast<cudaStream_t>(TVMFFIEnvGetStream(q.device().device_type, q.device().device_id));

  const auto* q_ptr = static_cast<const __nv_bfloat16*>(q.data_ptr());
  const auto* kv_ptr = static_cast<const uint8_t*>(kv.data_ptr());
  const auto* ue_ptr = static_cast<const int32_t*>(union_entry.data_ptr());
  const auto* uc_ptr = static_cast<const int32_t*>(union_count.data_ptr());
  auto* mo_ptr = static_cast<float*>(mid_out.data_ptr());
  auto* ml_ptr = static_cast<float*>(mid_lse.data_ptr());
  auto* mm_ptr = static_cast<float*>(mid_max.data_ptr());
  auto* o_ptr = static_cast<__nv_bfloat16*>(out.data_ptr());
  auto* max_ptr = static_cast<float*>(max_logits.data_ptr());
  auto* lse_p = static_cast<float*>(lse.data_ptr());
  const float scale_f = static_cast<float>(sm_scale_log2);

  if (h_q == 8) {
    launch_attn_and_merge<8>(
        q_ptr,
        q.stride(0),
        q.stride(1),
        kv_ptr,
        kv.stride(0),
        ue_ptr,
        union_entry.stride(1),
        uc_ptr,
        num_segs,
        mo_ptr,
        ml_ptr,
        mm_ptr,
        o_ptr,
        out.stride(0),
        out.stride(1),
        max_ptr,
        lse_p,
        lse.stride(0),
        lse.stride(1),
        scale_f,
        num_splits,
        bs,
        stream);
  } else {
    launch_attn_and_merge<16>(
        q_ptr,
        q.stride(0),
        q.stride(1),
        kv_ptr,
        kv.stride(0),
        ue_ptr,
        union_entry.stride(1),
        uc_ptr,
        num_segs,
        mo_ptr,
        ml_ptr,
        mm_ptr,
        o_ptr,
        out.stride(0),
        out.stride(1),
        max_ptr,
        lse_p,
        lse.stride(0),
        lse.stride(1),
        scale_f,
        num_splits,
        bs,
        stream);
  }
}

}  // namespace sparse_mqa_fp8_union_verify
}  // namespace sglang

#endif  // SGLANG_SPARSE_MQA_FP8_UNION_VERIFY_CUH_
