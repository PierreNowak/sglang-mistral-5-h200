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
 * SM90 CUDA kernels for Gated Delta Product (GDP) speculative verify
 * (read-only state replay) and all-layer commit replay fold.
 *
 * Design:
 * - SIMT verify (SUB=8 or SUB=4): parallel warps normalize T * N_HH key vectors
 *   and T query vectors once per CTA into shared memory, then sweep V rows with
 *   128-byte coalesced float4 loads and exact FP32 Householder recurrence.
 * - WY/UT Tensor-Core verify (v2): V_TILE=V with thread-private cp.async S0
 *   ring, k-permutation pi, 2 __syncthreads on P=16, and FP32 output epilogue.
 * - Commit replay fold (v2): 2-row interleaved bit-exact FP32 SIMT fold with
 *   thread-private cp.async ring and optional radix track snapshot.
 */
#ifndef SGLANG_SM90_GDP_VERIFY_REPLAY_CUH_
#define SGLANG_SM90_GDP_VERIFY_REPLAY_CUH_

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace sglang {
namespace sm90_gdp_verify {

static constexpr float kL2NormEps = 1e-6f;
static constexpr float kFp32Tiny = 1.17549435e-38f;
static constexpr int kMaxCommitSteps = 16;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ __nv_bfloat16
clamp_decay_bf16(__nv_bfloat16 a_raw, float a_log_val, float dt_b, float g_clamp_value) {
  if (g_clamp_value > 0.0f) {
    const float bound = expm1f(g_clamp_value * expf(-a_log_val));
    const float upper = logf(fmaxf(bound, kFp32Tiny)) - dt_b;
    const float af = __bfloat162float(a_raw);
    if (af == af && af > upper) {
      return __float2bfloat16(upper);
    }
  }
  return a_raw;
}

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, m);
  }
  return v;
}

template <int kSub>
__device__ __forceinline__ float subwarp_sum(float v) {
#pragma unroll
  for (int m = kSub / 2; m >= 1; m >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, m);
  }
  return v;
}

__device__ __forceinline__ float4 load_bf16x4_f32(const __nv_bfloat16* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&u.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&u.y);
  const float2 fa = __bfloat1622float2(a);
  const float2 fb = __bfloat1622float2(b);
  return make_float4(fa.x, fa.y, fb.x, fb.y);
}

template <int kTSteps, int kNHh, int kVTile, int kWarps, int kSub>
__global__ void gdp_verify_readonly_kernel(
    const __nv_bfloat16* __restrict__ q_ptr,
    const __nv_bfloat16* __restrict__ rk_ptr,
    const __nv_bfloat16* __restrict__ rv_ptr,
    const __nv_bfloat16* __restrict__ a_ptr,
    const __nv_bfloat16* __restrict__ b_ptr,
    __nv_bfloat16* __restrict__ ra_ptr,
    __nv_bfloat16* __restrict__ rb_ptr,
    const float* __restrict__ a_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const float* __restrict__ ssm_ptr,
    const int* __restrict__ init_idx_ptr,
    const int* __restrict__ inter_idx_ptr,
    __nv_bfloat16* __restrict__ out_ptr,
    int64_t sq_b,
    int64_t sq_t,
    int64_t sq_h,
    int64_t srk_r,
    int64_t srk_t,
    int64_t srk_n,
    int64_t srk_h,
    int64_t srv_r,
    int64_t srv_t,
    int64_t srv_n,
    int64_t srv_h,
    int64_t sa_b,
    int64_t sa_t,
    int64_t sb_b,
    int64_t sb_t,
    int64_t sb_n,
    int64_t sra_r,
    int64_t sra_t,
    int64_t srb_r,
    int64_t srb_t,
    int64_t srb_n,
    int64_t ss_slot,
    int64_t ss_h,
    int64_t ss_v,
    int64_t so_b,
    int64_t so_t,
    int64_t so_h,
    float scale,
    float g_clamp_value,
    bool pdl_trigger) {
  pdl_wait();
  const int v_blk = blockIdx.x;
  const int hid = blockIdx.y;
  const int bid = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int init_slot = init_idx_ptr[bid];
  const int inter_row = inter_idx_ptr[bid];
  if (init_slot < 0 || inter_row < 0) {
    if (pdl_trigger) pdl_launch_dependents();
    for (int idx = tid; idx < kTSteps * kVTile; idx += kWarps * 32) {
      const int t = idx / kVTile;
      const int vr = v_blk * kVTile + (idx % kVTile);
      out_ptr
          [static_cast<int64_t>(bid) * so_b + static_cast<int64_t>(t) * so_t + static_cast<int64_t>(hid) * so_h + vr] =
              __float2bfloat16(0.0f);
    }
    return;
  }

  __shared__ float sm_k[kTSteps][kNHh][128];
  __shared__ float sm_q[kTSteps][128];
  __shared__ float sm_alpha[kTSteps];
  __shared__ float sm_beta[kTSteps][kNHh];

  const float neg_exp_a = -expf(a_log_ptr[hid]);
  const float dt_b = dt_bias_ptr[hid];
  const bool is_first_vblk = (v_blk == 0);

  for (int vec_id = warp; vec_id < kTSteps * kNHh; vec_id += kWarps) {
    const int t = vec_id / kNHh;
    const int s = vec_id % kNHh;
    float4 kv = load_bf16x4_f32(
        rk_ptr + static_cast<int64_t>(inter_row) * srk_r + static_cast<int64_t>(t) * srk_t +
        static_cast<int64_t>(s) * srk_n + static_cast<int64_t>(hid) * srk_h + lane * 4);
    const float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
    const float inv_k = rsqrtf(warp_sum32(kk) + kL2NormEps);
    kv.x *= inv_k;
    kv.y *= inv_k;
    kv.z *= inv_k;
    kv.w *= inv_k;
    *reinterpret_cast<float4*>(&sm_k[t][s][lane * 4]) = kv;
    if (lane == 0) {
      const __nv_bfloat16 b_raw = b_ptr
          [static_cast<int64_t>(bid) * sb_b + static_cast<int64_t>(t) * sb_t + static_cast<int64_t>(s) * sb_n + hid];
      if (is_first_vblk) {
        rb_ptr
            [static_cast<int64_t>(inter_row) * srb_r + static_cast<int64_t>(t) * srb_t +
             static_cast<int64_t>(s) * srb_n + hid] = b_raw;
      }
      sm_beta[t][s] = 1.0f / (1.0f + expf(-__bfloat162float(b_raw)));
    }
  }
  for (int t = warp; t < kTSteps; t += kWarps) {
    float4 qv = load_bf16x4_f32(
        q_ptr + static_cast<int64_t>(bid) * sq_b + static_cast<int64_t>(t) * sq_t + static_cast<int64_t>(hid) * sq_h +
        lane * 4);
    const float qq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    const float inv_q = rsqrtf(warp_sum32(qq) + kL2NormEps) * scale;
    qv.x *= inv_q;
    qv.y *= inv_q;
    qv.z *= inv_q;
    qv.w *= inv_q;
    *reinterpret_cast<float4*>(&sm_q[t][lane * 4]) = qv;
    if (lane == 0) {
      const __nv_bfloat16 a_raw = clamp_decay_bf16(
          a_ptr[static_cast<int64_t>(bid) * sa_b + static_cast<int64_t>(t) * sa_t + hid],
          a_log_ptr[hid],
          dt_b,
          g_clamp_value);
      if (is_first_vblk) {
        ra_ptr[static_cast<int64_t>(inter_row) * sra_r + static_cast<int64_t>(t) * sra_t + hid] = a_raw;
      }
      const float x = __bfloat162float(a_raw) + dt_b;
      const float sp = x > 20.0f ? x : log1pf(expf(x));
      sm_alpha[t] = expf(neg_exp_a * sp);
    }
  }
  __syncthreads();
  if (pdl_trigger) pdl_launch_dependents();

  constexpr int kNVec = 32 / kSub;
  constexpr int kNumGrps = (kWarps * 32) / kSub;
  constexpr int kRowsPerGrp = kVTile / kNumGrps;
  const int gid = tid / kSub;
  const int glane = tid % kSub;
  const float* s_head = ssm_ptr + static_cast<int64_t>(init_slot) * ss_slot + static_cast<int64_t>(hid) * ss_h;

#pragma unroll 1
  for (int r_idx = 0; r_idx < kRowsPerGrp; ++r_idx) {
    const int v_row = v_blk * kVTile + gid + r_idx * kNumGrps;
    const float* s_row = s_head + static_cast<int64_t>(v_row) * ss_v;
    float4 st[kNVec];
#pragma unroll
    for (int j = 0; j < kNVec; ++j) {
      st[j] = *reinterpret_cast<const float4*>(s_row + (j * kSub + glane) * 4);
    }
#pragma unroll
    for (int t = 0; t < kTSteps; ++t) {
      const float alpha = sm_alpha[t];
#pragma unroll
      for (int j = 0; j < kNVec; ++j) {
        st[j].x *= alpha;
        st[j].y *= alpha;
        st[j].z *= alpha;
        st[j].w *= alpha;
      }
#pragma unroll
      for (int s = 0; s < kNHh; ++s) {
        float d = 0.0f;
        float4 kv[kNVec];
#pragma unroll
        for (int j = 0; j < kNVec; ++j) {
          kv[j] = *reinterpret_cast<const float4*>(&sm_k[t][s][(j * kSub + glane) * 4]);
          d = fmaf(st[j].x, kv[j].x, d);
          d = fmaf(st[j].y, kv[j].y, d);
          d = fmaf(st[j].z, kv[j].z, d);
          d = fmaf(st[j].w, kv[j].w, d);
        }
        const float kv_mem = subwarp_sum<kSub>(d);
        const float v_val =
            __bfloat162float(rv_ptr
                                 [static_cast<int64_t>(inter_row) * srv_r + static_cast<int64_t>(t) * srv_t +
                                  static_cast<int64_t>(s) * srv_n + static_cast<int64_t>(hid) * srv_h + v_row]);
        const float delta = (v_val - kv_mem) * sm_beta[t][s];
#pragma unroll
        for (int j = 0; j < kNVec; ++j) {
          st[j].x = fmaf(delta, kv[j].x, st[j].x);
          st[j].y = fmaf(delta, kv[j].y, st[j].y);
          st[j].z = fmaf(delta, kv[j].z, st[j].z);
          st[j].w = fmaf(delta, kv[j].w, st[j].w);
        }
      }
      float od = 0.0f;
#pragma unroll
      for (int j = 0; j < kNVec; ++j) {
        const float4 qv = *reinterpret_cast<const float4*>(&sm_q[t][(j * kSub + glane) * 4]);
        od = fmaf(st[j].x, qv.x, od);
        od = fmaf(st[j].y, qv.y, od);
        od = fmaf(st[j].z, qv.z, od);
        od = fmaf(st[j].w, qv.w, od);
      }
      const float ov = subwarp_sum<kSub>(od);
      if (glane == 0) {
        out_ptr
            [static_cast<int64_t>(bid) * so_b + static_cast<int64_t>(t) * so_t + static_cast<int64_t>(hid) * so_h +
             v_row] = __float2bfloat16(ov);
      }
    }
  }
}

__device__ __forceinline__ void st_f4_cs(float* p, float4 v) {
  asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};" : : "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ uint32_t wy_f32x2_to_bf16x2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void wy_mma_m16n8k16_bf16(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1,
    float c0,
    float c1,
    float c2,
    float c3) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint64_t wy_make_evict_first_policy() {
  uint64_t policy;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
  return policy;
}

__device__ __forceinline__ void wy_cp_async_16B_ca(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.ca.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void wy_cp_async_16B_cg(void* smem_ptr, const void* gmem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void wy_cp_async_16B_cg_hint(void* smem_ptr, const void* gmem_ptr, uint64_t cache_policy) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(smem_addr),
      "l"(gmem_ptr),
      "l"(cache_policy));
}

__device__ __forceinline__ void wy_cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void wy_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ void
wy_ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

__device__ __forceinline__ void
wy_ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
  uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(smem_addr));
}

__device__ __forceinline__ void wy_split_f32x2_hilo(float a, float b, uint32_t& hi_out, uint32_t& lo_out) {
  __nv_bfloat162 hi2 = __floats2bfloat162_rn(a, b);
  float2 hf = __bfloat1622float2(hi2);
  __nv_bfloat162 lo2 = __floats2bfloat162_rn(a - hf.x, b - hf.y);
  hi_out = *reinterpret_cast<const uint32_t*>(&hi2);
  lo_out = *reinterpret_cast<const uint32_t*>(&lo2);
}

__device__ __forceinline__ float wy_select4(int idx, float v0, float v1, float v2, float v3) {
  const float a = (idx == 0) ? v0 : v1;
  const float b = (idx == 2) ? v2 : v3;
  return (idx < 2) ? a : b;
}

__device__ __forceinline__ uint2 ld_u2_ca_vol(const void* p) {
  uint2 r;
  asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
  return r;
}

__device__ __forceinline__ float ld_f32_nc_vol(const float* p) {
  float r;
  asm volatile("ld.global.nc.f32 %0, [%1];\n" : "=f"(r) : "l"(p));
  return r;
}

__device__ __forceinline__ __nv_bfloat16 ld_bf16_nc_vol(const __nv_bfloat16* p) {
  uint16_t r;
  asm volatile("ld.global.nc.u16 %0, [%1];\n" : "=h"(r) : "l"(p));
  return *reinterpret_cast<__nv_bfloat16*>(&r);
}

// 2-row interleaved bit-exact FP32 SIMT commit replay fold with thread-private cp.async ring.
// Preserves exact lane<->K mapping, subwarp_sum<8> XOR reduction order, and per-row FP32
// arithmetic sequence (including HAS_TRACK snapshot) for bit-identical committed states.
template <int kNHh, int kVTile, bool kHasTrack, int kMaxT = kMaxCommitSteps>
__global__ void __launch_bounds__(128, 7) gdp_commit_replay_fold_v2_kernel(
    float* __restrict__ ssm_ptr,
    const __nv_bfloat16* __restrict__ rk_ptr,
    const __nv_bfloat16* __restrict__ rv_ptr,
    const __nv_bfloat16* __restrict__ ra_ptr,
    const __nv_bfloat16* __restrict__ rb_ptr,
    const float* __restrict__ a_log_ptr,
    const float* __restrict__ dt_bias_ptr,
    const int* __restrict__ state_idx_ptr,
    const int* __restrict__ src_idx_ptr,
    const int* __restrict__ last_step_ptr,
    const int* __restrict__ track_idx_ptr,
    const int* __restrict__ track_step_ptr,
    int64_t ss_l,
    int64_t ss_slot,
    int64_t ss_h,
    int64_t ss_v,
    int64_t srk_l,
    int64_t srk_r,
    int64_t srk_t,
    int64_t srk_n,
    int64_t srk_h,
    int64_t srv_l,
    int64_t srv_r,
    int64_t srv_t,
    int64_t srv_n,
    int64_t srv_h,
    int64_t sra_l,
    int64_t sra_r,
    int64_t sra_t,
    int64_t srb_l,
    int64_t srb_r,
    int64_t srb_t,
    int64_t srb_n,
    int64_t sal_l,
    int64_t sdb_l,
    int64_t s_state_b,
    int64_t s_src_b,
    int64_t s_last_b,
    int64_t s_track_b,
    int64_t s_tstep_b,
    int H,
    int max_steps) {
  pdl_wait();
  constexpr int kWarps = 4;
  constexpr int kSub = 8;
  constexpr int kR = 2;
  constexpr int kRounds = kVTile / 32;  // 2 for V=64, 4 for V=128

  const int v_blk = blockIdx.x;
  const int bid = blockIdx.y;
  const int i_hl = blockIdx.z;
  const int i_layer = i_hl / H;
  const int hid = i_hl % H;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int sw = tid >> 3;  // 0..15 subwarp
  const int l8 = tid & 7;   // 0..7 lane within subwarp

  const int state_slot = state_idx_ptr[static_cast<int64_t>(bid) * s_state_b];
  if (state_slot < 0) return;
  const int inter_row = src_idx_ptr[static_cast<int64_t>(bid) * s_src_b];
  if (inter_row < 0) return;
  int n_commit = last_step_ptr[static_cast<int64_t>(bid) * s_last_b] + 1;
  if (n_commit <= 0) return;
  if (n_commit > max_steps) n_commit = max_steps;
  if (n_commit > kMaxT) n_commit = kMaxT;

  const int track_slot = kHasTrack ? track_idx_ptr[static_cast<int64_t>(bid) * s_track_b] : -1;
  const int track_step = kHasTrack ? track_step_ptr[static_cast<int64_t>(bid) * s_tstep_b] : -1;

  extern __shared__ char smem_raw[];
  // Fixed compile-time byte offsets from smem_raw to avoid holding 5 base pointers.
  constexpr size_t kOffK = 16 * kR * 4 * 8 * sizeof(float4);  // 16 KB (D=1 ring)
  constexpr size_t kOffV = kOffK + static_cast<size_t>(kMaxT) * kNHh * 128 * sizeof(float);
  constexpr size_t kOffAlpha = kOffV + static_cast<size_t>(kMaxT) * kNHh * kVTile * sizeof(__nv_bfloat16);
  constexpr size_t kOffBeta = kOffAlpha + static_cast<size_t>(kMaxT) * sizeof(float);

  auto ring_slot = [&](int i_row, int c) -> float4* {
    return reinterpret_cast<float4*>(smem_raw) + (((sw * kR + i_row) * 4 + c) * 8 + l8);
  };
  auto sm_k_ptr = [&]() -> float* { return reinterpret_cast<float*>(smem_raw + kOffK); };
  auto sm_v_ptr = [&]() -> __nv_bfloat16* { return reinterpret_cast<__nv_bfloat16*>(smem_raw + kOffV); };
  auto sm_alpha_ptr = [&]() -> float* { return reinterpret_cast<float*>(smem_raw + kOffAlpha); };
  auto sm_beta_ptr = [&]() -> float* { return reinterpret_cast<float*>(smem_raw + kOffBeta); };

  float* ssm_layer = ssm_ptr + static_cast<int64_t>(i_layer) * ss_l;
  float* s_head = ssm_layer + static_cast<int64_t>(state_slot) * ss_slot + static_cast<int64_t>(hid) * ss_h;
  float* t_head = (kHasTrack && track_slot >= 0)
                      ? (ssm_layer + static_cast<int64_t>(track_slot) * ss_slot + static_cast<int64_t>(hid) * ss_h)
                      : nullptr;
  const int v_base = v_blk * kVTile;

  auto issue_round = [&](int r) {
    const int row0 = v_base + 32 * r + 2 * sw;
    const float* sr0 = s_head + static_cast<int64_t>(row0) * ss_v;
    const float* sr1 = sr0 + ss_v;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      wy_cp_async_16B_cg(ring_slot(0, c), sr0 + (c * kSub + l8) * 4);
      wy_cp_async_16B_cg(ring_slot(1, c), sr1 + (c * kSub + l8) * 4);
    }
    wy_cp_async_commit();
  };

  // Issue S0 round 0 BEFORE k/v staging so DRAM loads overlap staging latency.
  issue_round(0);

  // Stage normalized K (fp32), V (bf16), beta (fp32), alpha (fp32) - exact same arithmetic as v1.
  const float neg_exp_a = -expf(a_log_ptr[static_cast<int64_t>(i_layer) * sal_l + hid]);
  const float dt_b = dt_bias_ptr[static_cast<int64_t>(i_layer) * sdb_l + hid];

  const __nv_bfloat16* rk_base = rk_ptr + static_cast<int64_t>(i_layer) * srk_l +
                                 static_cast<int64_t>(inter_row) * srk_r + static_cast<int64_t>(hid) * srk_h;
  const __nv_bfloat16* rv_base = rv_ptr + static_cast<int64_t>(i_layer) * srv_l +
                                 static_cast<int64_t>(inter_row) * srv_r + static_cast<int64_t>(hid) * srv_h + v_base;
  const __nv_bfloat16* ra_base =
      ra_ptr + static_cast<int64_t>(i_layer) * sra_l + static_cast<int64_t>(inter_row) * sra_r + hid;
  const __nv_bfloat16* rb_base =
      rb_ptr + static_cast<int64_t>(i_layer) * srb_l + static_cast<int64_t>(inter_row) * srb_r + hid;

  // Parallel pre-issue of all rk/rv/rb loads for this warp (collapses 3 serial DRAM RTTs into 1!).
  if constexpr (kMaxT == 4 && kNHh == 3) {
    const int n_vecs = n_commit * kNHh;
    uint2 rk_buf[3];
    uint2 rv_buf128[3];
    __nv_bfloat162 rv_buf64[3];
    __nv_bfloat16 rb_buf[3];
#pragma unroll
    for (int vi = 0; vi < 3; ++vi) {
      const int vec_id = warp + vi * kWarps;
      if (vec_id < n_vecs) {
        const int t = vec_id / kNHh;
        const int s = vec_id % kNHh;
        rk_buf[vi] = *reinterpret_cast<const uint2*>(
            rk_base + static_cast<int64_t>(t) * srk_t + static_cast<int64_t>(s) * srk_n + lane * 4);
        if constexpr (kVTile == 128) {
          rv_buf128[vi] = *reinterpret_cast<const uint2*>(
              rv_base + static_cast<int64_t>(t) * srv_t + static_cast<int64_t>(s) * srv_n + lane * 4);
        } else {
          rv_buf64[vi] = *reinterpret_cast<const __nv_bfloat162*>(
              rv_base + static_cast<int64_t>(t) * srv_t + static_cast<int64_t>(s) * srv_n + lane * 2);
        }
        if (lane == 0) {
          rb_buf[vi] = rb_base[static_cast<int64_t>(t) * srb_t + static_cast<int64_t>(s) * srb_n];
        }
      }
    }
    __nv_bfloat16 ra_raw{};
    if (warp == 0 && lane < n_commit) {
      ra_raw = ra_base[static_cast<int64_t>(lane) * sra_t];
    }
#pragma unroll
    for (int vi = 0; vi < 3; ++vi) {
      const int vec_id = warp + vi * kWarps;
      if (vec_id < n_vecs) {
        const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk_buf[vi].x));
        const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&rk_buf[vi].y));
        float4 kv = make_float4(fa.x, fa.y, fb.x, fb.y);
        const float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        const float inv_k = rsqrtf(warp_sum32(kk) + kL2NormEps);
        kv.x *= inv_k;
        kv.y *= inv_k;
        kv.z *= inv_k;
        kv.w *= inv_k;
        *reinterpret_cast<float4*>(sm_k_ptr() + vec_id * 128 + lane * 4) = kv;
        if constexpr (kVTile == 128) {
          *reinterpret_cast<uint2*>(sm_v_ptr() + vec_id * kVTile + lane * 4) = rv_buf128[vi];
        } else {
          *reinterpret_cast<__nv_bfloat162*>(sm_v_ptr() + vec_id * kVTile + lane * 2) = rv_buf64[vi];
        }
        if (lane == 0) {
          sm_beta_ptr()[vec_id] = 1.0f / (1.0f + expf(-__bfloat162float(rb_buf[vi])));
        }
      }
    }
    if (warp == 0 && lane < n_commit) {
      const float x = __bfloat162float(ra_raw) + dt_b;
      const float sp = x > 20.0f ? x : log1pf(expf(x));
      sm_alpha_ptr()[lane] = expf(neg_exp_a * sp);
    }
  } else {
    for (int vec_id = warp; vec_id < n_commit * kNHh; vec_id += kWarps) {
      const int t = vec_id / kNHh;
      const int s = vec_id % kNHh;
      float4 kv =
          load_bf16x4_f32(rk_base + static_cast<int64_t>(t) * srk_t + static_cast<int64_t>(s) * srk_n + lane * 4);
      const float kk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
      const float inv_k = rsqrtf(warp_sum32(kk) + kL2NormEps);
      kv.x *= inv_k;
      kv.y *= inv_k;
      kv.z *= inv_k;
      kv.w *= inv_k;
      *reinterpret_cast<float4*>(sm_k_ptr() + vec_id * 128 + lane * 4) = kv;
      if constexpr (kVTile == 128) {
        *reinterpret_cast<uint2*>(sm_v_ptr() + vec_id * kVTile + lane * 4) = *reinterpret_cast<const uint2*>(
            rv_base + static_cast<int64_t>(t) * srv_t + static_cast<int64_t>(s) * srv_n + lane * 4);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(sm_v_ptr() + vec_id * kVTile + lane * 2) =
            *reinterpret_cast<const __nv_bfloat162*>(
                rv_base + static_cast<int64_t>(t) * srv_t + static_cast<int64_t>(s) * srv_n + lane * 2);
      }
      if (lane == 0) {
        sm_beta_ptr()[vec_id] =
            1.0f / (1.0f + expf(-__bfloat162float(
                               rb_base[static_cast<int64_t>(t) * srb_t + static_cast<int64_t>(s) * srb_n])));
      }
    }
    if (warp == 0 && lane < n_commit) {
      const float x = __bfloat162float(ra_base[static_cast<int64_t>(lane) * sra_t]) + dt_b;
      const float sp = x > 20.0f ? x : log1pf(expf(x));
      sm_alpha_ptr()[lane] = expf(neg_exp_a * sp);
    }
  }
  __syncthreads();

#pragma unroll 1
  for (int r = 0; r < kRounds; ++r) {
    wy_cp_async_wait<0>();

    float4 st0[4], st1[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      st0[c] = *ring_slot(0, c);
      st1[c] = *ring_slot(1, c);
    }
    if (r + 1 < kRounds) {
      issue_round(r + 1);
    }

    const int row0_local = 32 * r + 2 * sw;
    const int row0 = v_base + row0_local;

#pragma unroll 1
    for (int t = 0; t < n_commit; ++t) {
      const float alpha = sm_alpha_ptr()[t];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        st0[c].x *= alpha;
        st0[c].y *= alpha;
        st0[c].z *= alpha;
        st0[c].w *= alpha;
        st1[c].x *= alpha;
        st1[c].y *= alpha;
        st1[c].z *= alpha;
        st1[c].w *= alpha;
      }
#pragma unroll 1
      for (int s = 0; s < kNHh; ++s) {
        const int m = t * kNHh + s;
        const float* k_row = sm_k_ptr() + m * 128;
        float d0 = 0.0f;
        float d1 = 0.0f;
        // Cache kv[0..2] in registers (75% fewer update-loop lds.128, 0 spills at 72 regs!)
        const float4 kv0 = *reinterpret_cast<const float4*>(k_row + (0 * kSub + l8) * 4);
        d0 = fmaf(st0[0].x, kv0.x, d0);
        d0 = fmaf(st0[0].y, kv0.y, d0);
        d0 = fmaf(st0[0].z, kv0.z, d0);
        d0 = fmaf(st0[0].w, kv0.w, d0);
        d1 = fmaf(st1[0].x, kv0.x, d1);
        d1 = fmaf(st1[0].y, kv0.y, d1);
        d1 = fmaf(st1[0].z, kv0.z, d1);
        d1 = fmaf(st1[0].w, kv0.w, d1);
        const float4 kv1 = *reinterpret_cast<const float4*>(k_row + (1 * kSub + l8) * 4);
        d0 = fmaf(st0[1].x, kv1.x, d0);
        d0 = fmaf(st0[1].y, kv1.y, d0);
        d0 = fmaf(st0[1].z, kv1.z, d0);
        d0 = fmaf(st0[1].w, kv1.w, d0);
        d1 = fmaf(st1[1].x, kv1.x, d1);
        d1 = fmaf(st1[1].y, kv1.y, d1);
        d1 = fmaf(st1[1].z, kv1.z, d1);
        d1 = fmaf(st1[1].w, kv1.w, d1);
        const float4 kv2 = *reinterpret_cast<const float4*>(k_row + (2 * kSub + l8) * 4);
        d0 = fmaf(st0[2].x, kv2.x, d0);
        d0 = fmaf(st0[2].y, kv2.y, d0);
        d0 = fmaf(st0[2].z, kv2.z, d0);
        d0 = fmaf(st0[2].w, kv2.w, d0);
        d1 = fmaf(st1[2].x, kv2.x, d1);
        d1 = fmaf(st1[2].y, kv2.y, d1);
        d1 = fmaf(st1[2].z, kv2.z, d1);
        d1 = fmaf(st1[2].w, kv2.w, d1);
        {
          const float4 kv3 = *reinterpret_cast<const float4*>(k_row + (3 * kSub + l8) * 4);
          d0 = fmaf(st0[3].x, kv3.x, d0);
          d0 = fmaf(st0[3].y, kv3.y, d0);
          d0 = fmaf(st0[3].z, kv3.z, d0);
          d0 = fmaf(st0[3].w, kv3.w, d0);
          d1 = fmaf(st1[3].x, kv3.x, d1);
          d1 = fmaf(st1[3].y, kv3.y, d1);
          d1 = fmaf(st1[3].z, kv3.z, d1);
          d1 = fmaf(st1[3].w, kv3.w, d1);
        }
#pragma unroll
        for (int mask = 4; mask >= 1; mask >>= 1) {
          d0 += __shfl_xor_sync(0xffffffffu, d0, mask);
          d1 += __shfl_xor_sync(0xffffffffu, d1, mask);
        }
        const float beta = sm_beta_ptr()[m];
        const __nv_bfloat162 v01 = *reinterpret_cast<const __nv_bfloat162*>(sm_v_ptr() + m * kVTile + row0_local);
        const float2 vf = __bfloat1622float2(v01);
        const float delta0 = (vf.x - d0) * beta;
        const float delta1 = (vf.y - d1) * beta;
        st0[0].x = fmaf(delta0, kv0.x, st0[0].x);
        st0[0].y = fmaf(delta0, kv0.y, st0[0].y);
        st0[0].z = fmaf(delta0, kv0.z, st0[0].z);
        st0[0].w = fmaf(delta0, kv0.w, st0[0].w);
        st1[0].x = fmaf(delta1, kv0.x, st1[0].x);
        st1[0].y = fmaf(delta1, kv0.y, st1[0].y);
        st1[0].z = fmaf(delta1, kv0.z, st1[0].z);
        st1[0].w = fmaf(delta1, kv0.w, st1[0].w);
        st0[1].x = fmaf(delta0, kv1.x, st0[1].x);
        st0[1].y = fmaf(delta0, kv1.y, st0[1].y);
        st0[1].z = fmaf(delta0, kv1.z, st0[1].z);
        st0[1].w = fmaf(delta0, kv1.w, st0[1].w);
        st1[1].x = fmaf(delta1, kv1.x, st1[1].x);
        st1[1].y = fmaf(delta1, kv1.y, st1[1].y);
        st1[1].z = fmaf(delta1, kv1.z, st1[1].z);
        st1[1].w = fmaf(delta1, kv1.w, st1[1].w);
        st0[2].x = fmaf(delta0, kv2.x, st0[2].x);
        st0[2].y = fmaf(delta0, kv2.y, st0[2].y);
        st0[2].z = fmaf(delta0, kv2.z, st0[2].z);
        st0[2].w = fmaf(delta0, kv2.w, st0[2].w);
        st1[2].x = fmaf(delta1, kv2.x, st1[2].x);
        st1[2].y = fmaf(delta1, kv2.y, st1[2].y);
        st1[2].z = fmaf(delta1, kv2.z, st1[2].z);
        st1[2].w = fmaf(delta1, kv2.w, st1[2].w);
        {
          const float4 kv3 = *reinterpret_cast<const float4*>(k_row + (3 * kSub + l8) * 4);
          st0[3].x = fmaf(delta0, kv3.x, st0[3].x);
          st0[3].y = fmaf(delta0, kv3.y, st0[3].y);
          st0[3].z = fmaf(delta0, kv3.z, st0[3].z);
          st0[3].w = fmaf(delta0, kv3.w, st0[3].w);
          st1[3].x = fmaf(delta1, kv3.x, st1[3].x);
          st1[3].y = fmaf(delta1, kv3.y, st1[3].y);
          st1[3].z = fmaf(delta1, kv3.z, st1[3].z);
          st1[3].w = fmaf(delta1, kv3.w, st1[3].w);
        }
      }
      if constexpr (kHasTrack) {
        if (t == track_step && t_head != nullptr) {
          float* t_row0 = t_head + static_cast<int64_t>(row0) * ss_v;
          float* t_row1 = t_row0 + ss_v;
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            st_f4_cs(t_row0 + (c * kSub + l8) * 4, st0[c]);
            st_f4_cs(t_row1 + (c * kSub + l8) * 4, st1[c]);
          }
        }
      }
    }

    float* s_row0 = s_head + static_cast<int64_t>(row0) * ss_v;
    float* s_row1 = s_row0 + ss_v;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      st_f4_cs(s_row0 + (c * kSub + l8) * 4, st0[c]);
      st_f4_cs(s_row1 + (c * kSub + l8) * 4, st1[c]);
    }
  }
}

__device__ __forceinline__ void wy_warp_gemm_16x16x16_bf16(
    const float* A, int ldA, const float* B, int ldB, float* C, int ldC, float alpha, int gid, int tid_g) {
  uint32_t a0 = wy_f32x2_to_bf16x2(A[gid * ldA + tid_g * 2], A[gid * ldA + tid_g * 2 + 1]);
  uint32_t a1 = wy_f32x2_to_bf16x2(A[(gid + 8) * ldA + tid_g * 2], A[(gid + 8) * ldA + tid_g * 2 + 1]);
  uint32_t a2 = wy_f32x2_to_bf16x2(A[gid * ldA + tid_g * 2 + 8], A[gid * ldA + tid_g * 2 + 9]);
  uint32_t a3 = wy_f32x2_to_bf16x2(A[(gid + 8) * ldA + tid_g * 2 + 8], A[(gid + 8) * ldA + tid_g * 2 + 9]);
  uint32_t b00 = wy_f32x2_to_bf16x2(B[(tid_g * 2) * ldB + gid], B[(tid_g * 2 + 1) * ldB + gid]);
  uint32_t b01 = wy_f32x2_to_bf16x2(B[(tid_g * 2 + 8) * ldB + gid], B[(tid_g * 2 + 9) * ldB + gid]);
  float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
  wy_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b00, b01, d0, d1, d2, d3);
  uint32_t b10 = wy_f32x2_to_bf16x2(B[(tid_g * 2) * ldB + 8 + gid], B[(tid_g * 2 + 1) * ldB + 8 + gid]);
  uint32_t b11 = wy_f32x2_to_bf16x2(B[(tid_g * 2 + 8) * ldB + 8 + gid], B[(tid_g * 2 + 9) * ldB + 8 + gid]);
  float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
  wy_mma_m16n8k16_bf16(e0, e1, e2, e3, a0, a1, a2, a3, b10, b11, e0, e1, e2, e3);
  int r0 = gid, r1 = gid + 8, c0 = tid_g * 2;
  C[r0 * ldC + c0] = alpha * d0;
  C[r0 * ldC + c0 + 1] = alpha * d1;
  C[r1 * ldC + c0] = alpha * d2;
  C[r1 * ldC + c0 + 1] = alpha * d3;
  C[r0 * ldC + 8 + c0] = alpha * e0;
  C[r0 * ldC + 8 + c0 + 1] = alpha * e1;
  C[r1 * ldC + 8 + c0] = alpha * e2;
  C[r1 * ldC + 8 + c0 + 1] = alpha * e3;
}

// Chunked Tensor-Core WY/UT GDP Verify (v2, portable SM80-class PTX for SM90/SM100):
// - V_TILE = V (one CTA per (b, h)), kWarps = kVTile / 16 (each warp owns 16 v-cols).
// - Thread-private cp.async.cg.L2::cache_hint (L2::evict_first) S0 ring issued at t=0
//   BEFORE Phase 1 (zero __syncwarp/__syncthreads for S0 sharing, 100% coalesced).
// - In-chunk k-permutation pi matching A and B (sQK stride 136 bf16, ldmatrix.x4.trans).
// - T=4, N_HH=3 (P=16) specialized: 2 __syncthreads total, lazy W inside k-loop with
//   hi/lo bf16 Tblk split (zero W smem storage), and all-FP32 Phase 7.
template <int kTSteps, int kNHh, int kVTile, int kDepth, int kNTiles = 2>
__global__ void __launch_bounds__((kVTile / (8 * kNTiles)) * 32, ((kVTile / (8 * kNTiles)) == 4) ? 8 : 4)
    gdp_wy_tc_verify_readonly_kernel(
        const __nv_bfloat16* __restrict__ q_ptr,
        const __nv_bfloat16* __restrict__ rk_ptr,
        const __nv_bfloat16* __restrict__ rv_ptr,
        const __nv_bfloat16* __restrict__ a_ptr,
        const __nv_bfloat16* __restrict__ b_ptr,
        __nv_bfloat16* __restrict__ ra_ptr,
        __nv_bfloat16* __restrict__ rb_ptr,
        const float* __restrict__ a_log_ptr,
        const float* __restrict__ dt_bias_ptr,
        const float* __restrict__ ssm_ptr,
        const int* __restrict__ init_idx_ptr,
        const int* __restrict__ inter_idx_ptr,
        __nv_bfloat16* __restrict__ out_ptr,
        int64_t sq_b,
        int64_t sq_t,
        int64_t sq_h,
        int64_t srk_r,
        int64_t srk_t,
        int64_t srk_n,
        int64_t srk_h,
        int64_t srv_r,
        int64_t srv_t,
        int64_t srv_n,
        int64_t srv_h,
        int64_t sa_b,
        int64_t sa_t,
        int64_t sb_b,
        int64_t sb_t,
        int64_t sb_n,
        int64_t sra_r,
        int64_t sra_t,
        int64_t srb_r,
        int64_t srb_t,
        int64_t srb_n,
        int64_t ss_slot,
        int64_t ss_h,
        int64_t ss_v,
        int64_t so_b,
        int64_t so_t,
        int64_t so_h,
        float scale,
        float g_clamp_value,
        bool pdl_trigger) {
  static_assert(kNTiles == 2, "gdp_wy_tc_verify_readonly_kernel requires kNTiles == 2");
  pdl_wait();
  constexpr int K_DIM = 128;
  constexpr int kWarpCols = 8 * kNTiles;  // 16 v-cols per warp (4 warps for V=64, 8 warps for V=128)
  constexpr int kWarps = kVTile / kWarpCols;
  constexpr int kThreads = kWarps * 32;
  constexpr int M = kTSteps * kNHh;
  constexpr int P = kTSteps + M;
  constexpr int K_STRIDE_B16 = 136;
  constexpr int K_STRIDE_U32 = 68;

  const int v_blk = blockIdx.x;
  const int hid = blockIdx.y;
  const int bid = blockIdx.z;
  const int v_base = v_blk * kVTile;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;   // 0..7
  const int tid_g = lane & 3;  // 0..3

  const int init_slot = init_idx_ptr[bid];
  const int r_slot = inter_idx_ptr[bid];
  if (init_slot < 0 || r_slot < 0) {
    if (pdl_trigger) pdl_launch_dependents();
    for (int idx = tid; idx < kTSteps * kVTile; idx += kThreads) {
      const int t = idx / kVTile;
      const int vr = v_base + (idx % kVTile);
      out_ptr
          [static_cast<int64_t>(bid) * so_b + static_cast<int64_t>(t) * so_t + static_cast<int64_t>(hid) * so_h + vr] =
              __float2bfloat16(0.0f);
    }
    return;
  }

  extern __shared__ char smem_raw[];
  // Thread-private S0 ring: [kWarps][kDepth][kNTiles][32 lanes] float4 = 32 KB.
  float4* sS0_ring = reinterpret_cast<float4*>(smem_raw);
  float4* ring_warp = sS0_ring + warp * (kDepth * kNTiles * 32);
  auto ring_slot = [&](int s, int tile) -> float4* { return ring_warp + ((s % kDepth) * kNTiles + tile) * 32 + lane; };

  const float* s0_warp = ssm_ptr + static_cast<int64_t>(init_slot) * ss_slot + static_cast<int64_t>(hid) * ss_h +
                         static_cast<int64_t>(v_base + warp * kWarpCols) * ss_v;
  const uint64_t evict_policy = wy_make_evict_first_policy();
  auto issue_s0_stage = [&](int s) {
    const int k_off = s * 16 + tid_g * 4;
    wy_cp_async_16B_cg_hint(ring_slot(s, 0), s0_warp + static_cast<int64_t>(gid) * ss_v + k_off, evict_policy);
    if constexpr (kNTiles == 2) {
      wy_cp_async_16B_cg_hint(ring_slot(s, 1), s0_warp + static_cast<int64_t>(gid + 8) * ss_v + k_off, evict_policy);
    }
  };

  if constexpr (P == 16) {
    // Specialized T=4, N_HH=3 (P=16) path: 2 __syncthreads, zero W smem storage
    // (4 warps for V=64, 8 warps for V=128).
    constexpr int V_OWN_STRIDE = 24;  // 24 bf16 = 48 B -> conflict-free ldmatrix.x4.trans
    size_t off = static_cast<size_t>(kWarps) * kDepth * kNTiles * 32 * sizeof(float4);
    __nv_bfloat16* sQK = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 16 * K_STRIDE_B16 * sizeof(__nv_bfloat16);
    __nv_bfloat16* sV_all = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += static_cast<size_t>(kWarps) * 16 * V_OWN_STRIDE * sizeof(__nv_bfloat16);
    uint4* sTblk_hi = reinterpret_cast<uint4*>(smem_raw + off);
    off += 32 * sizeof(uint4);
    uint4* sTblk_lo = reinterpret_cast<uint4*>(smem_raw + off);
    off += 32 * sizeof(uint4);
    uint4* sTblkU_hi = reinterpret_cast<uint4*>(smem_raw + off);
    off += 32 * sizeof(uint4);
    uint4* sTblkU_lo = reinterpret_cast<uint4*>(smem_raw + off);
    off += 32 * sizeof(uint4);
    float* sMfull = reinterpret_cast<float*>(smem_raw + off);  // [16][4] transposed for 1x lds.128
    off += 16 * 4 * sizeof(float);
    float* sDecay = reinterpret_cast<float*>(smem_raw + off);
    off += 4 * 4 * sizeof(float);
    float* sExpG = reinterpret_cast<float*>(smem_raw + off);
    off += 4 * sizeof(float);
    float* sBeta12 = reinterpret_cast<float*>(smem_raw + off);
    off += 12 * sizeof(float);
    off = (off + 15) & ~size_t(15);
    float* sGram = reinterpret_cast<float*>(smem_raw + off);  // 16x16 scratch (reused for TinvU)

    __nv_bfloat16* sV_warp = sV_all + warp * (16 * V_OWN_STRIDE);

    // P0 (t=0): Issue Q/K/a/b global loads FIRST (parallel across all 8 warps, 2 rows/warp!),
    // then immediately burst sV (group 0) and S0 stages 0..kDepth-1 (groups 1..kDepth).
    constexpr int kRowsPerWarp = 16 / kWarps;
    uint2 qk_raw[kRowsPerWarp];
#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
      const int row = warp + ri * kWarps;
      const __nv_bfloat16* src;
      if (row < 4) {
        src = q_ptr + static_cast<int64_t>(bid) * sq_b + static_cast<int64_t>(row) * sq_t +
              static_cast<int64_t>(hid) * sq_h + lane * 4;
      } else {
        const int m = row - 4;
        const int t = m / kNHh;
        const int hh = m % kNHh;
        src = rk_ptr + static_cast<int64_t>(r_slot) * srk_r + static_cast<int64_t>(t) * srk_t +
              static_cast<int64_t>(hh) * srk_n + static_cast<int64_t>(hid) * srk_h + lane * 4;
      }
      if constexpr (kVTile == 64) {
        qk_raw[ri] = ld_u2_ca_vol(src);
      } else {
        qk_raw[ri] = *reinterpret_cast<const uint2*>(src);
      }
    }

    float a_log_pre = 0.f;
    float dt_b_pre = 0.f;
    __nv_bfloat16 a_in_pre{};
    __nv_bfloat16 b_in_pre{};
    if (warp == 1) {
      a_log_pre = (kVTile == 64) ? ld_f32_nc_vol(a_log_ptr + hid) : a_log_ptr[hid];
      dt_b_pre = (kVTile == 64) ? ld_f32_nc_vol(dt_bias_ptr + hid) : dt_bias_ptr[hid];
      if (lane < 4) {
        const __nv_bfloat16* ap = a_ptr + static_cast<int64_t>(bid) * sa_b + static_cast<int64_t>(lane) * sa_t + hid;
        a_in_pre = (kVTile == 64) ? ld_bf16_nc_vol(ap) : *ap;
      }
    } else if (warp == 2) {
      if (lane < 12) {
        const int t = lane / kNHh;
        const int hh = lane % kNHh;
        const __nv_bfloat16* bp = b_ptr + static_cast<int64_t>(bid) * sb_b + static_cast<int64_t>(t) * sb_t +
                                  static_cast<int64_t>(hh) * sb_n + hid;
        b_in_pre = (kVTile == 64) ? ld_bf16_nc_vol(bp) : *bp;
      }
    }

    if (lane < 24) {
      const int m = lane >> 1;
      const int half = lane & 1;
      const int t = m / kNHh;
      const int hh = m % kNHh;
      const __nv_bfloat16* vp = rv_ptr + static_cast<int64_t>(r_slot) * srv_r + static_cast<int64_t>(t) * srv_t +
                                static_cast<int64_t>(hh) * srv_n + static_cast<int64_t>(hid) * srv_h + v_base +
                                warp * 16 + half * 8;
      wy_cp_async_16B_ca(sV_warp + (4 + m) * V_OWN_STRIDE + half * 8, vp);
    } else {
      const int z = lane - 24;
      const int r = z >> 1;
      const int half = z & 1;
      *reinterpret_cast<uint4*>(sV_warp + r * V_OWN_STRIDE + half * 8) = make_uint4(0, 0, 0, 0);
    }
    wy_cp_async_commit();

#pragma unroll
    for (int s = 0; s < kDepth; ++s) {
      issue_s0_stage(s);
      wy_cp_async_commit();
    }

    // P1/P2 (all warps): normalize 16 rows [Q[0..3]; K[0..11]] and write to sQK in pi^{-1} order.
    uint32_t* sQK_u = reinterpret_cast<uint32_t*>(sQK);
#pragma unroll
    for (int ri = 0; ri < kRowsPerWarp; ++ri) {
      const int row = warp + ri * kWarps;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qk_raw[ri].x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qk_raw[ri].y));
      const float ss = warp_sum32(f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y);
      const float inv = rsqrtf(ss + kL2NormEps) * (row < 4 ? scale : 1.0f);
      sQK_u[row * K_STRIDE_U32 + gid * 8 + tid_g] = wy_f32x2_to_bf16x2(f0.x * inv, f0.y * inv);
      sQK_u[row * K_STRIDE_U32 + gid * 8 + 4 + tid_g] = wy_f32x2_to_bf16x2(f1.x * inv, f1.y * inv);
    }

    // Warp 1 computes sDecay/sExpG; Warp 2 computes sBeta12 (balanced, parallel, zero ra/rb store stall!).
    __nv_bfloat16 a_clamped_stash{};
    if (warp == 1) {
      float my_alpha = 1.f;
      if (lane < 4) {
        a_clamped_stash = clamp_decay_bf16(a_in_pre, a_log_pre, dt_b_pre, g_clamp_value);
        const float x = __bfloat162float(a_clamped_stash) + dt_b_pre;
        const float sp = x > 20.f ? x : log1pf(expf(x));
        my_alpha = expf(-expf(a_log_pre) * sp);
      }
      const float al0 = __shfl_sync(0xffffffffu, my_alpha, 0);
      const float al1 = __shfl_sync(0xffffffffu, my_alpha, 1);
      const float al2 = __shfl_sync(0xffffffffu, my_alpha, 2);
      const float al3 = __shfl_sync(0xffffffffu, my_alpha, 3);
      if (lane < 16) {
        const int t1 = lane >> 2;
        const int t2 = lane & 3;
        float d = 1.f;
        if (t1 > t2) {
          if (t2 == 0)
            d = (t1 == 1) ? al1 : ((t1 == 2) ? (al1 * al2) : (al1 * al2 * al3));
          else if (t2 == 1)
            d = (t1 == 2) ? al2 : (al2 * al3);
          else
            d = al3;
        }
        sDecay[lane] = d;
      }
      if (lane < 4) {
        const float e0 = al0;
        const float e1 = e0 * al1;
        const float e2 = e1 * al2;
        const float e3 = e2 * al3;
        sExpG[lane] = wy_select4(lane, e0, e1, e2, e3);
      }
    } else if (warp == 2) {
      if (lane < 12) {
        sBeta12[lane] = 1.f / (1.f + expf(-__bfloat162float(b_in_pre)));
      }
    }
    __syncthreads();  // Barrier #1

    // P3/P4: Warp 0 computes K@K^T -> Tinv -> Tblk/TblkU; Warp 1 computes Q@K^T -> sMfull[16][4] & stashes ra;
    // Warp 2 stashes rb — ALL IN PARALLEL with zero extra barriers!
    if (warp == 0) {
      // K @ K^T: rows 4..15 of sQK via ldmatrix.x4 (8 ldmatrix instead of 32 lds.32!).
      float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
      float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
      const int k_ldm_row = ((lane & 15) < 12) ? (4 + (lane & 15)) : 15;
      const __nv_bfloat16* sK_ldm_base = sQK + k_ldm_row * K_STRIDE_B16 + (lane >> 4) * 8;
#pragma unroll
      for (int s_k = 0; s_k < 8; ++s_k) {
        uint32_t a0, a1, a2, a3;
        wy_ldmatrix_x4(a0, a1, a2, a3, sK_ldm_base + s_k * 16);
        wy_mma_m16n8k16_bf16(c0_0, c0_1, c0_2, c0_3, a0, a1, a2, a3, a0, a2, c0_0, c0_1, c0_2, c0_3);
        wy_mma_m16n8k16_bf16(c1_0, c1_1, c1_2, c1_3, a0, a1, a2, a3, a1, a3, c1_0, c1_1, c1_2, c1_3);
      }

      const float beta_r0 = sBeta12[gid];
      const float beta_r1 = (gid < 4) ? sBeta12[gid + 8] : 0.f;
      const int tr0 = gid / 3;
      const int tr1 = (gid + 8) / 3;
      const int col0 = tid_g * 2;
      const int col1 = col0 + 1;
      const int col2 = 8 + col0;
      const int col3 = col2 + 1;

      sGram[gid * 16 + col0] =
          (gid > col0) ? (beta_r0 * sDecay[tr0 * 4 + col0 / 3] * c0_0) : ((gid == col0) ? 1.f : 0.f);
      sGram[gid * 16 + col1] =
          (gid > col1) ? (beta_r0 * sDecay[tr0 * 4 + col1 / 3] * c0_1) : ((gid == col1) ? 1.f : 0.f);
      if (col2 < 12) {
        sGram[gid * 16 + col2] = 0.f;
        sGram[gid * 16 + col3] = 0.f;
      }
      if (gid < 4) {
        const int i1 = gid + 8;
        sGram[i1 * 16 + col0] = beta_r1 * sDecay[tr1 * 4 + col0 / 3] * c0_2;
        sGram[i1 * 16 + col1] = beta_r1 * sDecay[tr1 * 4 + col1 / 3] * c0_3;
        if (col2 < 12) {
          sGram[i1 * 16 + col2] =
              (i1 > col2) ? (beta_r1 * sDecay[tr1 * 4 + col2 / 3] * c1_2) : ((i1 == col2) ? 1.f : 0.f);
          sGram[i1 * 16 + col3] =
              (i1 > col3) ? (beta_r1 * sDecay[tr1 * 4 + col3 / 3] * c1_3) : ((i1 == col3) ? 1.f : 0.f);
        }
      }
      __syncwarp();

      // Column-wise FP32 forward substitution for (I + A)^{-1}, lanes 0..11 (1-row lds prefetch!).
      float t_col[12];
#pragma unroll
      for (int r = 0; r < 12; ++r) {
        t_col[r] = (r == lane) ? 1.f : 0.f;
      }
      float a_r = (lane < 12) ? sGram[1 * 16 + lane] : 0.f;
#pragma unroll
      for (int r = 1; r < 12; ++r) {
        const float a_next = (r < 11 && lane < 12) ? sGram[(r + 1) * 16 + lane] : 0.f;
        float sum = 0.f;
#pragma unroll
        for (int l = 0; l < r; ++l) {
          sum += __shfl_sync(0xffffffffu, a_r, l) * t_col[l];
        }
        t_col[r] = (lane < r) ? -sum : t_col[r];
        a_r = a_next;
      }
      __syncwarp();

      // Write compact padded 16x16 sTinvU = [[0, 0], [0, Tinv*diag(beta)]] ONCE into sGram (saves 1 KB smem & 2x sts!).
      if (lane < 12) {
        const float c_beta = sBeta12[lane];
        const int col = 4 + lane;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          sGram[r * 16 + col] = 0.f;
        }
#pragma unroll
        for (int r = 0; r < 12; ++r) {
          sGram[(4 + r) * 16 + col] = t_col[r] * c_beta;
        }
      } else if (lane < 16) {
        const int col = lane - 12;
#pragma unroll
        for (int r = 0; r < 16; ++r) {
          sGram[r * 16 + col] = 0.f;
        }
      }
      __syncwarp();

      // Read 4x lds.64 ONCE for TblkU, scale by expG in registers for TblkW (half the lds!).
      const float eG0 = sExpG[0], eG1 = sExpG[1], eG2 = sExpG[2], eG3 = sExpG[3];
      const int c0_base = 2 * tid_g;
      const int c1_base = 8 + c0_base;
      const float s_c0 = (c0_base >= 4) ? wy_select4((c0_base - 4) / 3, eG0, eG1, eG2, eG3) : 0.f;
      const float s_c1 = (c0_base + 1 >= 4) ? wy_select4((c0_base - 3) / 3, eG0, eG1, eG2, eG3) : 0.f;
      const float s_c2 = wy_select4((c1_base - 4) / 3, eG0, eG1, eG2, eG3);
      const float s_c3 = wy_select4((c1_base - 3) / 3, eG0, eG1, eG2, eG3);

      const float2 u0 = *reinterpret_cast<const float2*>(&sGram[gid * 16 + c0_base]);
      const float2 u1 = *reinterpret_cast<const float2*>(&sGram[(gid + 8) * 16 + c0_base]);
      const float2 u2 = *reinterpret_cast<const float2*>(&sGram[gid * 16 + c1_base]);
      const float2 u3 = *reinterpret_cast<const float2*>(&sGram[(gid + 8) * 16 + c1_base]);

      uint4 tu_hi, tu_lo, tw_hi, tw_lo;
      wy_split_f32x2_hilo(u0.x, u0.y, tu_hi.x, tu_lo.x);
      wy_split_f32x2_hilo(u1.x, u1.y, tu_hi.y, tu_lo.y);
      wy_split_f32x2_hilo(u2.x, u2.y, tu_hi.z, tu_lo.z);
      wy_split_f32x2_hilo(u3.x, u3.y, tu_hi.w, tu_lo.w);
      sTblkU_hi[lane] = tu_hi;
      sTblkU_lo[lane] = tu_lo;

      // For rows 0..3 (gid < 4), cols 0..3 (c0_base < 4): identity block I_4!
      const float w0x = (gid < 4) ? ((gid == c0_base) ? 1.f : 0.f) : (u0.x * s_c0);
      const float w0y = (gid < 4) ? ((gid == c0_base + 1) ? 1.f : 0.f) : (u0.y * s_c1);
      wy_split_f32x2_hilo(w0x, w0y, tw_hi.x, tw_lo.x);
      wy_split_f32x2_hilo(u1.x * s_c0, u1.y * s_c1, tw_hi.y, tw_lo.y);
      wy_split_f32x2_hilo(u2.x * s_c2, u2.y * s_c3, tw_hi.z, tw_lo.z);
      wy_split_f32x2_hilo(u3.x * s_c2, u3.y * s_c3, tw_hi.w, tw_lo.w);
      sTblk_hi[lane] = tw_hi;
      sTblk_lo[lane] = tw_lo;
    } else if (warp == 1) {
      // Parallel with Warp 0: Q[0..3] @ K[0..11]^T -> transposed sMfull[16][4] + stash ra.
      if (v_blk == 0 && lane < 4) {
        ra_ptr[static_cast<int64_t>(r_slot) * sra_r + static_cast<int64_t>(lane) * sra_t + hid] = a_clamped_stash;
      }
      float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
      float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
      const int q_row = (gid < 4) ? gid : 0;
      const int b1_row = (gid < 4) ? (12 + gid) : 15;
#pragma unroll
      for (int k0 = 0; k0 < K_DIM / 2; k0 += 8) {
        const uint32_t a0 = sQK_u[q_row * K_STRIDE_U32 + k0 + tid_g];
        const uint32_t a2 = sQK_u[q_row * K_STRIDE_U32 + k0 + tid_g + 4];
        const uint32_t b00 = sQK_u[(4 + gid) * K_STRIDE_U32 + k0 + tid_g];
        const uint32_t b01 = sQK_u[(4 + gid) * K_STRIDE_U32 + k0 + tid_g + 4];
        wy_mma_m16n8k16_bf16(c0_0, c0_1, c0_2, c0_3, a0, a0, a2, a2, b00, b01, c0_0, c0_1, c0_2, c0_3);
        const uint32_t b10 = sQK_u[b1_row * K_STRIDE_U32 + k0 + tid_g];
        const uint32_t b11 = sQK_u[b1_row * K_STRIDE_U32 + k0 + tid_g + 4];
        wy_mma_m16n8k16_bf16(c1_0, c1_1, c1_2, c1_3, a0, a0, a2, a2, b10, b11, c1_0, c1_1, c1_2, c1_3);
      }
      if (gid < 4) {
        const int col0 = tid_g * 2;
        const int col1 = col0 + 1;
        const int col2 = 8 + col0;
        const int col3 = col2 + 1;
        const int m_end = (gid + 1) * 3;
        sMfull[(4 + col0) * 4 + gid] = (col0 < m_end) ? (c0_0 * sDecay[gid * 4 + col0 / 3]) : 0.f;
        sMfull[(4 + col1) * 4 + gid] = (col1 < m_end) ? (c0_1 * sDecay[gid * 4 + col1 / 3]) : 0.f;
        if (col2 < 12) {
          sMfull[(4 + col2) * 4 + gid] = (col2 < m_end) ? (c1_0 * sDecay[gid * 4 + col2 / 3]) : 0.f;
          sMfull[(4 + col3) * 4 + gid] = (col3 < m_end) ? (c1_1 * sDecay[gid * 4 + col3 / 3]) : 0.f;
        }
      }
      if (lane < 16) {
        const int r = lane >> 2;
        const int t = lane & 3;
        sMfull[r * 4 + t] = (r == t) ? sExpG[t] : 0.f;
      }
    } else if (warp == 2) {
      if (v_blk == 0 && lane < 12) {
        const int t = lane / kNHh;
        const int hh = lane % kNHh;
        rb_ptr
            [static_cast<int64_t>(r_slot) * srb_r + static_cast<int64_t>(t) * srb_t + static_cast<int64_t>(hh) * srb_n +
             hid] = b_in_pre;
      }
    }
    __syncthreads();  // Barrier #2 (final CTA barrier)
    if (pdl_trigger) pdl_launch_dependents();

    // Phase 6: Lazy W = Tblk @ [Q; K]_s inside k-loop + [Q; W]_s @ S0_s^T (zero W smem).
    const uint4 tA_hi = sTblk_hi[lane];
    const uint4 tA_lo = sTblk_lo[lane];
    float acc0_0 = 0.f, acc0_1 = 0.f, acc0_2 = 0.f, acc0_3 = 0.f;
    float acc1_0 = 0.f, acc1_1 = 0.f, acc1_2 = 0.f, acc1_3 = 0.f;

    const __nv_bfloat16* sQK_ldm_base = sQK + (lane & 15) * K_STRIDE_B16 + (lane >> 4) * 8;

    auto k_step = [&](auto s_ic) {
      constexpr int s = decltype(s_ic)::value;
      constexpr int rem = (s + kDepth < 8) ? (kDepth - 1) : (7 - s);

      wy_cp_async_wait<rem>();
      const float4 b0 = *ring_slot(s, 0);
      float4 b1{};
      if constexpr (kNTiles == 2) b1 = *ring_slot(s, 1);
      if constexpr (s + kDepth < 8) {
        issue_s0_stage(s + kDepth);
        wy_cp_async_commit();
      }
      const uint32_t sb00 = wy_f32x2_to_bf16x2(b0.x, b0.y);
      const uint32_t sb01 = wy_f32x2_to_bf16x2(b0.z, b0.w);
      uint32_t sb10 = 0, sb11 = 0;
      if constexpr (kNTiles == 2) {
        sb10 = wy_f32x2_to_bf16x2(b1.x, b1.y);
        sb11 = wy_f32x2_to_bf16x2(b1.z, b1.w);
      }

      uint32_t qk0, qk1, qk2, qk3;
      wy_ldmatrix_x4_trans(qk0, qk1, qk2, qk3, sQK_ldm_base + s * 16);
      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
      wy_mma_m16n8k16_bf16(c0, c1, c2, c3, tA_hi.x, tA_hi.y, tA_hi.z, tA_hi.w, qk0, qk1, c0, c1, c2, c3);
      wy_mma_m16n8k16_bf16(c0, c1, c2, c3, tA_lo.x, tA_lo.y, tA_lo.z, tA_lo.w, qk0, qk1, c0, c1, c2, c3);
      const uint32_t a0 = wy_f32x2_to_bf16x2(c0, c1);
      const uint32_t a1 = wy_f32x2_to_bf16x2(c2, c3);
      c0 = 0.f;
      c1 = 0.f;
      c2 = 0.f;
      c3 = 0.f;
      wy_mma_m16n8k16_bf16(c0, c1, c2, c3, tA_hi.x, tA_hi.y, tA_hi.z, tA_hi.w, qk2, qk3, c0, c1, c2, c3);
      wy_mma_m16n8k16_bf16(c0, c1, c2, c3, tA_lo.x, tA_lo.y, tA_lo.z, tA_lo.w, qk2, qk3, c0, c1, c2, c3);
      const uint32_t a2 = wy_f32x2_to_bf16x2(c0, c1);
      const uint32_t a3 = wy_f32x2_to_bf16x2(c2, c3);

      wy_mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, sb00, sb01, acc0_0, acc0_1, acc0_2, acc0_3);
      if constexpr (kNTiles == 2) {
        wy_mma_m16n8k16_bf16(
            acc1_0, acc1_1, acc1_2, acc1_3, a0, a1, a2, a3, sb10, sb11, acc1_0, acc1_1, acc1_2, acc1_3);
      }
    };

    k_step(std::integral_constant<int, 0>{});
    k_step(std::integral_constant<int, 1>{});
    k_step(std::integral_constant<int, 2>{});
    k_step(std::integral_constant<int, 3>{});
    k_step(std::integral_constant<int, 4>{});
    k_step(std::integral_constant<int, 5>{});
    k_step(std::integral_constant<int, 6>{});
    k_step(std::integral_constant<int, 7>{});

    // Phase 7 (all in FP32): U = TblkU @ V_own, v_new = U - acc (rows >= 4), out = Mfull @ acc.
    const uint4 tU_hi = sTblkU_hi[lane];
    const uint4 tU_lo = sTblkU_lo[lane];
    __syncwarp();
    float u0_0 = 0.f, u0_1 = 0.f, u0_2 = 0.f, u0_3 = 0.f;
    float u1_0 = 0.f, u1_1 = 0.f, u1_2 = 0.f, u1_3 = 0.f;
    {
      uint32_t vb0, vb1, vb2, vb3;
      wy_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, sV_warp + (lane & 15) * V_OWN_STRIDE + (lane >> 4) * 8);
      wy_mma_m16n8k16_bf16(
          u0_0, u0_1, u0_2, u0_3, tU_hi.x, tU_hi.y, tU_hi.z, tU_hi.w, vb0, vb1, u0_0, u0_1, u0_2, u0_3);
      wy_mma_m16n8k16_bf16(
          u0_0, u0_1, u0_2, u0_3, tU_lo.x, tU_lo.y, tU_lo.z, tU_lo.w, vb0, vb1, u0_0, u0_1, u0_2, u0_3);
      wy_mma_m16n8k16_bf16(
          u1_0, u1_1, u1_2, u1_3, tU_hi.x, tU_hi.y, tU_hi.z, tU_hi.w, vb2, vb3, u1_0, u1_1, u1_2, u1_3);
      wy_mma_m16n8k16_bf16(
          u1_0, u1_1, u1_2, u1_3, tU_lo.x, tU_lo.y, tU_lo.z, tU_lo.w, vb2, vb3, u1_0, u1_1, u1_2, u1_3);
    }

    if (gid >= 4) {
      acc0_0 = u0_0 - acc0_0;
      acc0_1 = u0_1 - acc0_1;
      if constexpr (kNTiles == 2) {
        acc1_0 = u1_0 - acc1_0;
        acc1_1 = u1_1 - acc1_1;
      }
    }
    acc0_2 = u0_2 - acc0_2;
    acc0_3 = u0_3 - acc0_3;
    if constexpr (kNTiles == 2) {
      acc1_2 = u1_2 - acc1_2;
      acc1_3 = u1_3 - acc1_3;
    }

    __nv_bfloat16* out_head =
        out_ptr + static_cast<int64_t>(bid) * so_b + static_cast<int64_t>(hid) * so_h + v_base + warp * kWarpCols;
    const float4 m_lo4 = *reinterpret_cast<const float4*>(sMfull + gid * 4);
    const float4 m_hi4 = *reinterpret_cast<const float4*>(sMfull + (gid + 8) * 4);
    const float m_lo_arr[4] = {m_lo4.x, m_lo4.y, m_lo4.z, m_lo4.w};
    const float m_hi_arr[4] = {m_hi4.x, m_hi4.y, m_hi4.z, m_hi4.w};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const float m_lo = m_lo_arr[t];
      const float m_hi = m_hi_arr[t];
      float o0 = fmaf(m_lo, acc0_0, m_hi * acc0_2);
      float o1 = fmaf(m_lo, acc0_1, m_hi * acc0_3);
      float o2 = 0.f, o3 = 0.f;
      if constexpr (kNTiles == 2) {
        o2 = fmaf(m_lo, acc1_0, m_hi * acc1_2);
        o3 = fmaf(m_lo, acc1_1, m_hi * acc1_3);
      }
#pragma unroll
      for (int mask = 4; mask <= 16; mask <<= 1) {
        o0 += __shfl_xor_sync(0xffffffffu, o0, mask);
        o1 += __shfl_xor_sync(0xffffffffu, o1, mask);
        if constexpr (kNTiles == 2) {
          o2 += __shfl_xor_sync(0xffffffffu, o2, mask);
          o3 += __shfl_xor_sync(0xffffffffu, o3, mask);
        }
      }
      if (gid == 0) {
        __nv_bfloat16* out_t = out_head + static_cast<int64_t>(t) * so_t;
        *reinterpret_cast<uint32_t*>(out_t + tid_g * 2) = wy_f32x2_to_bf16x2(o0, o1);
        if constexpr (kNTiles == 2) {
          *reinterpret_cast<uint32_t*>(out_t + 8 + tid_g * 2) = wy_f32x2_to_bf16x2(o2, o3);
        }
      }
    }
    return;
  } else {
    // General T=8/16 (P=32/64) path sharing the same V_TILE=V, t=0 cp.async S0 ring,
    // k-permutation pi, and FP32 Phase 7.
    constexpr int M_PAD = ((M + 15) / 16) * 16;
    constexpr int NUM_BLK16 = M_PAD / 16;
    constexpr int P_TILES = P / 16;
    constexpr int V_STRIDE_B16 = kVTile + 8;
    constexpr int V_STRIDE_F32 = kVTile + 4;
    constexpr int T_STRIDE = M_PAD + 4;
    constexpr int TB16_STRIDE_U32 = (M_PAD + 8) / 2;

    size_t off = static_cast<size_t>(kWarps) * kDepth * 2 * 32 * sizeof(float4);
    auto alloc = [&](size_t bytes) -> char* {
      off = (off + 15) & ~size_t(15);
      char* ptr = smem_raw + off;
      off += bytes;
      return ptr;
    };

    __nv_bfloat16* sQW_b16 = reinterpret_cast<__nv_bfloat16*>(alloc(static_cast<size_t>(P) * K_STRIDE_B16 * 2));
    size_t sKU_bytes =
        max(static_cast<size_t>(M_PAD) * K_STRIDE_B16 * 2, static_cast<size_t>(M_PAD) * V_STRIDE_F32 * 4);
    __nv_bfloat16* sK_b16 = reinterpret_cast<__nv_bfloat16*>(alloc(sKU_bytes));
    size_t sVQ_bytes =
        max(static_cast<size_t>(M_PAD) * V_STRIDE_B16 * 2, static_cast<size_t>(kTSteps) * V_STRIDE_F32 * 4);
    __nv_bfloat16* sV_b16 = reinterpret_cast<__nv_bfloat16*>(alloc(sVQ_bytes));
    float* sQK = reinterpret_cast<float*>(alloc(static_cast<size_t>(kTSteps) * T_STRIDE * 4));
    float* sG = reinterpret_cast<float*>(alloc(static_cast<size_t>(M_PAD) * 4));
    float* sBeta = reinterpret_cast<float*>(alloc(static_cast<size_t>(M_PAD) * 4));
    uint32_t* sTinv_u = reinterpret_cast<uint32_t*>(alloc(static_cast<size_t>(M_PAD) * TB16_STRIDE_U32 * 4));
    size_t tinv_bytes = static_cast<size_t>(M_PAD) * T_STRIDE * 4;
    float* sTinv = reinterpret_cast<float*>(alloc(tinv_bytes * 2));
    float* sTmp = sTinv + M_PAD * T_STRIDE;

    // Issue S0 stages 0..kDepth-1 at t=0.
#pragma unroll
    for (int s = 0; s < kDepth; ++s) {
      issue_s0_stage(s);
      wy_cp_async_commit();
    }

    const float a_log_val = a_log_ptr[hid];
    const float neg_exp_a_log = -expf(a_log_val);
    const float dt_b = dt_bias_ptr[hid];

    // Warp 0 computes prefix-summed G_tok[0..T-1] and writes sG.
    if (warp == 0) {
      float g_t = 0.f;
      if (lane < kTSteps) {
        const __nv_bfloat16 a_raw = clamp_decay_bf16(
            a_ptr[static_cast<int64_t>(bid) * sa_b + static_cast<int64_t>(lane) * sa_t + hid],
            a_log_val,
            dt_b,
            g_clamp_value);
        if (v_blk == 0) {
          ra_ptr[static_cast<int64_t>(r_slot) * sra_r + static_cast<int64_t>(lane) * sra_t + hid] = a_raw;
        }
        const float x = __bfloat162float(a_raw) + dt_b;
        const float sp = x > 20.f ? x : log1pf(expf(x));
        g_t = neg_exp_a_log * sp;
      }
      // Inclusive prefix sum across lanes 0..kTSteps-1.
#pragma unroll
      for (int offset = 1; offset < kTSteps; offset <<= 1) {
        const float up = __shfl_up_sync(0xffffffffu, g_t, offset);
        if (lane >= offset) g_t += up;
      }
      if (lane < kTSteps) {
#pragma unroll
        for (int hh = 0; hh < kNHh; ++hh) {
          sG[lane * kNHh + hh] = g_t;
        }
      }
    }
    for (int m = tid; m < M; m += kThreads) {
      const int t = m / kNHh;
      const int hh = m % kNHh;
      const __nv_bfloat16 b_raw = b_ptr
          [static_cast<int64_t>(bid) * sb_b + static_cast<int64_t>(t) * sb_t + static_cast<int64_t>(hh) * sb_n + hid];
      if (v_blk == 0) {
        rb_ptr
            [static_cast<int64_t>(r_slot) * srb_r + static_cast<int64_t>(t) * srb_t + static_cast<int64_t>(hh) * srb_n +
             hid] = b_raw;
      }
      sBeta[m] = 1.f / (1.f + expf(-__bfloat162float(b_raw)));
    }
    if (tid >= M && tid < M_PAD) {
      sBeta[tid] = 0.f;
      sG[tid] = 0.f;
    }

    // Load & normalize Q, K into pi^{-1} order; load V into sV_b16.
    uint32_t* sQW_u = reinterpret_cast<uint32_t*>(sQW_b16);
    uint32_t* sK_u = reinterpret_cast<uint32_t*>(sK_b16);
    for (int t = warp; t < kTSteps; t += kWarps) {
      const float4 fv = load_bf16x4_f32(
          q_ptr + static_cast<int64_t>(bid) * sq_b + static_cast<int64_t>(t) * sq_t + static_cast<int64_t>(hid) * sq_h +
          lane * 4);
      const float inv = rsqrtf(warp_sum32(fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w) + kL2NormEps) * scale;
      sQW_u[t * K_STRIDE_U32 + gid * 8 + tid_g] = wy_f32x2_to_bf16x2(fv.x * inv, fv.y * inv);
      sQW_u[t * K_STRIDE_U32 + gid * 8 + 4 + tid_g] = wy_f32x2_to_bf16x2(fv.z * inv, fv.w * inv);
    }
    for (int m = warp; m < M; m += kWarps) {
      const int t = m / kNHh;
      const int hh = m % kNHh;
      const float4 fv = load_bf16x4_f32(
          rk_ptr + static_cast<int64_t>(r_slot) * srk_r + static_cast<int64_t>(t) * srk_t +
          static_cast<int64_t>(hh) * srk_n + static_cast<int64_t>(hid) * srk_h + lane * 4);
      const float inv = rsqrtf(warp_sum32(fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w) + kL2NormEps);
      const uint32_t u0 = wy_f32x2_to_bf16x2(fv.x * inv, fv.y * inv);
      const uint32_t u1 = wy_f32x2_to_bf16x2(fv.z * inv, fv.w * inv);
      sK_u[m * K_STRIDE_U32 + gid * 8 + tid_g] = u0;
      sK_u[m * K_STRIDE_U32 + gid * 8 + 4 + tid_g] = u1;
      sQW_u[(kTSteps + m) * K_STRIDE_U32 + gid * 8 + tid_g] = u0;
      sQW_u[(kTSteps + m) * K_STRIDE_U32 + gid * 8 + 4 + tid_g] = u1;

      const __nv_bfloat16* vp = rv_ptr + static_cast<int64_t>(r_slot) * srv_r + static_cast<int64_t>(t) * srv_t +
                                static_cast<int64_t>(hh) * srv_n + static_cast<int64_t>(hid) * srv_h + v_base;
      if constexpr (kVTile == 128) {
        *reinterpret_cast<uint2*>(sV_b16 + m * V_STRIDE_B16 + lane * 4) =
            *reinterpret_cast<const uint2*>(vp + lane * 4);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(sV_b16 + m * V_STRIDE_B16 + lane * 2) =
            *reinterpret_cast<const __nv_bfloat162*>(vp + lane * 2);
      }
    }
    if constexpr (M < M_PAD) {
      for (int m = M + warp; m < M_PAD; m += kWarps) {
        const uint2 z = make_uint2(0, 0);
        *reinterpret_cast<uint2*>(sK_b16 + m * K_STRIDE_B16 + lane * 4) = z;
        if constexpr (kVTile == 128) {
          *reinterpret_cast<uint2*>(sV_b16 + m * V_STRIDE_B16 + lane * 4) = z;
        } else if (lane < 16) {
          *reinterpret_cast<uint2*>(sV_b16 + m * V_STRIDE_B16 + lane * 4) = z;
        }
      }
    }
    __syncthreads();

    // Phase 3: [Q; K] @ K^T via BF16 m16n8k16
    constexpr int M_COL_TILES = M_PAD / 8;
    for (int tile_id = warp; tile_id < P_TILES * M_COL_TILES; tile_id += kWarps) {
      const int r_base = (tile_id / M_COL_TILES) * 16;
      const int n_base = (tile_id % M_COL_TILES) * 8;
      float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
#pragma unroll
      for (int k0 = 0; k0 < K_DIM / 2; k0 += 8) {
        const uint32_t a0 = sQW_u[(r_base + gid) * K_STRIDE_U32 + k0 + tid_g];
        const uint32_t a1 = sQW_u[(r_base + gid + 8) * K_STRIDE_U32 + k0 + tid_g];
        const uint32_t a2 = sQW_u[(r_base + gid) * K_STRIDE_U32 + k0 + tid_g + 4];
        const uint32_t a3 = sQW_u[(r_base + gid + 8) * K_STRIDE_U32 + k0 + tid_g + 4];
        const uint32_t b0 = sK_u[(n_base + gid) * K_STRIDE_U32 + k0 + tid_g];
        const uint32_t b1 = sK_u[(n_base + gid) * K_STRIDE_U32 + k0 + tid_g + 4];
        wy_mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
      }
      auto store_elem = [&](int r_abs, int col, float dot) {
        if (r_abs < kTSteps) {
          if (col < (r_abs + 1) * kNHh) {
            const float gd = sG[(r_abs + 1) * kNHh - 1] - sG[col];
            sQK[r_abs * T_STRIDE + col] = dot * expf(gd < 0.f ? gd : 0.f);
          } else if (col < M_PAD) {
            sQK[r_abs * T_STRIDE + col] = 0.f;
          }
        } else {
          const int i = r_abs - kTSteps;
          if (i < M && col < M) {
            if (i > col) {
              const float gd = sG[i] - sG[col];
              sTinv[i * T_STRIDE + col] = sBeta[i] * expf(gd < 0.f ? gd : 0.f) * dot;
            } else {
              sTinv[i * T_STRIDE + col] = (i == col) ? 1.f : 0.f;
            }
          }
        }
      };
      store_elem(r_base + gid, n_base + tid_g * 2, c0);
      store_elem(r_base + gid, n_base + tid_g * 2 + 1, c1);
      store_elem(r_base + gid + 8, n_base + tid_g * 2, c2);
      store_elem(r_base + gid + 8, n_base + tid_g * 2 + 1, c3);
    }
    if constexpr (M < M_PAD) {
      for (int idx = tid; idx < (M_PAD - M) * M_PAD; idx += kThreads) {
        const int i = M + idx / M_PAD, j = idx % M_PAD;
        sTinv[i * T_STRIDE + j] = (i == j) ? 1.f : 0.f;
      }
    }
    __syncthreads();

    // Phase 4: Blocked 16x16 inversion (I + A)^{-1}
    if (warp < NUM_BLK16) {
      const int base = warp * 16;
      float t_col[16];
      const int j = lane & 15;
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        t_col[r] = (r == j) ? 1.f : 0.f;
      }
#pragma unroll
      for (int r = 1; r < 16; ++r) {
        const float a_r = (lane < 16) ? sTinv[(base + r) * T_STRIDE + (base + j)] : 0.f;
        float acc_v = 0.f;
#pragma unroll
        for (int l = 0; l < r; ++l) {
          acc_v += __shfl_sync(0xffffffffu, a_r, l) * t_col[l];
        }
        t_col[r] = (j < r) ? -acc_v : t_col[r];
      }
      if (lane < 16) {
#pragma unroll
        for (int r = 0; r < 16; ++r)
          sTinv[(base + r) * T_STRIDE + (base + j)] = t_col[r];
      }
    }
    __syncthreads();

    if constexpr (NUM_BLK16 >= 2) {
      if (warp == 0)
        wy_warp_gemm_16x16x16_bf16(
            sTinv + 16 * T_STRIDE, T_STRIDE, sTinv, T_STRIDE, sTmp + 16 * T_STRIDE, T_STRIDE, 1.f, gid, tid_g);
      else if constexpr (NUM_BLK16 >= 3) {
        if (warp == 1)
          wy_warp_gemm_16x16x16_bf16(
              sTinv + 32 * T_STRIDE + 16,
              T_STRIDE,
              sTinv + 16 * T_STRIDE + 16,
              T_STRIDE,
              sTmp + 32 * T_STRIDE + 16,
              T_STRIDE,
              1.f,
              gid,
              tid_g);
        else if (warp == 2)
          wy_warp_gemm_16x16x16_bf16(
              sTinv + 32 * T_STRIDE, T_STRIDE, sTinv, T_STRIDE, sTmp + 32 * T_STRIDE, T_STRIDE, 1.f, gid, tid_g);
      }
      __syncthreads();
      if (warp == 0)
        wy_warp_gemm_16x16x16_bf16(
            sTinv + 16 * T_STRIDE + 16,
            T_STRIDE,
            sTmp + 16 * T_STRIDE,
            T_STRIDE,
            sTinv + 16 * T_STRIDE,
            T_STRIDE,
            -1.f,
            gid,
            tid_g);
      else if constexpr (NUM_BLK16 >= 3) {
        if (warp == 1)
          wy_warp_gemm_16x16x16_bf16(
              sTinv + 32 * T_STRIDE + 32,
              T_STRIDE,
              sTmp + 32 * T_STRIDE + 16,
              T_STRIDE,
              sTinv + 32 * T_STRIDE + 16,
              T_STRIDE,
              -1.f,
              gid,
              tid_g);
      }
      __syncthreads();
      if constexpr (NUM_BLK16 >= 3) {
        if (warp == 0)
          wy_warp_gemm_16x16x16_bf16(
              sTinv + 32 * T_STRIDE + 32,
              T_STRIDE,
              sTmp + 32 * T_STRIDE,
              T_STRIDE,
              sTinv + 32 * T_STRIDE,
              T_STRIDE,
              -1.f,
              gid,
              tid_g);
        else if (warp == 1)
          wy_warp_gemm_16x16x16_bf16(
              sTinv + 32 * T_STRIDE + 16, T_STRIDE, sTmp + 16 * T_STRIDE, T_STRIDE, sTmp, T_STRIDE, -1.f, gid, tid_g);
        __syncthreads();
        for (int idx = tid; idx < 256; idx += kThreads) {
          const int r = idx >> 4, c = idx & 15;
          sTinv[(32 + r) * T_STRIDE + c] += sTmp[r * T_STRIDE + c];
        }
        __syncthreads();
      }
    }

    // Phase 5a: Convert sTinv -> sTinv_u and scale sK_b16 (pi^{-1} order) & sV_b16.
    for (int idx = tid; idx < M_PAD * (M_PAD / 2); idx += kThreads) {
      const int r = idx / (M_PAD / 2), c2 = idx % (M_PAD / 2);
      sTinv_u[r * TB16_STRIDE_U32 + c2] =
          wy_f32x2_to_bf16x2(sTinv[r * T_STRIDE + c2 * 2], sTinv[r * T_STRIDE + c2 * 2 + 1]);
    }
    for (int m = warp; m < M; m += kWarps) {
      const float bt = sBeta[m];
      const float wk = bt * expf(sG[m]);
      uint2* kp = reinterpret_cast<uint2*>(sK_b16 + m * K_STRIDE_B16 + lane * 4);
      const uint2 raw = *kp;
      const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      *kp = make_uint2(wy_f32x2_to_bf16x2(f0.x * wk, f0.y * wk), wy_f32x2_to_bf16x2(f1.x * wk, f1.y * wk));

      if constexpr (kVTile == 128) {
        uint2* vp = reinterpret_cast<uint2*>(sV_b16 + m * V_STRIDE_B16 + lane * 4);
        const uint2 vraw = *vp;
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
        *vp = make_uint2(wy_f32x2_to_bf16x2(vf0.x * bt, vf0.y * bt), wy_f32x2_to_bf16x2(vf1.x * bt, vf1.y * bt));
      } else if (lane < 16) {
        uint2* vp = reinterpret_cast<uint2*>(sV_b16 + m * V_STRIDE_B16 + lane * 4);
        const uint2 vraw = *vp;
        const float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.x));
        const float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vraw.y));
        *vp = make_uint2(wy_f32x2_to_bf16x2(vf0.x * bt, vf0.y * bt), wy_f32x2_to_bf16x2(vf1.x * bt, vf1.y * bt));
      }
    }
    __syncthreads();

    // Phase 5b: W[M, 128] = sTinv_u @ sK_b16 -> sQW_b16[kTSteps .. kTSteps + M - 1]
    for (int blk_id = warp; blk_id < NUM_BLK16 * 4; blk_id += kWarps) {
      const int rb = (blk_id / 4) * 16;
      const int nb0 = (blk_id % 4) * 32;
      float c[4][4] = {{0.f}};
#pragma unroll
      for (int k0 = 0; k0 <= rb; k0 += 16) {
        const int k_u32 = k0 >> 1;
        const uint32_t a0 = sTinv_u[(rb + gid) * TB16_STRIDE_U32 + k_u32 + tid_g];
        const uint32_t a1 = sTinv_u[(rb + gid + 8) * TB16_STRIDE_U32 + k_u32 + tid_g];
        const uint32_t a2 = sTinv_u[(rb + gid) * TB16_STRIDE_U32 + k_u32 + tid_g + 4];
        const uint32_t a3 = sTinv_u[(rb + gid + 8) * TB16_STRIDE_U32 + k_u32 + tid_g + 4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int col = nb0 + q * 8 + gid;
          const __nv_bfloat162 bh0 = __halves2bfloat162(
              sK_b16[(k0 + tid_g * 2) * K_STRIDE_B16 + col], sK_b16[(k0 + tid_g * 2 + 1) * K_STRIDE_B16 + col]);
          const __nv_bfloat162 bh1 = __halves2bfloat162(
              sK_b16[(k0 + tid_g * 2 + 8) * K_STRIDE_B16 + col], sK_b16[(k0 + tid_g * 2 + 9) * K_STRIDE_B16 + col]);
          wy_mma_m16n8k16_bf16(
              c[q][0],
              c[q][1],
              c[q][2],
              c[q][3],
              a0,
              a1,
              a2,
              a3,
              *reinterpret_cast<const uint32_t*>(&bh0),
              *reinterpret_cast<const uint32_t*>(&bh1),
              c[q][0],
              c[q][1],
              c[q][2],
              c[q][3]);
        }
      }
      const int r0 = rb + gid, r1 = rb + gid + 8;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int col0 = nb0 + q * 8 + tid_g * 2;
        if (r0 < M)
          *reinterpret_cast<uint32_t*>(sQW_b16 + (kTSteps + r0) * K_STRIDE_B16 + col0) =
              wy_f32x2_to_bf16x2(c[q][0], c[q][1]);
        if (r1 < M)
          *reinterpret_cast<uint32_t*>(sQW_b16 + (kTSteps + r1) * K_STRIDE_B16 + col0) =
              wy_f32x2_to_bf16x2(c[q][2], c[q][3]);
      }
    }
    __syncthreads();

    // Phase 5c: U[M, kVTile] = sTinv_u @ sV_b16 -> sU_f32 (each warp owns its 16 v-cols!)
    float* sU_f32 = reinterpret_cast<float*>(sK_b16);
    const int nb0 = warp * 16;
    for (int rb = 0; rb < M_PAD; rb += 16) {
      float c[2][4] = {{0.f}};
#pragma unroll
      for (int k0 = 0; k0 <= rb; k0 += 16) {
        const int k_u32 = k0 >> 1;
        const uint32_t a0 = sTinv_u[(rb + gid) * TB16_STRIDE_U32 + k_u32 + tid_g];
        const uint32_t a1 = sTinv_u[(rb + gid + 8) * TB16_STRIDE_U32 + k_u32 + tid_g];
        const uint32_t a2 = sTinv_u[(rb + gid) * TB16_STRIDE_U32 + k_u32 + tid_g + 4];
        const uint32_t a3 = sTinv_u[(rb + gid + 8) * TB16_STRIDE_U32 + k_u32 + tid_g + 4];
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          const int col = nb0 + q * 8 + gid;
          const __nv_bfloat162 bh0 = __halves2bfloat162(
              sV_b16[(k0 + tid_g * 2) * V_STRIDE_B16 + col], sV_b16[(k0 + tid_g * 2 + 1) * V_STRIDE_B16 + col]);
          const __nv_bfloat162 bh1 = __halves2bfloat162(
              sV_b16[(k0 + tid_g * 2 + 8) * V_STRIDE_B16 + col], sV_b16[(k0 + tid_g * 2 + 9) * V_STRIDE_B16 + col]);
          wy_mma_m16n8k16_bf16(
              c[q][0],
              c[q][1],
              c[q][2],
              c[q][3],
              a0,
              a1,
              a2,
              a3,
              *reinterpret_cast<const uint32_t*>(&bh0),
              *reinterpret_cast<const uint32_t*>(&bh1),
              c[q][0],
              c[q][1],
              c[q][2],
              c[q][3]);
        }
      }
      const int r0 = rb + gid, r1 = rb + gid + 8;
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int col0 = nb0 + q * 8 + tid_g * 2;
        if (r0 < M) {
          sU_f32[r0 * V_STRIDE_F32 + col0] = c[q][0];
          sU_f32[r0 * V_STRIDE_F32 + col0 + 1] = c[q][1];
        }
        if (r1 < M) {
          sU_f32[r1 * V_STRIDE_F32 + col0] = c[q][2];
          sU_f32[r1 * V_STRIDE_F32 + col0 + 1] = c[q][3];
        }
      }
    }
    __syncthreads();
    if (pdl_trigger) pdl_launch_dependents();

    // Phase 6: Single-pass S0 stream from thread-private cp.async ring.
    float acc[P_TILES][2][4];
#pragma unroll
    for (int pt = 0; pt < P_TILES; ++pt) {
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
        acc[pt][tile][0] = 0.f;
        acc[pt][tile][1] = 0.f;
        acc[pt][tile][2] = 0.f;
        acc[pt][tile][3] = 0.f;
      }
    }

    auto k_step_gen = [&](auto s_ic) {
      constexpr int s = decltype(s_ic)::value;
      constexpr int rem = (s + kDepth < 8) ? (kDepth - 1) : (7 - s);
      wy_cp_async_wait<rem>();
      const float4 b0 = *ring_slot(s, 0);
      const float4 b1 = *ring_slot(s, 1);
      if constexpr (s + kDepth < 8) {
        issue_s0_stage(s + kDepth);
        wy_cp_async_commit();
      }
      const uint32_t sb00 = wy_f32x2_to_bf16x2(b0.x, b0.y);
      const uint32_t sb01 = wy_f32x2_to_bf16x2(b0.z, b0.w);
      const uint32_t sb10 = wy_f32x2_to_bf16x2(b1.x, b1.y);
      const uint32_t sb11 = wy_f32x2_to_bf16x2(b1.z, b1.w);
      const int k_u32 = s * 8;
#pragma unroll
      for (int pt = 0; pt < P_TILES; ++pt) {
        const int r_base = pt * 16;
        const uint32_t a0 = sQW_u[(r_base + gid) * K_STRIDE_U32 + k_u32 + tid_g];
        const uint32_t a1 = sQW_u[(r_base + gid + 8) * K_STRIDE_U32 + k_u32 + tid_g];
        const uint32_t a2 = sQW_u[(r_base + gid) * K_STRIDE_U32 + k_u32 + tid_g + 4];
        const uint32_t a3 = sQW_u[(r_base + gid + 8) * K_STRIDE_U32 + k_u32 + tid_g + 4];
        wy_mma_m16n8k16_bf16(
            acc[pt][0][0],
            acc[pt][0][1],
            acc[pt][0][2],
            acc[pt][0][3],
            a0,
            a1,
            a2,
            a3,
            sb00,
            sb01,
            acc[pt][0][0],
            acc[pt][0][1],
            acc[pt][0][2],
            acc[pt][0][3]);
        wy_mma_m16n8k16_bf16(
            acc[pt][1][0],
            acc[pt][1][1],
            acc[pt][1][2],
            acc[pt][1][3],
            a0,
            a1,
            a2,
            a3,
            sb10,
            sb11,
            acc[pt][1][0],
            acc[pt][1][1],
            acc[pt][1][2],
            acc[pt][1][3]);
      }
    };

    k_step_gen(std::integral_constant<int, 0>{});
    k_step_gen(std::integral_constant<int, 1>{});
    k_step_gen(std::integral_constant<int, 2>{});
    k_step_gen(std::integral_constant<int, 3>{});
    k_step_gen(std::integral_constant<int, 4>{});
    k_step_gen(std::integral_constant<int, 5>{});
    k_step_gen(std::integral_constant<int, 6>{});
    k_step_gen(std::integral_constant<int, 7>{});

    // Phase 7 (warp-private, all FP32): each warp owns its own 16 v-cols.
    float* sQS0_f32 = reinterpret_cast<float*>(sV_b16);
#pragma unroll
    for (int pt = 0; pt < P_TILES; ++pt) {
      const int p0 = pt * 16 + gid;
      const int p1 = p0 + 8;
#pragma unroll
      for (int tile = 0; tile < 2; ++tile) {
        const int v0 = nb0 + tile * 8 + tid_g * 2;
        if (p0 < kTSteps) {
          sQS0_f32[p0 * V_STRIDE_F32 + v0] = acc[pt][tile][0];
          sQS0_f32[p0 * V_STRIDE_F32 + v0 + 1] = acc[pt][tile][1];
        } else {
          const int m = p0 - kTSteps;
          sU_f32[m * V_STRIDE_F32 + v0] -= acc[pt][tile][0];
          sU_f32[m * V_STRIDE_F32 + v0 + 1] -= acc[pt][tile][1];
        }
        if (p1 < kTSteps) {
          sQS0_f32[p1 * V_STRIDE_F32 + v0] = acc[pt][tile][2];
          sQS0_f32[p1 * V_STRIDE_F32 + v0 + 1] = acc[pt][tile][3];
        } else {
          const int m = p1 - kTSteps;
          sU_f32[m * V_STRIDE_F32 + v0] -= acc[pt][tile][2];
          sU_f32[m * V_STRIDE_F32 + v0 + 1] -= acc[pt][tile][3];
        }
      }
    }
    __syncwarp();

    const int t_start = lane >> 4;
    const int v_in_warp = lane & 15;
    const int v_local = nb0 + v_in_warp;
    for (int t = t_start; t < kTSteps; t += 2) {
      float o = expf(sG[(t + 1) * kNHh - 1]) * sQS0_f32[t * V_STRIDE_F32 + v_local];
      const int m_end = (t + 1) * kNHh;
      const float* qk_row = sQK + t * T_STRIDE;
      for (int m = 0; m < m_end; ++m) {
        o = fmaf(qk_row[m], sU_f32[m * V_STRIDE_F32 + v_local], o);
      }
      out_ptr
          [static_cast<int64_t>(bid) * so_b + static_cast<int64_t>(t) * so_t + static_cast<int64_t>(hid) * so_h +
           v_base + v_local] = __float2bfloat16(o);
    }
  }
}

template <int kTSteps, int kNHh>
struct Sm90GdpVerifyReplay {
  static void run_verify_wy_tc(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView rk,
      tvm::ffi::TensorView rv,
      tvm::ffi::TensorView a,
      tvm::ffi::TensorView b,
      tvm::ffi::TensorView ra,
      tvm::ffi::TensorView rb,
      tvm::ffi::TensorView a_log,
      tvm::ffi::TensorView dt_bias,
      tvm::ffi::TensorView ssm,
      tvm::ffi::TensorView init_idx,
      tvm::ffi::TensorView inter_idx,
      tvm::ffi::TensorView out,
      double g_clamp_value,
      int pdl_mode) {
    const float g_clamp_f = static_cast<float>(g_clamp_value);
    if constexpr (kNHh == 3 && (kTSteps == 4 || kTSteps == 8 || kTSteps == 16)) {
      const int B = static_cast<int>(q.size(0));
      const int H = static_cast<int>(q.size(2));
      const int K = static_cast<int>(q.size(3));
      const int V = static_cast<int>(rv.size(4));
      if (B == 0) return;
      CHECK_HOST(K == 128 && V % 64 == 0) << "sm90_gdp_verify_wy_tc requires K=128 and V%64==0";
      const DLDevice dev = q.device();
      auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
      const float scale = 1.0f / std::sqrt(static_cast<float>(K));

      auto launch = [&]<int kVTile, int kDepth, int kNTiles>() {
        constexpr int kWarps = kVTile / (8 * kNTiles);
        constexpr int kThreads = kWarps * 32;
        constexpr int m = kTSteps * kNHh;
        constexpr int p = kTSteps + m;
        size_t smem = 0;
        if constexpr (p == 16) {
          smem = static_cast<size_t>(kWarps) * kDepth * kNTiles * 32 * sizeof(float4) +
                 16 * 136 * sizeof(__nv_bfloat16) + static_cast<size_t>(kWarps) * 16 * 24 * sizeof(__nv_bfloat16) +
                 4 * 32 * sizeof(uint4) + 16 * 4 * sizeof(float) + 4 * 4 * sizeof(float) + 16 * sizeof(float) +
                 16 * 16 * sizeof(float) + 256;
        } else {
          constexpr int mp = ((m + 15) / 16) * 16;
          constexpr int ts = mp + 4;
          constexpr int tb = (mp + 8) / 2;
          constexpr size_t sku = (static_cast<size_t>(mp) * 136 * 2 > static_cast<size_t>(mp) * (kVTile + 4) * 4)
                                     ? static_cast<size_t>(mp) * 136 * 2
                                     : static_cast<size_t>(mp) * (kVTile + 4) * 4;
          constexpr size_t svq =
              (static_cast<size_t>(mp) * (kVTile + 8) * 2 > static_cast<size_t>(kTSteps) * (kVTile + 4) * 4)
                  ? static_cast<size_t>(mp) * (kVTile + 8) * 2
                  : static_cast<size_t>(kTSteps) * (kVTile + 4) * 4;
          smem = static_cast<size_t>(kWarps) * kDepth * kNTiles * 32 * sizeof(float4) +
                 static_cast<size_t>(p) * 136 * 2 + sku + svq + static_cast<size_t>(kTSteps) * ts * 4 +
                 static_cast<size_t>(2) * mp * 4 + static_cast<size_t>(mp) * tb * 4 +
                 static_cast<size_t>(2) * mp * ts * 4 + 512;
        }
        auto kernel_fn = gdp_wy_tc_verify_readonly_kernel<kTSteps, kNHh, kVTile, kDepth, kNTiles>;
        static thread_local uint32_t attr_dev_mask = 0;
        static thread_local int wave_cap_cache[32] = {0};
        const uint32_t dev_bit = 1u << (dev.device_id & 31);
        const int dev_slot = dev.device_id & 31;
        if ((attr_dev_mask & dev_bit) == 0) {
          CHECK_CUDA(
              cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
          CHECK_CUDA(cudaFuncSetAttribute(
              kernel_fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
          int num_sms = 0;
          int occ = 0;
          CHECK_CUDA(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev.device_id));
          CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_fn, kThreads, smem));
          wave_cap_cache[dev_slot] = (num_sms > 0 && occ > 0) ? (num_sms * occ) : -1;
          attr_dev_mask |= dev_bit;
        }
        const int total_ctas = (V / kVTile) * H * B;
        // Gate PDL on single-wave headroom (<= 1/3 wave_cap avoids SM/L2 contention with
        // back-to-back heavy grids while overlapping small single-wave launches).
        const bool pdl_trigger =
            (pdl_mode > 0)
                ? true
                : ((pdl_mode == 0) ? false
                                   : (wave_cap_cache[dev_slot] > 0 && 3 * total_ctas <= wave_cap_cache[dev_slot]));
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = dim3(V / kVTile, H, B);
        cfg.blockDim = dim3(kThreads);
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        CHECK_CUDA(cudaLaunchKernelEx(
            &cfg,
            kernel_fn,
            static_cast<const __nv_bfloat16*>(q.data_ptr()),
            static_cast<const __nv_bfloat16*>(rk.data_ptr()),
            static_cast<const __nv_bfloat16*>(rv.data_ptr()),
            static_cast<const __nv_bfloat16*>(a.data_ptr()),
            static_cast<const __nv_bfloat16*>(b.data_ptr()),
            static_cast<__nv_bfloat16*>(ra.data_ptr()),
            static_cast<__nv_bfloat16*>(rb.data_ptr()),
            static_cast<const float*>(a_log.data_ptr()),
            static_cast<const float*>(dt_bias.data_ptr()),
            static_cast<const float*>(ssm.data_ptr()),
            static_cast<const int*>(init_idx.data_ptr()),
            static_cast<const int*>(inter_idx.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            rk.stride(0),
            rk.stride(1),
            rk.stride(2),
            rk.stride(3),
            rv.stride(0),
            rv.stride(1),
            rv.stride(2),
            rv.stride(3),
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            b.stride(2),
            ra.stride(0),
            ra.stride(1),
            rb.stride(0),
            rb.stride(1),
            rb.stride(2),
            ssm.stride(0),
            ssm.stride(1),
            ssm.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            scale,
            g_clamp_f,
            pdl_trigger));
      };

      if (V % 128 == 0) {
        launch.template operator()<128, 4, 2>();
      } else {
        launch.template operator()<64, 8, 2>();
      }
    } else {
      run_verify(q, rk, rv, a, b, ra, rb, a_log, dt_bias, ssm, init_idx, inter_idx, out, g_clamp_value, pdl_mode);
    }
  }

  static void run_verify(
      tvm::ffi::TensorView q,
      tvm::ffi::TensorView rk,
      tvm::ffi::TensorView rv,
      tvm::ffi::TensorView a,
      tvm::ffi::TensorView b,
      tvm::ffi::TensorView ra,
      tvm::ffi::TensorView rb,
      tvm::ffi::TensorView a_log,
      tvm::ffi::TensorView dt_bias,
      tvm::ffi::TensorView ssm,
      tvm::ffi::TensorView init_idx,
      tvm::ffi::TensorView inter_idx,
      tvm::ffi::TensorView out,
      double g_clamp_value,
      int pdl_mode) {
    const float g_clamp_f = static_cast<float>(g_clamp_value);
    const int B = static_cast<int>(q.size(0));
    const int H = static_cast<int>(q.size(2));
    const int K = static_cast<int>(q.size(3));
    const int V = static_cast<int>(rv.size(4));
    if (B == 0) return;
    CHECK_HOST(K == 128 && V % 64 == 0) << "sm90_gdp_verify requires K=128 and V%64==0";
    const DLDevice dev = q.device();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));
    const float scale = 1.0f / std::sqrt(static_cast<float>(K));

    // At small B (<= 16), 8 warps with sub=4 maximizes SM occupancy on B*H*(V/64) CTAs.
    // At larger B (> 16), 4 warps with sub=8 maximizes coalesced 128B bandwidth & occupancy.
    auto launch = [&]<int kWarps, int kSub>() {
      constexpr int kVTile = 64;
      constexpr int kThreads = kWarps * 32;
      auto kernel_fn = gdp_verify_readonly_kernel<kTSteps, kNHh, kVTile, kWarps, kSub>;
      static thread_local uint32_t occ_dev_mask = 0;
      static thread_local int wave_cap_cache[32] = {0};
      const uint32_t dev_bit = 1u << (dev.device_id & 31);
      const int dev_slot = dev.device_id & 31;
      if ((occ_dev_mask & dev_bit) == 0) {
        int num_sms = 0;
        int occ = 0;
        CHECK_CUDA(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev.device_id));
        CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel_fn, kThreads, 0));
        wave_cap_cache[dev_slot] = (num_sms > 0 && occ > 0) ? (num_sms * occ) : -1;
        occ_dev_mask |= dev_bit;
      }
      const int total_ctas = (V / kVTile) * H * B;
      const bool pdl_trigger =
          (pdl_mode > 0)
              ? true
              : ((pdl_mode == 0) ? false
                                 : (wave_cap_cache[dev_slot] > 0 && 3 * total_ctas <= wave_cap_cache[dev_slot]));
      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(V / kVTile, H, B);
      cfg.blockDim = dim3(kThreads);
      cfg.stream = stream;
      cudaLaunchAttribute attrs[1];
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attrs;
      cfg.numAttrs = 1;
      CHECK_CUDA(cudaLaunchKernelEx(
          &cfg,
          kernel_fn,
          static_cast<const __nv_bfloat16*>(q.data_ptr()),
          static_cast<const __nv_bfloat16*>(rk.data_ptr()),
          static_cast<const __nv_bfloat16*>(rv.data_ptr()),
          static_cast<const __nv_bfloat16*>(a.data_ptr()),
          static_cast<const __nv_bfloat16*>(b.data_ptr()),
          static_cast<__nv_bfloat16*>(ra.data_ptr()),
          static_cast<__nv_bfloat16*>(rb.data_ptr()),
          static_cast<const float*>(a_log.data_ptr()),
          static_cast<const float*>(dt_bias.data_ptr()),
          static_cast<const float*>(ssm.data_ptr()),
          static_cast<const int*>(init_idx.data_ptr()),
          static_cast<const int*>(inter_idx.data_ptr()),
          static_cast<__nv_bfloat16*>(out.data_ptr()),
          q.stride(0),
          q.stride(1),
          q.stride(2),
          rk.stride(0),
          rk.stride(1),
          rk.stride(2),
          rk.stride(3),
          rv.stride(0),
          rv.stride(1),
          rv.stride(2),
          rv.stride(3),
          a.stride(0),
          a.stride(1),
          b.stride(0),
          b.stride(1),
          b.stride(2),
          ra.stride(0),
          ra.stride(1),
          rb.stride(0),
          rb.stride(1),
          rb.stride(2),
          ssm.stride(0),
          ssm.stride(1),
          ssm.stride(2),
          out.stride(0),
          out.stride(1),
          out.stride(2),
          scale,
          g_clamp_f,
          pdl_trigger));
    };

    const int n_ctas = (V / 64) * H * B;
    if (n_ctas <= 256) {
      launch.template operator()<8, 4>();
    } else {
      launch.template operator()<4, 8>();
    }
  }

  static void run_commit(
      tvm::ffi::TensorView ssm,
      tvm::ffi::TensorView rk,
      tvm::ffi::TensorView rv,
      tvm::ffi::TensorView ra,
      tvm::ffi::TensorView rb,
      tvm::ffi::TensorView a_log,
      tvm::ffi::TensorView dt_bias,
      tvm::ffi::TensorView state_idx,
      tvm::ffi::TensorView src_idx,
      tvm::ffi::TensorView last_step,
      tvm::ffi::TensorView track_idx,
      tvm::ffi::TensorView track_step,
      bool has_track) {
    const int L = static_cast<int>(ssm.size(0));
    const int H = static_cast<int>(ssm.size(2));
    const int V = static_cast<int>(ssm.size(3));
    const int K = static_cast<int>(ssm.size(4));
    const int B = static_cast<int>(state_idx.size(0));
    const int max_steps = static_cast<int>(rk.size(2));
    if (B == 0 || L == 0) return;
    CHECK_HOST(K == 128 && V % 64 == 0 && max_steps <= kMaxCommitSteps)
        << "sm90_gdp_commit requires K=128, V%64==0, max_steps<=16";
    const DLDevice dev = ssm.device();
    auto stream = static_cast<cudaStream_t>(::TVMFFIEnvGetStream(dev.device_type, dev.device_id));

    auto launch_v2 = [&]<bool kHasTrack, int kVTile, int kMaxT>() {
      constexpr size_t ring_bytes = 16 * 2 * 4 * 8 * sizeof(float4);  // 16 KB (D=1)
      constexpr size_t sm_k_bytes = static_cast<size_t>(kMaxT) * kNHh * 128 * sizeof(float);
      constexpr size_t sm_v_bytes = static_cast<size_t>(kMaxT) * kNHh * kVTile * sizeof(__nv_bfloat16);
      constexpr size_t sm_ab_bytes = static_cast<size_t>(kMaxT) * (1 + kNHh) * sizeof(float);
      constexpr size_t smem = ring_bytes + sm_k_bytes + sm_v_bytes + sm_ab_bytes + 64;

      auto kernel_fn = gdp_commit_replay_fold_v2_kernel<kNHh, kVTile, kHasTrack, kMaxT>;
      static thread_local uint32_t attr_dev_mask = 0;
      const uint32_t dev_bit = 1u << (dev.device_id & 31);
      if ((attr_dev_mask & dev_bit) == 0) {
        CHECK_CUDA(
            cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        CHECK_CUDA(cudaFuncSetAttribute(
            kernel_fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
        attr_dev_mask |= dev_bit;
      }

      cudaLaunchConfig_t cfg{};
      cfg.gridDim = dim3(V / kVTile, B, H * L);
      cfg.blockDim = dim3(128);
      cfg.dynamicSmemBytes = smem;
      cfg.stream = stream;
      cudaLaunchAttribute attrs[1];
      attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[0].val.programmaticStreamSerializationAllowed = 1;
      cfg.attrs = attrs;
      cfg.numAttrs = 1;
      CHECK_CUDA(cudaLaunchKernelEx(
          &cfg,
          kernel_fn,
          static_cast<float*>(ssm.data_ptr()),
          static_cast<const __nv_bfloat16*>(rk.data_ptr()),
          static_cast<const __nv_bfloat16*>(rv.data_ptr()),
          static_cast<const __nv_bfloat16*>(ra.data_ptr()),
          static_cast<const __nv_bfloat16*>(rb.data_ptr()),
          static_cast<const float*>(a_log.data_ptr()),
          static_cast<const float*>(dt_bias.data_ptr()),
          static_cast<const int*>(state_idx.data_ptr()),
          static_cast<const int*>(src_idx.data_ptr()),
          static_cast<const int*>(last_step.data_ptr()),
          static_cast<const int*>(track_idx.data_ptr()),
          static_cast<const int*>(track_step.data_ptr()),
          ssm.stride(0),
          ssm.stride(1),
          ssm.stride(2),
          ssm.stride(3),
          rk.stride(0),
          rk.stride(1),
          rk.stride(2),
          rk.stride(3),
          rk.stride(4),
          rv.stride(0),
          rv.stride(1),
          rv.stride(2),
          rv.stride(3),
          rv.stride(4),
          ra.stride(0),
          ra.stride(1),
          ra.stride(2),
          rb.stride(0),
          rb.stride(1),
          rb.stride(2),
          rb.stride(3),
          a_log.stride(0),
          dt_bias.stride(0),
          state_idx.stride(0),
          src_idx.stride(0),
          last_step.stride(0),
          has_track ? track_idx.stride(0) : 0,
          has_track ? track_step.stride(0) : 0,
          H,
          max_steps));
    };

    constexpr int kMaxT = (kTSteps <= 4) ? 4 : kMaxCommitSteps;
    CHECK_HOST(max_steps <= kMaxT) << "sm90_gdp_commit max_steps=" << max_steps << " exceeds compiled kMaxT=" << kMaxT;
    if (V % 128 == 0) {
      if (has_track) {
        launch_v2.template operator()<true, 128, kMaxT>();
      } else {
        launch_v2.template operator()<false, 128, kMaxT>();
      }
    } else {
      if (has_track) {
        launch_v2.template operator()<true, 64, kMaxT>();
      } else {
        launch_v2.template operator()<false, 64, kMaxT>();
      }
    }
  }
};

}  // namespace sm90_gdp_verify
}  // namespace sglang

#endif  // SGLANG_SM90_GDP_VERIFY_REPLAY_CUH_
