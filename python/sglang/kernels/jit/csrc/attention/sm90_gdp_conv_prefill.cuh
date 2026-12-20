// Copyright 2026 SGLang Team
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// SM90 CUDA fused causal_conv1d + SiLU + FP32 L2-norm(Q, K) + unpack(V, K, Q) prefill kernel for GDP.
// Eliminates the intermediate [T, conv_dim] HBM round-trip between causal_conv1d_fn and
// gdp_unpack_and_l2norm_triton while updating conv_states in place.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <cstdint>
#include <type_traits>

namespace sglang::sm90_gdp_conv_prefill {

static __device__ __forceinline__ uint2 ld_cs_u2(const void* ptr) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
               : "=r"(v.x), "=r"(v.y)
               : "l"(ptr));
  return v;
}

static __device__ __forceinline__ void st_cs_u2(void* ptr, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y)
               : "memory");
}

static __device__ __forceinline__ void unpack_bf16x4(
    uint2 u, float& f0, float& f1, float& f2, float& f3) {
  float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
  float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
  f0 = fa.x;
  f1 = fa.y;
  f2 = fb.x;
  f3 = fb.y;
}

static __device__ __forceinline__ uint2 pack_bf16x4(
    float f0, float f1, float f2, float f3) {
  __nv_bfloat162 a = __float22bfloat162_rn(make_float2(f0, f1));
  __nv_bfloat162 b = __float22bfloat162_rn(make_float2(f2, f3));
  return make_uint2(
      *reinterpret_cast<const uint32_t*>(&a),
      *reinterpret_cast<const uint32_t*>(&b));
}

static __device__ __forceinline__ float silu_fast(float x) {
  return __fdividef(x, 1.0f + __expf(-x));
}

// Each warp (32 threads) owns 128 channels (4 channels/thread) of a single
// (seq, chunk_of_BLOCK_M) tile, with tiles mapped across blockIdx.x so concurrent
// warps access row-contiguous segments of x and output tensors.
template <int BLOCK_M, int WARPS_PER_CTA, bool HAS_BIAS, bool W_FP32, bool HAS_INV_PERM>
__global__ __launch_bounds__(WARPS_PER_CTA * 32, 8) void gdp_conv1d_unpack_l2norm_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,       // [T, conv_dim], stride=(stride_x_tok, 1)
    const void* __restrict__ w_ptr,                // [conv_dim, 4], stride=(4, 1)
    const void* __restrict__ bias_ptr,             // [conv_dim] (bf16 or fp32) or nullptr
    bool bias_is_fp32,
    __nv_bfloat16* __restrict__ conv_states_ptr,   // [N, conv_dim, 3] (general strides)
    const int32_t* __restrict__ cache_indices_ptr, // [B]
    const uint8_t* __restrict__ has_init_ptr,      // [B] bool
    const int32_t* __restrict__ q_start_loc_ptr,   // [B + 1]
    const int32_t* __restrict__ inv_perm_ptr,      // [T] or nullptr
    __nv_bfloat16* __restrict__ q_out_ptr,         // [T, Q_total]
    __nv_bfloat16* __restrict__ k_out_ptr,         // [T, K_total]
    __nv_bfloat16* __restrict__ v_out_ptr,         // [T, V_total]
    int64_t stride_x_tok,
    int64_t stride_cs_seq,
    int64_t stride_cs_dim,
    int64_t stride_cs_tok,
    int32_t num_v_tiles,
    int32_t num_k_tiles,
    int32_t total_tiles,
    int32_t v_total,
    int32_t k_total,
    int32_t q_total) {
  const int lane = threadIdx.x & 31;
  const int warp_id = threadIdx.x >> 5;

  const int idx_seq = blockIdx.z;
  const int chunk_offset = blockIdx.y;
  const int tile_id = blockIdx.x * WARPS_PER_CTA + warp_id;
  if (tile_id >= total_tiles) return;

  const int32_t seq_start = q_start_loc_ptr[idx_seq];
  const int32_t seq_end = q_start_loc_ptr[idx_seq + 1];
  const int32_t seqlen = seq_end - seq_start;
  const int32_t token_offset = chunk_offset * BLOCK_M;
  const int32_t seg_len = min(BLOCK_M, seqlen - token_offset);
  if (seg_len <= 0) return;

  const int32_t cache_idx = cache_indices_ptr[idx_seq];
  if (cache_idx < 0) return;

  int region;
  int32_t ch_base;
  int32_t out_ch_base;
  int32_t active_ch = 128;
  if (tile_id < num_v_tiles) {
    region = 0;
    ch_base = tile_id * 128;
    out_ch_base = ch_base;
    if (ch_base + 128 > v_total) active_ch = v_total - ch_base;
  } else if (tile_id < num_v_tiles + num_k_tiles) {
    region = 1;
    out_ch_base = (tile_id - num_v_tiles) * 128;
    ch_base = v_total + out_ch_base;
  } else {
    region = 2;
    out_ch_base = (tile_id - num_v_tiles - num_k_tiles) * 128;
    ch_base = v_total + k_total + out_ch_base;
  }

  const int32_t c_off = lane * 4;
  const bool active = (c_off < active_ch);
  const int32_t ch = ch_base + c_off;

  float4 r0 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 r1 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 r2 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 r3 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (active) {
    if constexpr (W_FP32) {
      const float4* wf = reinterpret_cast<const float4*>(w_ptr);
      r0 = wf[ch + 0];
      r1 = wf[ch + 1];
      r2 = wf[ch + 2];
      r3 = wf[ch + 3];
    } else {
      const uint2* wb = reinterpret_cast<const uint2*>(w_ptr);
      unpack_bf16x4(wb[ch + 0], r0.x, r0.y, r0.z, r0.w);
      unpack_bf16x4(wb[ch + 1], r1.x, r1.y, r1.z, r1.w);
      unpack_bf16x4(wb[ch + 2], r2.x, r2.y, r2.z, r2.w);
      unpack_bf16x4(wb[ch + 3], r3.x, r3.y, r3.z, r3.w);
    }
  }

  float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
  if constexpr (HAS_BIAS) {
    if (active) {
      if (bias_is_fp32) {
        float4 bf = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(bias_ptr) + ch);
        b0 = bf.x; b1 = bf.y; b2 = bf.z; b3 = bf.w;
      } else {
        uint2 bu = *reinterpret_cast<const uint2*>(
            reinterpret_cast<const __nv_bfloat16*>(bias_ptr) + ch);
        unpack_bf16x4(bu, b0, b1, b2, b3);
      }
    }
  }

  float c0_0 = 0.f, c0_1 = 0.f, c0_2 = 0.f, c0_3 = 0.f;
  float c1_0 = 0.f, c1_1 = 0.f, c1_2 = 0.f, c1_3 = 0.f;
  float c2_0 = 0.f, c2_1 = 0.f, c2_2 = 0.f, c2_3 = 0.f;

  const __nv_bfloat16* x_seq = x_ptr + static_cast<int64_t>(seq_start) * stride_x_tok + ch;

  if (chunk_offset == 0) {
    const bool load_init = (has_init_ptr != nullptr) && (has_init_ptr[idx_seq] != 0);
    __nv_bfloat16* cs_base =
        conv_states_ptr + static_cast<int64_t>(cache_idx) * stride_cs_seq +
        static_cast<int64_t>(ch) * stride_cs_dim;
    const bool cs_vec_ok =
        (stride_cs_dim == 1) && ((stride_cs_seq & 3) == 0) && ((stride_cs_tok & 3) == 0);
    if (load_init && active) {
      if (cs_vec_ok) {
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_base + 0 * stride_cs_tok), c0_0, c0_1, c0_2, c0_3);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_base + 1 * stride_cs_tok), c1_0, c1_1, c1_2, c1_3);
        unpack_bf16x4(*reinterpret_cast<const uint2*>(cs_base + 2 * stride_cs_tok), c2_0, c2_1, c2_2, c2_3);
      } else {
        c0_0 = __bfloat162float(cs_base[0 * stride_cs_dim + 0 * stride_cs_tok]);
        c0_1 = __bfloat162float(cs_base[1 * stride_cs_dim + 0 * stride_cs_tok]);
        c0_2 = __bfloat162float(cs_base[2 * stride_cs_dim + 0 * stride_cs_tok]);
        c0_3 = __bfloat162float(cs_base[3 * stride_cs_dim + 0 * stride_cs_tok]);
        c1_0 = __bfloat162float(cs_base[0 * stride_cs_dim + 1 * stride_cs_tok]);
        c1_1 = __bfloat162float(cs_base[1 * stride_cs_dim + 1 * stride_cs_tok]);
        c1_2 = __bfloat162float(cs_base[2 * stride_cs_dim + 1 * stride_cs_tok]);
        c1_3 = __bfloat162float(cs_base[3 * stride_cs_dim + 1 * stride_cs_tok]);
        c2_0 = __bfloat162float(cs_base[0 * stride_cs_dim + 2 * stride_cs_tok]);
        c2_1 = __bfloat162float(cs_base[1 * stride_cs_dim + 2 * stride_cs_tok]);
        c2_2 = __bfloat162float(cs_base[2 * stride_cs_dim + 2 * stride_cs_tok]);
        c2_3 = __bfloat162float(cs_base[3 * stride_cs_dim + 2 * stride_cs_tok]);
      }
    }
    if (active) {
      uint2 ns[3];
      #pragma unroll
      for (int s = 0; s < 3; ++s) {
        int32_t src_t = seqlen - 3 + s;
        if (src_t >= 0) {
          ns[s] = *reinterpret_cast<const uint2*>(
              x_seq + static_cast<int64_t>(src_t) * stride_x_tok);
        } else {
          int32_t old_s = s + seqlen;
          if (load_init && old_s == 0) ns[s] = pack_bf16x4(c0_0, c0_1, c0_2, c0_3);
          else if (load_init && old_s == 1) ns[s] = pack_bf16x4(c1_0, c1_1, c1_2, c1_3);
          else if (load_init && old_s == 2) ns[s] = pack_bf16x4(c2_0, c2_1, c2_2, c2_3);
          else ns[s] = make_uint2(0, 0);
        }
      }
      if (cs_vec_ok) {
        *reinterpret_cast<uint2*>(cs_base + 0 * stride_cs_tok) = ns[0];
        *reinterpret_cast<uint2*>(cs_base + 1 * stride_cs_tok) = ns[1];
        *reinterpret_cast<uint2*>(cs_base + 2 * stride_cs_tok) = ns[2];
      } else {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
          const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&ns[s]);
          cs_base[0 * stride_cs_dim + s * stride_cs_tok] = p[0];
          cs_base[1 * stride_cs_dim + s * stride_cs_tok] = p[1];
          cs_base[2 * stride_cs_dim + s * stride_cs_tok] = p[2];
          cs_base[3 * stride_cs_dim + s * stride_cs_tok] = p[3];
        }
      }
    }
  } else if (active) {
    int64_t p_off = static_cast<int64_t>(token_offset);
    unpack_bf16x4(ld_cs_u2(x_seq + (p_off - 3) * stride_x_tok), c0_0, c0_1, c0_2, c0_3);
    unpack_bf16x4(ld_cs_u2(x_seq + (p_off - 2) * stride_x_tok), c1_0, c1_1, c1_2, c1_3);
    unpack_bf16x4(ld_cs_u2(x_seq + (p_off - 1) * stride_x_tok), c2_0, c2_1, c2_2, c2_3);
  }

  __nv_bfloat16* out_base =
      (region == 0 ? v_out_ptr : (region == 1 ? k_out_ptr : q_out_ptr)) +
      out_ch_base + c_off;
  const int64_t out_row_stride =
      (region == 0 ? v_total : (region == 1 ? k_total : q_total));
  const __nv_bfloat16* x_chunk =
      x_seq + static_cast<int64_t>(token_offset) * stride_x_tok;

  uint2 cur = (active && 0 < seg_len) ? ld_cs_u2(x_chunk) : make_uint2(0, 0);
  uint2 nxt = (active && 1 < seg_len) ? ld_cs_u2(x_chunk + stride_x_tok) : make_uint2(0, 0);

  if (region == 0) {
    for (int t = 0; t < seg_len; ++t) {
      uint2 pref = (active && (t + 2) < seg_len)
                       ? ld_cs_u2(x_chunk + static_cast<int64_t>(t + 2) * stride_x_tok)
                       : make_uint2(0, 0);
      float x0 = 0.f, x1 = 0.f, x2 = 0.f, x3 = 0.f;
      if (active) unpack_bf16x4(cur, x0, x1, x2, x3);
      cur = nxt;
      nxt = pref;

      float a0 = silu_fast(b0 + c0_0 * r0.x + c1_0 * r0.y + c2_0 * r0.z + x0 * r0.w);
      float a1 = silu_fast(b1 + c0_1 * r1.x + c1_1 * r1.y + c2_1 * r1.z + x1 * r1.w);
      float a2 = silu_fast(b2 + c0_2 * r2.x + c1_2 * r2.y + c2_2 * r2.z + x2 * r2.w);
      float a3 = silu_fast(b3 + c0_3 * r3.x + c1_3 * r3.y + c2_3 * r3.z + x3 * r3.w);
      c0_0 = c1_0; c0_1 = c1_1; c0_2 = c1_2; c0_3 = c1_3;
      c1_0 = c2_0; c1_1 = c2_1; c1_2 = c2_2; c1_3 = c2_3;
      c2_0 = x0;   c2_1 = x1;   c2_2 = x2;   c2_3 = x3;

      if (active) {
        int64_t src_tok = static_cast<int64_t>(seq_start + token_offset + t);
        int64_t dst_tok = HAS_INV_PERM ? static_cast<int64_t>(inv_perm_ptr[src_tok]) : src_tok;
        st_cs_u2(out_base + dst_tok * out_row_stride, pack_bf16x4(a0, a1, a2, a3));
      }
    }
  } else {
    for (int t = 0; t < seg_len; ++t) {
      uint2 pref = ((t + 2) < seg_len)
                       ? ld_cs_u2(x_chunk + static_cast<int64_t>(t + 2) * stride_x_tok)
                       : make_uint2(0, 0);
      float x0, x1, x2, x3;
      unpack_bf16x4(cur, x0, x1, x2, x3);
      cur = nxt;
      nxt = pref;

      float a0 = silu_fast(b0 + c0_0 * r0.x + c1_0 * r0.y + c2_0 * r0.z + x0 * r0.w);
      float a1 = silu_fast(b1 + c0_1 * r1.x + c1_1 * r1.y + c2_1 * r1.z + x1 * r1.w);
      float a2 = silu_fast(b2 + c0_2 * r2.x + c1_2 * r2.y + c2_2 * r2.z + x2 * r2.w);
      float a3 = silu_fast(b3 + c0_3 * r3.x + c1_3 * r3.y + c2_3 * r3.z + x3 * r3.w);
      c0_0 = c1_0; c0_1 = c1_1; c0_2 = c1_2; c0_3 = c1_3;
      c1_0 = c2_0; c1_1 = c2_1; c1_2 = c2_2; c1_3 = c2_3;
      c2_0 = x0;   c2_1 = x1;   c2_2 = x2;   c2_3 = x3;

      uint2 out_u = pack_bf16x4(a0, a1, a2, a3);
      float y0, y1, y2, y3;
      unpack_bf16x4(out_u, y0, y1, y2, y3);
      float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
      sq += __shfl_xor_sync(0xffffffff, sq, 16);
      sq += __shfl_xor_sync(0xffffffff, sq, 8);
      sq += __shfl_xor_sync(0xffffffff, sq, 4);
      sq += __shfl_xor_sync(0xffffffff, sq, 2);
      sq += __shfl_xor_sync(0xffffffff, sq, 1);
      float inv = rsqrtf(sq + 1e-6f);
      out_u = pack_bf16x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);

      int64_t src_tok = static_cast<int64_t>(seq_start + token_offset + t);
      int64_t dst_tok = HAS_INV_PERM ? static_cast<int64_t>(inv_perm_ptr[src_tok]) : src_tok;
      st_cs_u2(out_base + dst_tok * out_row_stride, out_u);
    }
  }
}

void gdp_conv1d_unpack_l2norm_prefill_sm90(
    tvm::ffi::TensorView x,             // [T, conv_dim] bf16
    tvm::ffi::TensorView weight,        // [conv_dim, 4] fp32 or bf16
    tvm::ffi::TensorView bias,          // [conv_dim] bf16/fp32 (numel 0 if none)
    tvm::ffi::TensorView conv_states,   // [N, conv_dim, 3] bf16
    tvm::ffi::TensorView cache_indices, // [B] int32
    tvm::ffi::TensorView has_init,      // [B] bool/uint8
    tvm::ffi::TensorView q_start_loc,   // [B+1] int32
    tvm::ffi::TensorView inv_perm,      // [T] int32 (numel 0 if none)
    tvm::ffi::TensorView q_out,         // [T, H, 128] bf16
    tvm::ffi::TensorView k_out,         // [T, n, H, 128] bf16
    tvm::ffi::TensorView v_out,         // [T, n, H, V] bf16
    int64_t max_seq_len) {
  const int32_t batch = static_cast<int32_t>(cache_indices.size(0));
  if (batch == 0 || max_seq_len <= 0) return;

  const int32_t v_total = static_cast<int32_t>(v_out.size(1) * v_out.size(2) * v_out.size(3));
  const int32_t k_total = static_cast<int32_t>(k_out.size(1) * k_out.size(2) * k_out.size(3));
  const int32_t q_total = static_cast<int32_t>(q_out.size(1) * q_out.size(2));

  const int32_t num_v_tiles = (v_total + 127) / 128;
  const int32_t num_k_tiles = k_total / 128;
  const int32_t num_q_tiles = q_total / 128;
  const int32_t total_tiles = num_v_tiles + num_k_tiles + num_q_tiles;

  constexpr int BLOCK_M = 32;
  constexpr int WARPS_PER_CTA = 4;

  const int32_t num_chunks_y = static_cast<int32_t>((max_seq_len + BLOCK_M - 1) / BLOCK_M);
  dim3 grid((total_tiles + WARPS_PER_CTA - 1) / WARPS_PER_CTA, num_chunks_y, batch);
  dim3 block(WARPS_PER_CTA * 32);

  const bool has_bias = (bias.numel() > 0);
  const bool bias_is_fp32 =
      has_bias && (bias.dtype().code == kDLFloat && bias.dtype().bits == 32);
  const bool w_fp32 = (weight.dtype().code == kDLFloat && weight.dtype().bits == 32);
  const bool has_inv_perm = (inv_perm.numel() > 0);

  cudaStream_t stream = static_cast<cudaStream_t>(
      TVMFFIEnvGetStream(x.device().device_type, x.device().device_id));

  auto launch = [&](auto b_tag, auto w_tag, auto p_tag) {
    constexpr bool HB = decltype(b_tag)::value;
    constexpr bool WF = decltype(w_tag)::value;
    constexpr bool HP = decltype(p_tag)::value;
    gdp_conv1d_unpack_l2norm_kernel<BLOCK_M, WARPS_PER_CTA, HB, WF, HP>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            weight.data_ptr(),
            HB ? bias.data_ptr() : nullptr,
            bias_is_fp32,
            reinterpret_cast<__nv_bfloat16*>(conv_states.data_ptr()),
            reinterpret_cast<const int32_t*>(cache_indices.data_ptr()),
            reinterpret_cast<const uint8_t*>(has_init.data_ptr()),
            reinterpret_cast<const int32_t*>(q_start_loc.data_ptr()),
            HP ? reinterpret_cast<const int32_t*>(inv_perm.data_ptr()) : nullptr,
            reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
            x.stride(0),
            conv_states.stride(0),
            conv_states.stride(1),
            conv_states.stride(2),
            num_v_tiles,
            num_k_tiles,
            total_tiles,
            v_total,
            k_total,
            q_total);
  };

  auto disp_p = [&](auto b_tag, auto w_tag) {
    if (has_inv_perm) launch(b_tag, w_tag, std::true_type{});
    else launch(b_tag, w_tag, std::false_type{});
  };
  auto disp_w = [&](auto b_tag) {
    if (w_fp32) disp_p(b_tag, std::true_type{});
    else disp_p(b_tag, std::false_type{});
  };
  if (has_bias) disp_w(std::true_type{});
  else disp_w(std::false_type{});
}

}  // namespace sglang::sm90_gdp_conv_prefill
