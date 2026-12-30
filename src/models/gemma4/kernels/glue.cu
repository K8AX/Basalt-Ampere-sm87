// src/models/gemma4/kernels/glue.cu - the glue between the products (basalt/models/gemma4/kernels.hpp): a block per row,
// its sums in a fixed order, so a row's bits do not depend on the rows beside it.
#include "basalt/models/gemma4/kernels.hpp"

#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <stdexcept>
#include <string>

namespace basalt::models::gemma4 {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;
constexpr int kEndThreads = 1024;   // ffn_end: one block per row reads its k experts' rows, so the block is wide

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("gemma4 ") + what + ": " + cudaGetErrorString(e));
}

// The block's sum of v (every thread gets it), in a fixed order.
template <int T = kThreads>
__device__ float block_sum(float v) {
    __shared__ float part[T / 32];
    __shared__ float total;
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < T / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// 1 / rms of a row of `width` values.
template <int T = kThreads>
__device__ float inv_rms(const float* __restrict__ x, int width, float eps) {
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += T) ss += x[i] * x[i];
    return 1.0f / sqrtf(block_sum<T>(ss) / (float) width + eps);
}

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

__global__ void __launch_bounds__(kThreads) embed_kernel(const uint16_t* table, const int32_t* __restrict__ tokens, int width,
                                                          float scale, float* __restrict__ out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    for (int i = threadIdx.x; i < width; i += kThreads)
        out[(size_t) r * width + i] = __uint_as_float((uint32_t) row[i] << 16) * scale;
}

__global__ void __launch_bounds__(kThreads) add_norm_kernel(float* __restrict__ x, const float* __restrict__ y,
                                                             const float* __restrict__ w, float eps, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x;
    const float* yr = y + (size_t) r * width;
    const float inv = inv_rms(yr, width, eps);
    for (int i = threadIdx.x; i < width; i += kThreads) x[(size_t) r * width + i] += yr[i] * inv * w[i];
}

// grid (slice, row): each block the row's 1 / rms (the whole row: x is only read), then its slice of xr and of the q8_1
// blocks, a warp a block.
__global__ void __launch_bounds__(kThreads) moe_inputs_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps,
                                                              int width, float* __restrict__ xr, bk::Q81Fm* __restrict__ xq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const float* row = x + (size_t) r * width;
    const float inv = inv_rms(row, width, eps);
    const int lane = threadIdx.x & 31, nb = width / 32;
    const int b = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (b >= nb) return;
    const float v = row[b * 32 + lane] * inv;
    xr[(size_t) r * width + b * 32 + lane] = v;
    bk::q8_1_store_fm(v * w[b * 32 + lane], xq, (size_t) r * nb + b, lane);
}

__global__ void __launch_bounds__(kThreads) gelu_pack_kernel(const float* __restrict__ g, const float* __restrict__ u, int n,
                                                              int64_t ld_gu, int64_t ld, uint16_t* __restrict__ act) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i >= ld) return;
    act[r * ld + i] = bk::bf16_from_f32(i < n ? gelu_tanh(g[r * ld_gu + i]) * u[r * ld_gu + i] : 0.f);
}

__global__ void __launch_bounds__(kThreads) gelu_mul_kernel(const float* g, const float* __restrict__ u, int n,
                                                           int64_t ld_gu, int64_t ld, float* out) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int64_t i = (int64_t) blockIdx.x * kThreads + threadIdx.x;
    if (i >= ld) return;
    out[r * ld + i] = i < n ? gelu_tanh(g[r * ld_gu + i]) * u[r * ld_gu + i] : 0.f;
}

constexpr int kQuantThreads = 512;   // gelu_quantize: a thread takes runs of 16 values and holds their products between the
constexpr int kQuantRuns = 3;        // row's maximum and their rounding, at most this many runs (rows of up to 24,576)
constexpr int kTokenTile = 256;      // the FP4 products' activation scales: tiles of 256 tokens x 16 scales

// The block's largest v (every thread gets it; v is not negative).
template <int T>
__device__ float block_max(float v) {
    __shared__ float part[T / 32];
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < T / 32; ++i) v = fmaxf(v, part[i]);
    return v;
}

// One block a row: gelu_mul's products held in registers, the row's maximum, then the products rounded with the scales
// that prefill/fp4_dense.cu's quantize_kernel (FP4) or prefill/fp8_gemm.cu's takes from it, the same expressions in the same
// order. kv4_e2m1_code rounds as cvt.rn.satfinite.e2m1x2 does there: this library is not built for the a-variant of the
// architecture, which has that instruction. `gs`: the rows' fp32 scales; `scales` (FP4): the scales of 16 values. g and u are
// the kernel before's output, so they are not __restrict__: no load of theirs may move above pdl_wait.
template <bool FP4>
__global__ void __launch_bounds__(kQuantThreads) gelu_quantize_kernel(const float* g, const float* u, int n, int cols, int rows,
                                                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                                                      float* __restrict__ gs) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.x, tid = threadIdx.x, runs = cols / 16;
    // FP4: the scales of the row's token tile, its 16-scale piece kt at kt * kTokenTile * 16
    uint8_t* srow = scales + (FP4 ? ((size_t) (r / kTokenTile) * (cols / 256) * kTokenTile + r % kTokenTile) * 16 : 0);
    if (FP4 && r >= rows) {   // a padding row of the last token tile: zero scales, no codes
        for (int kt = tid; kt < cols / 256; kt += kQuantThreads)
            *reinterpret_cast<uint4*>(srow + (size_t) kt * kTokenTile * 16) = make_uint4(0, 0, 0, 0);
        return;
    }
    const float* gr = g + (size_t) r * cols;
    const float* ur = u + (size_t) r * cols;
    float4 v[kQuantRuns][4];
    float m[kQuantRuns], amax = 0.f;
#pragma unroll
    for (int j = 0; j < kQuantRuns; ++j) {
        const int b = j * kQuantThreads + tid;
        m[j] = 0.f;
        if (b < runs) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int c = 16 * b + 4 * i;
                const float4 x = *reinterpret_cast<const float4*>(gr + c), y = *reinterpret_cast<const float4*>(ur + c);
                const float4 p = make_float4(c < n ? gelu_tanh(x.x) * y.x : 0.f, c + 1 < n ? gelu_tanh(x.y) * y.y : 0.f,
                                             c + 2 < n ? gelu_tanh(x.z) * y.z : 0.f, c + 3 < n ? gelu_tanh(x.w) * y.w : 0.f);
                m[j] = fmaxf(m[j], fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                v[j][i] = p;
            }
            amax = fmaxf(amax, m[j]);
        }
    }
    amax = block_max<kQuantThreads>(amax);
    if constexpr (FP4) {
        const float q = amax * (1.0f / (6.0f * 448.0f));
        if (tid == 0) gs[r] = q;
        const float raw_inv_q = q > 0.0f ? 1.0f / q : 0.0f;
        const float inv_q = isfinite(raw_inv_q) ? raw_inv_q : 0.0f;
#pragma unroll
        for (int j = 0; j < kQuantRuns; ++j) {
            const int b = j * kQuantThreads + tid;
            if (b < runs) {
                const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m[j] * inv_q * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
                const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
                const float sd_q = sd * q;
                const float raw_inv = sd_q > 0.0f ? 1.0f / sd_q : 0.0f;
                const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
                uint32_t w[2] = {0u, 0u};   // value i in nibble i
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 p = v[j][i];
                    const uint32_t four = bk::kv4_e2m1_code(p.x * inv) | (bk::kv4_e2m1_code(p.y * inv) << 4) |
                                          (bk::kv4_e2m1_code(p.z * inv) << 8) | (bk::kv4_e2m1_code(p.w * inv) << 12);
                    w[i >> 1] |= four << (16 * (i & 1));
                }
                *reinterpret_cast<uint2*>(codes + (size_t) r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
                srow[(size_t) (b / 16) * kTokenTile * 16 + (b & 15)] = (uint8_t) sb;
            }
        }
    } else {
        if (tid == 0) gs[r] = amax / 448.0f;
        const float raw_inv = amax > 0.0f ? 448.0f / amax : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
#pragma unroll
        for (int j = 0; j < kQuantRuns; ++j) {
            const int b = j * kQuantThreads + tid;
            if (b < runs) {
                uint32_t w[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 p = v[j][i];
                    const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(p.x * inv, p.y * inv), __NV_SATFINITE, __NV_E4M3);
                    const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(p.z * inv, p.w * inv), __NV_SATFINITE, __NV_E4M3);
                    w[i] = (uint32_t) lo | ((uint32_t) hi << 16);
                }
                *reinterpret_cast<uint4*>(codes + (size_t) r * cols + 16 * b) = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    }
}

// One row: the experts' sum (slot order) and the MLP output normed and added, the sum normed, the residual and the scalar.
// `buf` holds the row's experts' sum while the norms read it.
__global__ void __launch_bounds__(kEndThreads) ffn_end_kernel(FfnEnd f, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    extern __shared__ float sm[];   // [2][width]: the MLP part, then the experts' sum
    const int r = blockIdx.x;
    float* a = sm;
    float* b = sm + width;
    const float* mlp = f.mlp + (size_t) r * width;
    if (f.experts) {
        for (int i = threadIdx.x; i < width; i += kEndThreads) {
            float s = 0.f;
            for (int k = 0; k < f.k; ++k) s += f.weights[(size_t) r * f.k + k] * f.experts[((size_t) r * f.k + k) * width + i];
            b[i] = s;
        }
        __syncthreads();
        const float i1 = inv_rms<kEndThreads>(mlp, width, f.eps);
        const float i2 = inv_rms<kEndThreads>(b, width, f.eps);
        for (int i = threadIdx.x; i < width; i += kEndThreads) a[i] = mlp[i] * i1 * f.n1[i] + b[i] * i2 * f.n2[i];
    } else {
        for (int i = threadIdx.x; i < width; i += kEndThreads) a[i] = mlp[i];
    }
    __syncthreads();
    const float ip = inv_rms<kEndThreads>(a, width, f.eps);
    const float sc = f.scalar[0];
    float* x = f.x + (size_t) r * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kEndThreads) {
        const float v = (x[i] + a[i] * ip * f.n_post[i]) * sc;
        x[i] = v;
        b[i] = v;   // each thread rereads its own values
        ss += v * v;
    }
    if (!f.next_w) return;
    const float in = 1.0f / sqrtf(block_sum<kEndThreads>(ss) / (float) width + f.eps);
    for (int i = threadIdx.x; i < width; i += kEndThreads) {
        const float v = b[i] * in * f.next_w[i];
        if (f.act) static_cast<uint16_t*>(f.act)[(size_t) r * width + i] = bk::bf16_from_f32(v);
        if (f.xn) f.xn[(size_t) r * width + i] = v;
    }
}

__global__ void softcap_kernel(float* __restrict__ x, int64_t n, float cap) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const float inv = 1.0f / cap;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = cap * tanhf(x[i] * inv);
}

constexpr int kRingThreads = 256;

// grid (layer, row): the layer's `width` values of the row's context projection normed (a row of the layer's own norm), the
// token table's values added, both scaled; each thread's values are its own, the sum is the block's in a fixed order.
__global__ void __launch_bounds__(kThreads) ple_combine_kernel(float* __restrict__ ctx, const uint16_t* table,
                                                                const int32_t* __restrict__ tokens, const float* __restrict__ w,
                                                                float proj_scale, float tok_scale, float eps, int n_layers, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int l = blockIdx.x, r = blockIdx.y;
    const int64_t at = (int64_t) l * width, row = (int64_t) n_layers * width;
    float* seg = ctx + (size_t) r * row + at;
    const uint16_t* tok = table + (size_t) tokens[r] * row + at;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = seg[i] * proj_scale;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float c = seg[i] * proj_scale * inv * w[i];
        const float t = __uint_as_float((uint32_t) tok[i] << 16) * tok_scale;
        seg[i] = (c + t) * 0.70710678118654752f;
    }
}

__global__ void __launch_bounds__(kThreads) ple_gate_mul_kernel(float* __restrict__ g, int64_t ld_g, const float* __restrict__ in,
                                                                 int64_t ld_in, int n) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int i = blockIdx.x * kThreads + threadIdx.x;
    if (i < n) g[r * ld_g + i] = gelu_tanh(g[r * ld_g + i]) * in[r * ld_in + i];
}

// One block: the rows with a pair off the card, then (when any) the ticket, the choices, those rows' inputs and the ring.
template <typename Mask>
__global__ void __launch_bounds__(kRingThreads) moe_ring_kernel(const int32_t* __restrict__ ids, int rows, int k,
                                                                const unsigned long long* __restrict__ tab,
                                                                const float* __restrict__ xr, const float* __restrict__ w,
                                                                int width, int layer, float* x_m, int32_t* ids_m, MoeBell* bell,
                                                                uint32_t* seq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    __shared__ Mask off_rows;
    __shared__ uint32_t stopped;
    const int n = rows * k;
    if (threadIdx.x == 0) off_rows = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += kRingThreads) {
        const int e = ids[i];
        if (e >= 0 && !tab[e]) atomicOr(&off_rows, Mask{1} << (i / k));
    }
    __syncthreads();
    const Mask m = off_rows;
    if (!m) return;
    uint32_t ticket = 0;
    if (threadIdx.x == 0) {
        ticket = *seq + 1;
        if (!ticket) ticket = 1;
        *seq = ticket;
        stopped = bk::doorbell_load_acquire(&bell->abort);
    }
    __syncthreads();
    if (stopped) return;
    for (int i = threadIdx.x; i < n; i += kRingThreads) ids_m[i] = ids[i];
    for (int r = 0; r < rows; ++r)
        if (m >> r & Mask{1})
            for (int c = threadIdx.x; c < width; c += kRingThreads) x_m[(size_t) r * width + c] = xr[(size_t) r * width + c] * w[c];
    if (threadIdx.x == 0) bk::doorbell_store_relaxed(&bell->ticket, ticket);
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) bk::doorbell_store_release(&bell->ring, 1u | (uint32_t) layer << 8 | (uint32_t) rows << 16);
}

constexpr int kMergeThreads = 256;

// Block p: a pair off the card takes row p of the host's rows once its ticket is done; the card's pairs stay.
__global__ void __launch_bounds__(kMergeThreads) moe_merge_kernel(const int32_t* __restrict__ ids,
                                                                  const unsigned long long* __restrict__ tab,
                                                                  const float* host_rows, float* __restrict__ out, int width,
                                                                  MoeBell* bell, const uint32_t* seq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int p = blockIdx.x, e = ids[p];
    if (e < 0 || tab[e]) return;
    __shared__ uint32_t taken;
    if (threadIdx.x == 0) taken = bk::doorbell_spin(&bell->done, *seq, &bell->abort, 8);
    __syncthreads();
    if (!taken) return;
    float* o = out + (size_t) p * width;
    for (int c = threadIdx.x; c < width; c += kMergeThreads) o[c] = __ldcv(host_rows + (size_t) p * width + c);
}

}  // namespace

__global__ void scale_f32_kernel(float* __restrict__ x, int64_t n, float scale) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] *= scale;
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}

__global__ void __launch_bounds__(kThreads) ple_combine_f32_kernel(float* __restrict__ ctx, const float* __restrict__ tok_f32,
                                                                    const float* __restrict__ w, float proj_scale, float tok_scale,
                                                                    float eps, int n_layers, int width) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int l = blockIdx.x, r = blockIdx.y;
    const int64_t at = (int64_t) l * width, row = (int64_t) n_layers * width;
    float* seg = ctx + (size_t) r * row + at;
    const float* tok = tok_f32 + (size_t) r * row + at;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = seg[i] * proj_scale;
        ss += v * v;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float c = seg[i] * proj_scale * inv * w[i];
        const float t = tok[i] * tok_scale;
        seg[i] = (c + t) * 0.70710678118654752f;
    }
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float scale, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(embed_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, table, tokens, width, scale, out);
    check("embed_rows");
}

void add_norm(float* x, const float* y, const float* w, float eps, int rows, int width, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(add_norm_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, y, w, eps, width);
    check("add_norm");
}

void moe_inputs(const float* x, const float* w, float eps, int rows, int width, float* xr, void* xq, void* stream) {
    if (rows <= 0) return;
    if (width % 32) throw std::invalid_argument("gemma4 moe_inputs: a width not a multiple of 32");
    const int slices = (width / 32 + kThreads / 32 - 1) / (kThreads / 32);
    bk::launch_pdl(moe_inputs_kernel, dim3((unsigned) slices, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, w, eps,
                   width, xr, (bk::Q81Fm*) xq);
    check("moe_inputs");
}

void gelu_pack(const float* g, const float* u, int rows, int n, int64_t ld_gu, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gelu_pack_kernel, dim3((unsigned) ((ld + kThreads - 1) / kThreads), (unsigned) rows), dim3(kThreads), 0,
                   (cudaStream_t) stream, g, u, n, ld_gu, ld, (uint16_t*) act);
    check("gelu_pack");
}

void gelu_mul(const float* g, const float* u, int rows, int n, int64_t ld_gu, int64_t ld, float* out, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(gelu_mul_kernel, dim3((unsigned) ((ld + kThreads - 1) / kThreads), (unsigned) rows), dim3(kThreads), 0,
                   (cudaStream_t) stream, g, u, n, ld_gu, ld, out);
    check("gelu_mul");
}

bool gelu_quantize_fits(int64_t ld, bool fp4) {
    return ld >= 16 * kQuantThreads && ld <= 16 * kQuantThreads * kQuantRuns && ld % (fp4 ? 256 : 64) == 0;
}

void gelu_quantize(const float* g, const float* u, int rows, int n, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    const bool fp4 = gs != nullptr;
    if (ld <= 0 || ld > 16 * kQuantThreads * kQuantRuns || ld % (fp4 ? 256 : 64))
        throw std::invalid_argument("gemma4 gelu_quantize: a width it does not take");
    if ((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u) | reinterpret_cast<uintptr_t>(act)) & 15)
        throw std::invalid_argument("gemma4 gelu_quantize: rows not 16-byte aligned");
    const cudaStream_t st = (cudaStream_t) stream;
    uint8_t* codes = static_cast<uint8_t*>(act);
    if (fp4) {   // the grid covers the last token tile's padding rows, whose scales the product reads
        uint8_t* scales = codes + (size_t) rows * (size_t) (ld / 2);
        const int padded = (rows + kTokenTile - 1) / kTokenTile * kTokenTile;
        bk::launch_pdl(gelu_quantize_kernel<true>, dim3((unsigned) padded), dim3(kQuantThreads), 0, st, g, u, n, (int) ld, rows,
                       codes, scales, gs);
    } else {     // the row scales follow the codes, on a 16-byte boundary
        float* row_scales = reinterpret_cast<float*>(codes + (((size_t) rows * (size_t) ld + 15) & ~(size_t) 15));
        bk::launch_pdl(gelu_quantize_kernel<false>, dim3((unsigned) rows), dim3(kQuantThreads), 0, st, g, u, n, (int) ld, rows,
                       codes, (uint8_t*) nullptr, row_scales);
    }
    check("gelu_quantize");
}

void ffn_end(const FfnEnd& f, int rows, int width, void* stream) {
    if (rows <= 0) return;
    const size_t smem = (size_t) 2 * width * sizeof(float);
    cudaFuncSetAttribute(ffn_end_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
    bk::launch_pdl(ffn_end_kernel, dim3((unsigned) rows), dim3(kEndThreads), smem, (cudaStream_t) stream, f, width);
    check("ffn_end");
}

namespace {
// The per-layer token table left on disk: one pinned staging table per stream.
struct PleDisk {
    int fd = -1;
    uint64_t offset = 0;
    int64_t vocab = 0;
    size_t row_bytes = 0;
    struct Stage {
        uint16_t* rows = nullptr;
        int32_t* ids = nullptr;
        int cap = 0;
        size_t row_bytes = 0;
    };
    std::map<void*, Stage> stages;
    std::mutex mu;
} ple_disk;

// Queues the token-id copy and the SSD read on the stream, so it works inside graph capture.
// One staging buffer per (stream, token pointer, rows), kept for the life of the process: graphs replay it.
struct PleStage {
    uint16_t* rows = nullptr;
    int32_t* ids = nullptr;
    int32_t* want = nullptr;
    int n = 0, fd = -1;
    size_t row_bytes = 0;
    uint64_t offset = 0;
    int64_t vocab = 0;
};
#ifndef _WIN32
constexpr size_t kPleCacheSlots = 8192;   // direct-mapped host cache (~69 MiB for Q6_K E4B)
struct PleCache {
    std::vector<int32_t> tags;
    std::vector<char> data;
    size_t row_bytes = 0;
    uint64_t offset = 0;
    int fd = -1;
    std::mutex mu;
} ple_cache;

void CUDART_CB ple_read(void* p) {
    PleStage& s = *static_cast<PleStage*>(p);
    std::lock_guard<std::mutex> lock(ple_cache.mu);
    if (ple_cache.fd != s.fd || ple_cache.offset != s.offset || ple_cache.row_bytes != s.row_bytes) {
        ple_cache.fd = s.fd;
        ple_cache.offset = s.offset;
        ple_cache.row_bytes = s.row_bytes;
        ple_cache.tags.assign(kPleCacheSlots, -1);
        ple_cache.data.resize(kPleCacheSlots * s.row_bytes);
    }
    for (int i = 0; i < s.n; ++i) {
        const int32_t id = s.want[i];
        if (id < 0 || id >= s.vocab) {
            std::fprintf(stderr, "gemma4: ple token out of range\n");
            std::abort();
        }
        char* dst = reinterpret_cast<char*>(s.rows) + (size_t) i * s.row_bytes;
        const size_t slot = (size_t) id & (kPleCacheSlots - 1);
        char* entry = ple_cache.data.data() + slot * s.row_bytes;
        if (ple_cache.tags[slot] != id) {
            const off_t at = (off_t) (s.offset + (uint64_t) id * s.row_bytes);
            for (size_t got = 0; got < s.row_bytes;) {
                const ssize_t n = pread(s.fd, entry + got, s.row_bytes - got, at + (off_t) got);
                if (n <= 0) {
                    std::fprintf(stderr, "gemma4: reading the per-layer table failed\n");
                    std::abort();
                }
                got += (size_t) n;
            }
            ple_cache.tags[slot] = id;
        }
        std::memcpy(dst, entry, s.row_bytes);
    }
}
#endif
void ple_from_disk(const uint16_t*& table, const int32_t*& tokens, int rows, int n_layers, int width, void* stream) {
#ifdef _WIN32
    throw std::runtime_error("gemma4: the per-layer table can only be read from disk on Linux");
#else
    std::lock_guard<std::mutex> lock(ple_disk.mu);
    if (ple_disk.fd < 0) throw std::runtime_error("gemma4: no per-layer table");
    static std::map<std::tuple<void*, const void*, int>, PleStage> stages;
    PleStage& s = stages[std::make_tuple(stream, (const void*) tokens, rows)];
    if (!s.rows) {
        s.n = rows;
        s.fd = ple_disk.fd;
        s.offset = ple_disk.offset;
        s.vocab = ple_disk.vocab;
        s.row_bytes = ple_disk.row_bytes ? ple_disk.row_bytes : (size_t) n_layers * (size_t) width * sizeof(uint16_t);
        cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
        cudaThreadExchangeStreamCaptureMode(&mode);
        const bool ok = cudaHostAlloc(&s.rows, (size_t) rows * s.row_bytes, cudaHostAllocMapped) == cudaSuccess &&
                        cudaHostAlloc(&s.ids, (size_t) rows * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess &&
                        cudaHostAlloc(&s.want, (size_t) rows * sizeof(int32_t), cudaHostAllocMapped) == cudaSuccess;
        cudaThreadExchangeStreamCaptureMode(&mode);
        if (!ok) throw std::runtime_error("gemma4: ple staging memory");
        for (int i = 0; i < rows; ++i) s.ids[i] = i;
    }
    cudaError_t e = cudaMemcpyAsync(s.want, tokens, (size_t) rows * sizeof(int32_t), cudaMemcpyDefault, (cudaStream_t) stream);
    if (e == cudaSuccess) e = cudaLaunchHostFunc((cudaStream_t) stream, ple_read, &s);
    if (e != cudaSuccess) throw std::runtime_error(std::string("gemma4: ple queue: ") + cudaGetErrorName(e));
    table = s.rows;
    tokens = s.ids;
#endif
}
}  // namespace

void ple_set_disk(int fd, uint64_t offset, int64_t vocab) {
    std::lock_guard<std::mutex> lock(ple_disk.mu);
    ple_disk.fd = fd;
    ple_disk.offset = offset;
    ple_disk.vocab = vocab;
    ple_disk.row_bytes = 0;
}

void ple_set_disk_typed(int fd, uint64_t offset, int64_t vocab, size_t row_bytes) {
    std::lock_guard<std::mutex> lock(ple_disk.mu);
    ple_disk.fd = fd;
    ple_disk.offset = offset;
    ple_disk.vocab = vocab;
    ple_disk.row_bytes = row_bytes;
}

void ple_disk_stage(const void*& table, const int32_t*& tokens, int rows, int n_layers, int width, void* stream) {
    const uint16_t* raw = static_cast<const uint16_t*>(table);
    ple_from_disk(raw, tokens, rows, n_layers, width, stream);
    table = raw;
}

void scale_f32(float* x, int64_t n, float scale, void* stream) {
    if (n <= 0 || scale == 1.0f) return;
    scale_f32_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(x, n, scale);
    check("scale_f32");
}

__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = __float2half_rn(src[i]);
}

void f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    f32_to_f16_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
        src, reinterpret_cast<__half*>(dst), n);
    check("f32_to_f16");
}

void bf16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, (cudaStream_t) stream>>>(
        static_cast<const uint16_t*>(src), dst, n);
    check("bf16_to_f32");
}

// Warp-per-q8_1-block fused quantizers (eliminates intermediate FP32 global-memory round-trips).
__global__ void __launch_bounds__(kThreads) bf16_to_q8_1_kernel(const uint16_t* __restrict__ src, int width,
                                                                 bk::Q81Fm* __restrict__ xq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y, lane = threadIdx.x & 31, nb = width / 32;
    const int b = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (b >= nb) return;
    const float v = __uint_as_float((uint32_t) src[(size_t) r * width + b * 32 + lane] << 16);
    bk::q8_1_store_fm(v, xq, (size_t) r * nb + b, lane);
}

__global__ void __launch_bounds__(kThreads) gelu_mul_q8_1_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                                  int n, int64_t ld, bk::Q81Fm* __restrict__ xq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y, lane = threadIdx.x & 31, nb = (int) (ld / 32);
    const int b = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (b >= nb) return;
    const int64_t i = (int64_t) b * 32 + lane;
    const float v = i < n ? gelu_tanh(g[(size_t) r * ld + i]) * u[(size_t) r * ld + i] : 0.f;
    bk::q8_1_store_fm(v, xq, (size_t) r * nb + b, lane);
}

__global__ void __launch_bounds__(kThreads) ple_gate_mul_q8_1_kernel(float* __restrict__ g, int64_t ld_g,
                                                                      const float* __restrict__ in, int64_t ld_in,
                                                                      int n, bk::Q81Fm* __restrict__ xq) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int r = blockIdx.y, lane = threadIdx.x & 31, nb = n / 32;
    const int b = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (b >= nb) return;
    const int i = b * 32 + lane;
    const float v = gelu_tanh(g[(size_t) r * ld_g + i]) * in[(size_t) r * ld_in + i];
    g[(size_t) r * ld_g + i] = v;
    bk::q8_1_store_fm(v, xq, (size_t) r * nb + b, lane);
}

void bf16_to_q8_1(const void* src, int rows, int width, void* xq, void* stream) {
    if (rows <= 0) return;
    if (width % 32) throw std::invalid_argument("gemma4 bf16_to_q8_1: width not a multiple of 32");
    const int slices = (width / 32 + kThreads / 32 - 1) / (kThreads / 32);
    bk::launch_pdl(bf16_to_q8_1_kernel, dim3((unsigned) slices, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream,
                   static_cast<const uint16_t*>(src), width, (bk::Q81Fm*) xq);
    check("bf16_to_q8_1");
}

void gelu_mul_q8_1(const float* g, const float* u, int rows, int n, int64_t ld, void* xq, void* stream) {
    if (rows <= 0) return;
    if (ld % 32) throw std::invalid_argument("gemma4 gelu_mul_q8_1: width not a multiple of 32");
    const int slices = ((int) (ld / 32) + kThreads / 32 - 1) / (kThreads / 32);
    bk::launch_pdl(gelu_mul_q8_1_kernel, dim3((unsigned) slices, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream,
                   g, u, n, ld, (bk::Q81Fm*) xq);
    check("gelu_mul_q8_1");
}

void ple_gate_mul_q8_1(float* g, int64_t ld_g, const float* in, int64_t ld_in, int n, int rows, void* xq, void* stream) {
    if (rows <= 0) return;
    if (n % 32) throw std::invalid_argument("gemma4 ple_gate_mul_q8_1: width not a multiple of 32");
    const int slices = (n / 32 + kThreads / 32 - 1) / (kThreads / 32);
    bk::launch_pdl(ple_gate_mul_q8_1_kernel, dim3((unsigned) slices, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream,
                   g, ld_g, in, ld_in, n, (bk::Q81Fm*) xq);
    check("ple_gate_mul_q8_1");
}

void ple_combine_f32(float* ctx, const float* tok_f32, const float* w, float proj_scale, float tok_scale,
                     float eps, int rows, int n_layers, int width, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(ple_combine_f32_kernel, dim3((unsigned) n_layers, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream,
                   ctx, tok_f32, w, proj_scale, tok_scale, eps, n_layers, width);
    check("ple_combine_f32");
}

void ple_combine(float* ctx, const uint16_t* table, const int32_t* tokens, const float* w, float proj_scale, float tok_scale,
                 float eps, int rows, int n_layers, int width, void* stream) {
    if (rows <= 0) return;
    if (!table) ple_from_disk(table, tokens, rows, n_layers, width, stream);
    bk::launch_pdl(ple_combine_kernel, dim3((unsigned) n_layers, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, ctx,
                   table, tokens, w, proj_scale, tok_scale, eps, n_layers, width);
    check("ple_combine");
}

void ple_gate_mul(float* g, int64_t ld_g, const float* in, int64_t ld_in, int n, int rows, void* stream) {
    if (rows <= 0) return;
    bk::launch_pdl(ple_gate_mul_kernel, dim3((unsigned) ((n + kThreads - 1) / kThreads), (unsigned) rows), dim3(kThreads), 0,
                   (cudaStream_t) stream, g, ld_g, in, ld_in, n);
    check("ple_gate_mul");
}

void softcap(float* x, int64_t n, float cap, void* stream) {
    if (n <= 0) return;
    bk::launch_pdl(softcap_kernel, dim3(1024), dim3(256), 0, (cudaStream_t) stream, x, n, cap);
    check("softcap");
}

void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xr, const float* w, int width,
              int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows > kBatchRows || rows * k > kMoePairs || layer < 0 || layer > 0xff)
        throw std::invalid_argument("gemma4 moe_ring: rows, pairs or layer");
    if (rows <= 32)
        bk::launch_pdl(moe_ring_kernel<uint32_t>, dim3(1), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, xr, w, width, layer,
                       x_m, ids_m, bell, seq);
    else
        bk::launch_pdl(moe_ring_kernel<unsigned long long>, dim3(1), dim3(kRingThreads), 0, (cudaStream_t) stream, ids, rows, k, tab, xr, w, width, layer,
                       x_m, ids_m, bell, seq);
    check("moe_ring");
}

void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
               MoeBell* bell, const uint32_t* seq, void* stream) {
    if (rows <= 0) return;
    if (rows * k > kMoePairs) throw std::invalid_argument("gemma4 moe_merge: pairs");
    bk::launch_pdl(moe_merge_kernel, dim3((unsigned) (rows * k)), dim3(kMergeThreads), 0, (cudaStream_t) stream, ids, tab, host_rows,
                   out, width, bell, seq);
    check("moe_merge");
}

}  // namespace basalt::models::gemma4
