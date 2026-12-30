// src/models/gemma4/prompt.cpp - the prompt path of a Gemma 4 session (prompt.hpp).
#include "models/gemma4/prompt.hpp"

#include "basalt/model/beside.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <cublas_v2.h>
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/gemma4/experts.hpp"
#include "models/gemma4/model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::models::gemma4 {

namespace bk = basalt::kernels;
namespace fp8 = basalt::prefill::fp8;
namespace fp4 = basalt::prefill::fp4;
namespace mx8 = basalt::prefill::mxfp8;
namespace fp4d = basalt::prefill::fp4_dense;

constexpr int kTypeMxfp8 = 46;

// One allocation carved into the chunk\x27s buffers; with no base it only counts, so the sizing and the allocation agree.
struct PromptPath::Carve {
    uint8_t* base = nullptr;
    size_t at = 0;
    template <class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void PromptPath::layout(Carve& c, const Geometry& g, int64_t F, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool iq) {
    const size_t C = kChunk, E = (size_t) g.n_embd;
    size_t qmax = 0, kmax = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const LayerShape s = g.shape(l);
        qmax = std::max(qmax, (size_t) s.n_head * s.hd);
        kmax = std::max(kmax, (size_t) s.n_kv * s.hd);
    }
    io_ = c.take<int32_t>(2 * C);
    x_ = c.take<float>(C * E), tmp_ = c.take<float>(C * E), mlp_ = c.take<float>(C * E), xn_ = c.take<float>(C * E);
    q_ = c.take<float>(C * qmax), qp_ = c.take<float>(C * qmax), k_ = c.take<float>(C * kmax), v_ = c.take<float>(C * kmax);
    g_ = c.take<float>(C * (size_t) F), u_ = c.take<float>(C * (size_t) F);
    ple_ = g.n_ple > 0 ? c.take<float>(C * (size_t) g.n_layers * g.n_ple) : nullptr;
    const size_t maxk = std::max({E, qmax, (size_t) F});
    act_ = c.take<uint8_t>(fp8::act_bytes((int64_t) C, (int64_t) maxk));
    if (iq) {
        iq_q_ = c.take<uint8_t>(C * (maxk / 32) * 36);
        iq_ple_tmp_ = g.n_ple > 0 ? c.take<float>(C * (size_t) g.n_layers * g.n_ple) : nullptr;
        const size_t w_max = std::max({E * qmax, E * (size_t) F, E * (size_t) g.n_ple});
        iq_w16_ = c.take<uint16_t>(w_max);
        iq_x16_ = c.take<uint16_t>(C * maxk);
    }
    // A dense model's E4M3 caches take no context-wide fp16 buffers: a full layer's attention derives its keys in passes
    // (AttnPrompt::planes) over the run from k_ to act_'s end. While it runs the preparation has read the projections k_
    // and v_ hold, the products have read act_, and g_ and u_ are not written yet; its own rows, q_ and qp_, lie before k_.
    if (c.base) planes_ = k_, plane_bytes_ = (size_t) (c.base + c.at - reinterpret_cast<uint8_t*>(k_));
    if (mlp_nvfp4) a4m_ = c.take<uint8_t>(fp4d::act_bytes((int64_t) C, (int64_t) std::max(E, (size_t) F))), gsm_ = c.take<float>(C);
    size_t one = 0;   // a full layer's cache cell whose keys are its values, where they take context-wide buffers
    if (g.moe() || kv != KvType::F8)
        for (int l = 0; l < g.n_layers; ++l)
            if (g.shape(l).one) one = std::max(one, (size_t) g.shape(l).n_kv * g.shape(l).hd);
    k16_ = one ? c.take<uint16_t>((size_t) context * one) : nullptr;
    v16_ = one && kv != KvType::F16 ? c.take<uint16_t>((size_t) context * one) : nullptr;
    if (!g.moe()) return;
    const size_t NE = (size_t) g.n_expert, P = C * (size_t) g.n_used, Fe = (size_t) g.n_ff_exp;
    tabs_ = c.take<unsigned long long>((size_t) g.n_layers * NE);
    rlog_ = c.take<float>(C * NE), rw_ = c.take<float>(P), ids_ = c.take<int32_t>(P);
    bounds_ = c.take<int32_t>(NE + 1), tile_off_ = c.take<int32_t>(NE + 1), blk_off_ = c.take<int32_t>(NE + 1);
    tok_ = c.take<int32_t>(P), dst_ = c.take<int32_t>(P), exp_ = c.take<int32_t>(P);
    sort_scr_ = c.take<uint8_t>(bk::moe_sort_scratch((int) P, (int) NE));
    a4x_ = c.take<uint8_t>(fp4::token_bytes((int64_t) C, 2 * (int64_t) E)), gsx_ = c.take<float>(C);
    a4h_ = c.take<uint8_t>(fp4::a4_bytes((int64_t) P, 2 * (int64_t) ((Fe + 127) / 128 * 128), (int) NE));
    gsh_ = c.take<float>(fp4::scale_count((int64_t) P, (int) NE));
    h_ = c.take<float>(P * Fe), ex_ = c.take<float>(P * E);
    if (!mxfp8) return;
    const size_t Fk = (Fe + 127) / 128 * 128;   // an MXFP8 down reads whole 128-value blocks: H's columns past Fe stay zero
    mxx_ = c.take<uint8_t>(mx8::act_bytes((int64_t) C, (int64_t) E));
    mxh_ = c.take<uint8_t>(mx8::act_bytes((int64_t) P, (int64_t) Fk));
    h16_ = c.take<uint16_t>(P * Fk), mx_blk_ = c.take<int32_t>(NE + 1);
}

uint64_t PromptPath::bytes(const Geometry& g, int64_t n_ff_pad, bool mlp_nvfp4, int64_t context, KvType kv, bool mxfp8, bool iq) {
    PromptPath p;
    Carve c;
    p.layout(c, g, n_ff_pad, mlp_nvfp4, context, kv, mxfp8, iq);
    return c.at;
}

PromptPath::~PromptPath() {
    if (moe_) cudaStreamSynchronize(moe_);
    end();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], pace_[0], pace_[1], fork_ev_, join_ev_})
        if (e) cudaEventDestroy(e);
    if (moe_) cudaStreamDestroy(moe_);
    if (copy_) cudaStreamDestroy(copy_);
    if (beside_) cudaStreamDestroy(beside_);
    if (staged_) cudaEventDestroy(staged_);
    if (io_h_) cudaFreeHost(io_h_);
    if (iq_cublas_) cublasDestroy(static_cast<cublasHandle_t>(iq_cublas_));
    if (base_) cudaFree(base_);
}

bool PromptPath::init(const Gemma4Model& m, std::string& err) {
    m_ = &m;
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaMallocHost((void**) &io_h_, 2 * (size_t) kChunk * 4) != cudaSuccess ||
        cudaEventCreateWithFlags(&staged_, cudaEventDisableTiming) != cudaSuccess ||
        cudaStreamCreateWithPriority(&copy_, cudaStreamNonBlocking, lo) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&copied_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&done_[1], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&pace_[1], cudaEventDisableTiming) != cudaSuccess) {
        cudaGetLastError();
        err = "out of memory for the prompt path\x27s staging";
        return false;
    }
    if (cudaStreamCreateWithPriority(&beside_, cudaStreamNonBlocking, lo) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot create the prompt path\x27s stream";
        return false;
    }
    if (m.geo().moe() &&
        (cudaStreamCreateWithPriority(&moe_, cudaStreamNonBlocking, lo) != cudaSuccess ||
         cudaEventCreateWithFlags(&fork_ev_, cudaEventDisableTiming) != cudaSuccess ||
         cudaEventCreateWithFlags(&join_ev_, cudaEventDisableTiming) != cudaSuccess)) {
        cudaGetLastError();
        err = "cannot create the prompt path's MoE stream";
        return false;
    }
    if (m.iq() && !iq_cublas_) {
        cublasHandle_t h = nullptr;
        if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(h, CUBLAS_TENSOR_OP_MATH);
            iq_cublas_ = h;
        }
    }
    return unpark(err);
}

void PromptPath::park() {
    if (!base_) return;
    cudaFree(base_);
    base_ = nullptr;
}

bool PromptPath::unpark(std::string& err) {
    if (base_) return true;
    const Gemma4Model& m = *m_;
    Carve c;
    layout(c, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), m.context(), m.kv_type(), m.mxfp8_experts(), m.iq());
    if (cudaMalloc(&base_, c.at) != cudaSuccess) {
        cudaGetLastError();
        base_ = nullptr;
        err = "out of memory for the prompt path\x27s buffers";
        return false;
    }
    c = Carve{static_cast<uint8_t*>(base_)};
    layout(c, m.geo(), m.n_ff_pad(), m.mlp_nvfp4(), m.context(), m.kv_type(), m.mxfp8_experts(), m.iq());
    if (h16_) cudaMemset(h16_, 0, (size_t) kChunk * m.geo().n_used * ((m.geo().n_ff_exp + 127) / 128 * 128) * 2);   // the pad columns stay zero
    return true;
}

bool PromptPath::begin(cudaStream_t st, std::string& err) {
    const Gemma4Model& m = *m_;
    const Geometry& g = m.geo();
    core::ExpertTier* tier = m.tier();
    if (!tier) return true;
    if (!m.experts()->prompt_begin(st, err)) return false;
    // every copy lands (the promotions the last window queued too); with experts off the card, the copies beside the
    // homes give the staging its room (and when copies are lendable, lend if KV took VRAM)
    if (m.stage_experts() > 0) tier->shrink();
    tier->settle();
    const int NE = g.n_expert;
    int most = 0;
    for (int attempt = 0;; ++attempt) {
        ram_.assign((size_t) g.n_layers, {});
        most = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        if (most > m.stage_experts()) {
            if (lent_) { std::string e; tier->reclaim(e, /*restore=*/true); lent_ = false; }
            if (m.stage_experts() > 0) tier->grow();
            err = "the prompt's staging holds " + std::to_string(m.stage_experts()) + " experts a layer, a layer has " +
                  std::to_string(most) + " off the card";
            return false;
        }
        if (most == 0) break;
        stage_n_ = most;
        // zeroed bytes after the last blob: the products' last loads read past it
        const size_t bytes = 2 * (size_t) most * m.stage_slot() + 4096;
        if (cudaMalloc((void**) &staging_, bytes) == cudaSuccess && cudaMemset(staging_, 0, bytes) == cudaSuccess) break;
        cudaGetLastError();
        if (staging_) { cudaFree(staging_); staging_ = nullptr; }
        stage_n_ = 0;
        if (attempt >= 2 || tier->frozen() || tier->main_card_homes() > 0) {
            if (lent_) { std::string e; tier->reclaim(e, /*restore=*/true); lent_ = false; }
            if (m.stage_experts() > 0) tier->grow();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
        const size_t max_bytes = 2 * (size_t) m.stage_experts() * m.stage_slot() + 4096;
        if (attempt == 0 && tier->partial_lend() && tier->lend(max_bytes)) {
            lent_ = true;
        } else {
            tier->lend_all();
            lent_ = true;
        }
    }
    began_ = true;
    std::vector<unsigned long long> tab((size_t) g.n_layers * NE);
    for (int l = 0; l < g.n_layers; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source s = tier->locate(l, e);
            if (s.dev) {
                tab[(size_t) l * NE + e] = (unsigned long long) s.dev;
                continue;
            }
            tab[(size_t) l * NE + e] = (unsigned long long) (staging_ + ((size_t) (l & 1) * stage_n_ + k) * m.stage_slot());
            ram_[(size_t) l].push_back({k++, tier->host_blob(l, e), m.layer(l).blob_bytes});
        }
    }
    if (cudaMemcpyAsync(tabs_, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    return true;
}

void PromptPath::end() {
    if (!began_) return;
    began_ = false;
    if (staging_) {
        cudaStreamSynchronize(copy_);
        cudaFree(staging_);
        staging_ = nullptr;
        stage_n_ = 0;
    }
    if (lent_ && m_->tier()) {
        std::string e;
        if (!m_->tier()->reclaim(e, /*restore=*/true))
            basalt::log::warn("basalt gemma4", "the expert tier stays small after prompt: %s", e.c_str());
        lent_ = false;
    }
    if (m_->stage_experts() > 0 && m_->tier()) m_->tier()->grow();
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    cudaStreamWaitEvent(copy_, done_[b], 0);
    for (const Staged& x : ram_[(size_t) l])
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * m_->stage_slot(), x.host, x.bytes, cudaMemcpyHostToDevice, copy_);
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st, int32_t pad) {
    cudaEventSynchronize(staged_);
    const bool ids = tokens != nullptr || pad >= 0;
    for (int i = 0; i < rows; ++i) {
        if (ids) io_h_[i] = tokens ? tokens[i] : pad;
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    if (ids) cudaMemcpyAsync(io_, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(io_ + kChunk, io_h_ + kChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::chunk(const int32_t* tokens, int rows, int64_t pos0, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const Geometry& g = m_->geo();
    stage(tokens, rows, pos0, st);
    if (m_->iq()) {
        const int et = m_->embedding_type();
        bk::iq_embed_rows(et, m_->embedding(), bk::iq_row_bytes(et, g.n_embd), io_, rows, g.n_embd, x_, st);
        scale_f32(x_, (int64_t) rows * g.n_embd, g.embed_scale, st);
    } else {
        embed_rows(m_->embedding(), io_, rows, g.n_embd, g.embed_scale, x_, st);
    }
    if (g.n_ple > 0) ple_inputs(rows, st);
    layers(rows, pos0, false, caches, st, paced);
}

void PromptPath::picture(const float* emb, int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st) {
    const Geometry& g = m_->geo();
    stage(nullptr, rows, pos0, st, g.n_ple > 0 ? g.pad_token : -1);   // the per-layer inputs read the pad token's row
    cudaMemcpyAsync(x_, emb, (size_t) rows * g.n_embd * sizeof(float), cudaMemcpyHostToDevice, st);
    if (g.n_ple > 0) ple_inputs(rows, st);
    layers(rows, pos0, span, caches, st);
}

// The per-layer embeddings' inputs of every layer for the chunk's rows (x_ their scaled token embeddings, io_ their tokens).
void PromptPath::ple_inputs(int rows, cudaStream_t st) {
    const Geometry& g = m_->geo();
    const Mat& m = m_->ple_model_proj();
    if (m_->iq()) {
        bk::quantize_q8_1_rows(x_, rows, g.n_embd, iq_q_, st);
        bk::native_mmvq(m.gguf_type, m.w, iq_q_, ple_, g.n_embd, (int) m.rows, rows, st);
        const void* tab = m_->ple_table();
        const int32_t* tok = io_;
        if (!tab) ple_disk_stage(tab, tok, rows, g.n_layers, g.n_ple, st);
        const int pt = m_->ple_type();
        const int64_t tw = (int64_t) g.n_layers * g.n_ple;
        bk::iq_embed_rows(pt, tab, bk::iq_row_bytes(pt, tw), tok, rows, tw, iq_ple_tmp_, st);
        ple_combine_f32(ple_, iq_ple_tmp_, m_->ple_proj_norm(), 1.f / std::sqrt((float) g.n_embd), g.ple_scale, g.rms_eps, rows,
                        g.n_layers, g.n_ple, st);
        return;
    }
    fp8::quantize(x_, rows, g.n_embd, g.n_embd, act_, st);
    fp8::gemm(m.w, m.rows, g.n_embd, m.scale, act_, rows, ple_, m.rows, fp8::Epilogue::Store, st);
    ple_combine(ple_, m_->ple_table(), io_, m_->ple_proj_norm(), 1.f / std::sqrt((float) g.n_embd), g.ple_scale, g.rms_eps, rows,
                g.n_layers, g.n_ple, st);
}

// Layer l's per-layer input once its feed-forward's residual is in x_ (ple_layer in session_forward.cpp): into mlp_ the
// projection the layer's end norms and adds.
void PromptPath::ple_layer(int l, int rows, cudaStream_t st) {
    const Gemma4Model& m = *m_;
    const Geometry& g = m.geo();
    const LayerWeights& w = m.layer(l);
    const int E = g.n_embd, n = g.n_ple;
    if (m.iq()) {
        bk::quantize_q8_1_rows(x_, rows, E, iq_q_, st);
        bk::native_mmvq(w.ple_gate.gguf_type, w.ple_gate.w, iq_q_, g_, E, n, rows, st);
        ple_gate_mul_q8_1(g_, n, ple_ + (size_t) l * n, (int64_t) g.n_layers * n, n, rows, iq_q_, st);
        bk::native_mmvq(w.ple_proj.gguf_type, w.ple_proj.w, iq_q_, mlp_, n, E, rows, st);
        return;
    }
    fp8::quantize(x_, rows, E, E, act_, st);
    fp8::gemm(w.ple_gate.w, n, E, w.ple_gate.scale, act_, rows, g_, n, fp8::Epilogue::Store, st);
    ple_gate_mul(g_, n, ple_ + (size_t) l * n, (int64_t) g.n_layers * n, n, rows, st);
    fp8::quantize(g_, rows, n, n, act_, st);
    fp8::gemm(w.ple_proj.w, E, n, w.ple_proj.scale, act_, rows, mlp_, E, fp8::Epilogue::Store, st);
}

void PromptPath::layers(int rows, int64_t pos0, bool span, const std::vector<SegKv>& caches, cudaStream_t st, bool paced) {
    const Gemma4Model& m = *m_;
    const Geometry& g = m.geo();
    const int E = g.n_embd;
    const int64_t F = m.n_ff_pad();
    const float eps = g.rms_eps;
    const int32_t* pos = io_ + kChunk;
    const int n_layers = g.kv_layers();   // the layers after it write no caches, and no one reads a chunk's last state
    if (staging_)
        for (int l = 0; l < std::min(2, n_layers); ++l) issue(l);
    constexpr int kSlice = 2;   // layers a paced slice launches
    for (int l = 0; l < n_layers; ++l) {
        if (paced && l % kSlice == 0) {   // the slice's share of the step budget: its rows times its part of the layers
            const int i = l / kSlice;
            if (i >= 2) cudaEventSynchronize(pace_[i % 2]);   // the slice before the last has run
            model::beside_take(model::beside_slice_cost(rows, std::min(kSlice, n_layers - l), n_layers, pos0));
        }
        const LayerWeights& w = m.layer(l);
        const LayerShape& s = w.sh;
        const int64_t qd = (int64_t) s.n_head * s.hd, kd = (int64_t) s.n_kv * s.hd;
        const bool own = g.owns_kv(l);   // else its keys and values are in an earlier layer's caches: it takes none of its own
        // helper: dequant weight to FP16 and multiply x16[rows, K] * W^T[K, out] -> y[rows, out] via cuBLAS Tensor Cores
        const auto iq_gemm = [&](const Mat& mat, const uint16_t* x16, float* y) {
            cublasHandle_t h = static_cast<cublasHandle_t>(iq_cublas_);
            cublasSetStream(h, st);
            bk::iq_dequant_f16(mat.gguf_type, mat.w, mat.rows * mat.K, iq_w16_, st);
            const float alpha = 1.0f, beta = 0.0f;
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) mat.rows, rows, (int) mat.K,
                         &alpha, iq_w16_, CUDA_R_16F, (int) mat.K, x16, CUDA_R_16F, (int) mat.K,
                         &beta, y, CUDA_R_32F, (int) mat.rows,
                         CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        };
        const bool use_tc = m.iq() && iq_cublas_ && iq_w16_ && iq_x16_ && rows >= 16;
        // attention
        if (m.iq()) {
            bk::rms_norm_rows(x_, w.attn_norm, rows, E, eps, xn_, st);
            if (use_tc && bk::iq_supported(w.q.gguf_type)) {
                f32_to_f16(xn_, iq_x16_, (int64_t) rows * E, st);
                iq_gemm(w.q, iq_x16_, q_);
                if (own) iq_gemm(w.k, iq_x16_, k_);
                if (own && !s.one) iq_gemm(w.v, iq_x16_, v_);
            } else {
                bk::quantize_q8_1_rows(xn_, rows, E, iq_q_, st);
                bk::native_mmvq(w.q.gguf_type, w.q.w, iq_q_, q_, E, (int) qd, rows, st);
                if (own) bk::native_mmvq(w.k.gguf_type, w.k.w, iq_q_, k_, E, (int) kd, rows, st);
                if (own && !s.one) bk::native_mmvq(w.v.gguf_type, w.v.w, iq_q_, v_, E, (int) kd, rows, st);
            }
        } else {
            fp8::rms_norm_quantize(x_, w.attn_norm, eps, rows, E, act_, nullptr, st);
            const fp8::Segment qkv[3] = {{w.q.w, w.q.rows, w.q.scale, q_, qd}, {w.k.w, w.k.rows, w.k.scale, k_, kd},
                                         {w.v.w, w.v.rows, w.v.scale, v_, kd}};
            fp8::gemm_segmented(qkv, !own ? 1 : s.one ? 2 : 3, E, act_, rows, fp8::Epilogue::Store, st);
        }
        Prep p;
        p.q = q_, p.k = k_, p.v = v_, p.ldq = qd, p.ldk = kd, p.ldv = kd, p.pos = pos;
        p.q_norm = w.q_norm, p.k_norm = w.k_norm, p.rope = w.rope, p.eps = eps, p.sh = s, p.kv_type = m.kv_type();
        p.q_out = qp_;
        p.q_only = !own;
        p.kv.c[0] = caches[(size_t) l];
        attn_prep(p, rows, st);
        AttnPrompt a;
        a.q = qp_, a.pos0 = pos0, a.span = span, a.k_norm = w.k_norm, a.rope = w.rope, a.sh = s, a.kv_type = m.kv_type();
        a.kv = caches[(size_t) l];
        if (s.one && k16_) {   // its keys rotated once into fp16, read in place with the values
            const bool unpack_v = m.kv_type() != KvType::F16;
            derive_keys(a.kv, w.k_norm, w.rope, s, m.kv_type(), pos0 + rows, k16_, unpack_v ? v16_ : nullptr, st);
            a.kv = {k16_, unpack_v ? v16_ : a.kv.k, a.kv.cap, 0, unpack_v ? 0 : a.kv.cs};
            a.sh.one = false;
            a.kv_type = KvType::F16;
        } else if (s.one) {   // the same, as many keys at a time as the chunk's spent buffers hold
            a.planes = planes_, a.plane_bytes = plane_bytes_;
        }
        a.out = q_;   // the projections are spent
        attn_prompt(a, rows, st);
        if (m.iq()) {
            if (use_tc && bk::iq_supported(w.o.gguf_type)) {
                f32_to_f16(q_, iq_x16_, (int64_t) rows * qd, st);
                iq_gemm(w.o, iq_x16_, tmp_);
            } else {
                bk::quantize_q8_1_rows(q_, rows, qd, iq_q_, st);
                bk::native_mmvq(w.o.gguf_type, w.o.w, iq_q_, tmp_, (int) qd, E, rows, st);
            }
        } else {
            fp8::quantize(q_, rows, qd, qd, act_, st);
            fp8::gemm(w.o.w, E, qd, w.o.scale, act_, rows, tmp_, E, fp8::Epilogue::Store, st);
        }
        add_norm(x_, tmp_, w.post_attn, eps, rows, E, st);
        FfnEnd fe;
        fe.x = x_, fe.mlp = mlp_, fe.n_post = w.post_ffw, fe.scalar = w.scalar, fe.eps = eps;
        if (g.moe()) {   // fork routed MoE onto moe_ while st runs the dense MLP concurrently
            cudaEventRecord(fork_ev_, st);
            cudaStreamWaitEvent(moe_, fork_ev_, 0);
            const int NE = g.n_expert, k = g.n_used, Fe = g.n_ff_exp, P = rows * k;
            bk::rms_norm_rows(x_, m.ones(), rows, E, eps, xn_, moe_);
            bk::f32_rows_dot(xn_, w.router, rlog_, rows, NE, E, moe_);
            bk::RouterArgs ra;
            ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = 1.f, ra.gate = bk::RouterGate::Softmax;
            bk::router_select(rlog_, nullptr, rows, ra, ids_, rw_, moe_);
            bk::rms_norm_rows(x_, w.pre_ffw2, rows, E, eps, xn_, moe_);
            bk::moe_sort(ids_, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, moe_);
            const unsigned long long* blobs = tabs_ + (size_t) l * NE;
            if (staging_) cudaStreamWaitEvent(moe_, copied_[l & 1], 0);
            const bk::NativeExpertLayout L = bk::native_expert_layout(w.gu_type, w.d_type, E, Fe);
            if (w.gu_type == kTypeMxfp8) {   // E4M3 activations per 32 values; H rounded to fp16 between the products
                const int64_t Fk = (Fe + 127) / 128 * 128;   // the down rows' padded width: H's columns past Fe stay zero
                mx8::plan_blocks(bounds_, NE, mx_blk_, moe_);
                mx8::quantize_tokens(xn_, rows, E, E, mxx_, moe_);
                mx8::Product gu;
                gu.blobs = blobs, gu.w_off = 0, gu.w_rows = 2 * Fe, gu.w_cols = E, gu.n = NE;
                gu.act = mxx_, gu.act_rows = rows, gu.bounds = bounds_, gu.blk_off = mx_blk_, gu.blocks = mx8::max_blocks(P, NE);
                gu.ids = tok_, gu.dst_f16 = h16_, gu.ld_dst = Fk, gu.swiglu = true, gu.gelu = true;
                mx8::run(gu, moe_);
                mx8::quantize_f16(h16_, P, Fk, Fk, mxh_, moe_);
                mx8::Product dn = gu;
                dn.swiglu = false, dn.gelu = false, dn.ids = nullptr, dn.w_off = L.down_off, dn.w_rows = E, dn.w_cols = Fk;
                dn.act = mxh_, dn.act_rows = P, dn.dst_f16 = nullptr, dn.dst = ex_, dn.dst_ids = dst_, dn.ld_dst = E;
                mx8::run(dn, moe_);
            } else {   // NVFP4
                fp4::plan_blocks(bounds_, NE, tile_off_, blk_off_, moe_);
                fp4::quantize_tokens(xn_, rows, E, E, a4x_, gsx_, moe_, true);
                fp4::Product up;
                up.blobs = blobs, up.blk_off = blk_off_, up.blocks = fp4::max_blocks(P, NE), up.n = NE;
                up.w_rows = 2 * Fe, up.w_cols = E, up.a4 = a4x_, up.gs = gsx_, up.bounds = bounds_, up.ids = tok_, up.tokens = rows;
                up.swiglu = true, up.gelu = true, up.tail_off = L.bytes - 16, up.dst = h_, up.ld_dst = Fe, up.two = true;
                fp4::run(up, moe_);
                fp4::quantize(h_, nullptr, bounds_, tile_off_, NE, a4h_, gsh_, Fe, Fe, P, moe_, true);
                fp4::Product dn = up;
                dn.swiglu = false, dn.gelu = false, dn.ids = nullptr, dn.w_off = L.down_off, dn.w_rows = E, dn.w_cols = Fe;
                dn.a4 = a4h_, dn.gs = gsh_, dn.tile_off = tile_off_, dn.dst = ex_, dn.dst_ids = dst_, dn.ld_dst = E;
                fp4::run(dn, moe_);
            }
            if (staging_) {   // the buffer is free for the layer after the next
                cudaEventRecord(done_[l & 1], moe_);
                if (l + 2 < n_layers) issue(l + 2);
            }
            cudaEventRecord(join_ev_, moe_);
            fe.experts = ex_, fe.weights = rw_, fe.k = k, fe.n1 = w.post_ffw1, fe.n2 = w.post_ffw2;
        }
        // the dense MLP runs concurrently on st while routed MoE executes on moe_
        if (m.iq()) {
            bk::rms_norm_rows(x_, w.ffn_norm, rows, E, eps, xn_, st);
            if (use_tc && bk::iq_supported(w.gate.gguf_type) && bk::iq_supported(w.up.gguf_type) && bk::iq_supported(w.down.gguf_type)) {
                f32_to_f16(xn_, iq_x16_, (int64_t) rows * E, st);
                iq_gemm(w.gate, iq_x16_, g_);
                iq_gemm(w.up, iq_x16_, u_);
                gelu_mul(g_, u_, rows, g.n_ff, F, F, g_, st);
                f32_to_f16(g_, iq_x16_, (int64_t) rows * F, st);
                iq_gemm(w.down, iq_x16_, mlp_);
            } else {
                bk::quantize_q8_1_rows(xn_, rows, E, iq_q_, st);
                bk::native_mmvq(w.gate.gguf_type, w.gate.w, iq_q_, g_, E, (int) F, rows, st);
                bk::native_mmvq(w.up.gguf_type, w.up.w, iq_q_, u_, E, (int) F, rows, st);
                gelu_mul_q8_1(g_, u_, rows, g.n_ff, F, iq_q_, st);
                bk::native_mmvq(w.down.gguf_type, w.down.w, iq_q_, mlp_, (int) F, E, rows, st);
            }
        } else if (m.mlp_nvfp4()) {
            fp4d::rms_norm_quantize(x_, w.ffn_norm, eps, rows, E, a4m_, gsm_, nullptr, st);
            fp4d::product(w.gate.w, w.gate.scale, F, E, a4m_, gsm_, rows, g_, F, false, st);
            fp4d::product(w.up.w, w.up.scale, F, E, a4m_, gsm_, rows, u_, F, false, st);
            if (gelu_quantize_fits(F, true)) {   // both products have read a4m_ and gsm_
                gelu_quantize(g_, u_, rows, g.n_ff, F, a4m_, gsm_, st);
            } else {
                gelu_mul(g_, u_, rows, g.n_ff, F, F, g_, st);
                fp4d::quantize(g_, rows, F, F, a4m_, gsm_, st);
            }
            fp4d::product(w.down.w, w.down.scale, E, F, a4m_, gsm_, rows, mlp_, E, false, st);
        } else {
            fp8::rms_norm_quantize(x_, w.ffn_norm, eps, rows, E, act_, nullptr, st);
            const fp8::Segment gu[2] = {{w.gate.w, w.gate.rows, w.gate.scale, g_, F}, {w.up.w, w.up.rows, w.up.scale, u_, F}};
            fp8::gemm_segmented(gu, 2, E, act_, rows, fp8::Epilogue::Store, st);
            if (gelu_quantize_fits(F, false)) {   // the product has read act_
                gelu_quantize(g_, u_, rows, g.n_ff, F, act_, nullptr, st);
            } else {
                gelu_mul(g_, u_, rows, g.n_ff, F, F, g_, st);
                fp8::quantize(g_, rows, F, F, act_, st);
            }
            fp8::gemm(w.down.w, E, F, w.down.scale, act_, rows, mlp_, E, fp8::Epilogue::Store, st);
        }
        if (g.moe()) cudaStreamWaitEvent(st, join_ev_, 0);
        if (g.n_ple > 0) {   // the per-layer input comes between the feed-forward's residual and the layer scalar
            fe.scalar = m.ones();
            fe.next_w = nullptr;
            ffn_end(fe, rows, E, st);
            ple_layer(l, rows, st);
            fe = FfnEnd{};
            fe.x = x_, fe.mlp = mlp_, fe.n_post = w.ple_norm, fe.scalar = w.scalar, fe.eps = eps;
        }
        ffn_end(fe, rows, E, st);
        if (paced && (l % kSlice == kSlice - 1 || l + 1 == n_layers)) cudaEventRecord(pace_[(l / kSlice) % 2], st);
    }
}

}  // namespace basalt::models::gemma4
