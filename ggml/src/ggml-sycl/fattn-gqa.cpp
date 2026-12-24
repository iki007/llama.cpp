// GQA prompt attention on XMX (Xe2), GGML_SYCL_FA_GQA=N (off by default; N = smallest batch it takes).
//
// One work-group = one KV head x 8 query tokens. Sub-group s holds query head s of that KV head (G <= 16 heads), so
// each 64-key block of K and V is loaded once into SLM (from an f16 or q8_0 cache, no f16 copy of the cache) and used
// by all G heads. Per block and sub-group: S = Q K^T (8 x 64, f16 DPAS), online softmax in log2 units, O += P V
// (8 x 128). Blocks whose mask is -inf for all 8 tokens are skipped (causal tail, other sequences of a unified cache).
// Written for Muse Glimmer (head 128, 32 heads on 2 KV heads) after oneDNN's SDPA slowed by a third past n_kv ~67K.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "common.hpp"
#include "fattn-gqa.hpp"

#if defined(GGML_SYCL_SUPPORT_XMX) && !(defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_FA_GQA_BUILD 1
#else
#define GGML_SYCL_FA_GQA_BUILD 0
#endif

namespace {
constexpr int GQA_D   = 128;           // head size
constexpr int GQA_NSG = 16;            // sub-groups a work-group = most query heads per KV head
constexpr int GQA_WG  = GQA_NSG * 16;  // work-items
constexpr int GQA_TQ  = 16;            // query tokens a work-group (two 8-row DPAS tiles a sub-group)
constexpr int GQA_BK  = 32;            // keys a block (64 spills 3.5 KB a thread at 256 registers)
constexpr int GQA_KV_SHORT = 8192;     // n_kv this short or shorter: this kernel
constexpr int GQA_KV_LONG  = 66560;    // n_kv this long or longer: this kernel; between the two: oneDNN
constexpr float GQA_LOG2E = 1.4426950408889634f;
constexpr float GQA_MINF  = -1.0e30f;  // finite start of the running max: no inf - inf
}

bool ggml_sycl_flash_attn_ext_gqa_supported(int device, const ggml_tensor * dst) {
    GGML_UNUSED(device);
#if !GGML_SYCL_FA_GQA_BUILD
    GGML_UNUSED(dst);
    return false;
#else
    if (g_ggml_sycl_fa_gqa <= 0 || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (sinks || Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (Q->ne[0] != GQA_D || K->ne[0] != GQA_D || V->ne[0] != GQA_D) {
        return false;
    }
    if (Q->ne[1] < g_ggml_sycl_fa_gqa || K->ne[1] % GQA_BK != 0 || V->ne[1] != K->ne[1]) {
        return false;
    }
    // oneDNN's micro_sdpa is faster for mid-length KV, but slows by ~1.8x past n_kv ~67K (measured on B70, oneDNN 2026.1):
    // take short KV (sliding-window layers, short prompts) and long KV, leave the middle to oneDNN.
    if (K->ne[1] > GQA_KV_SHORT && K->ne[1] < GQA_KV_LONG) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > GQA_NSG) {
        return false;
    }
    if (K->type != V->type || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0)) {
        return false;
    }
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 2 != 0 || t->nb[2] % 2 != 0 || (uintptr_t) t->data % 2 != 0) {
            return false;
        }
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (mask && (mask->type != GGML_TYPE_F16 || mask->nb[0] != sizeof(sycl::half) || mask->ne[2] != 1 ||
                 mask->ne[3] != 1 || mask->ne[0] < K->ne[1] || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    // dst rows are written as [d, H, q] contiguous
    if (dst->ne[0] != GQA_D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || !ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_FA_GQA_BUILD

namespace {
namespace mat  = sycl::ext::oneapi::experimental::matrix;
namespace imat = sycl::ext::intel::experimental::matrix;

template <typename Body> struct gqa_big_grf {  // 256 registers a thread, 16-lane sub-groups
    Body body;
    void operator()(sycl::nd_item<2> it) const { body(it); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256>,
                                                            sycl::ext::oneapi::experimental::sub_group_size<16> };
    }
};

struct gqa_params {
    const char *  Q;
    const char *  K;
    const char *  V;
    const char *  mask;
    float *       dst;
    float         qscale;  // kq_scale * log2(e), folded into Q
    int           G;       // query heads per KV head
    int           H;       // query heads
    int           nq;      // query tokens
    int           nkv;     // keys (multiple of GQA_BK)
    int64_t       nb01, nb02;
    int64_t       nb11, nb12;
    int64_t       nb21, nb22;
    int64_t       nb31;
};

// values 8 c .. 8 c + 7 of one key row (f16 or q8_0), as floats
template <bool Q8> inline void gqa_load8(const char * row, int c, float * out) {
    if constexpr (Q8) {
        const block_q8_0 * blk = (const block_q8_0 *) row + c / 4;
        const float        d   = (float) blk->d;
        const uint16_t *   q2  = (const uint16_t *) (blk->qs + (c % 4) * 8);   // 2-byte aligned
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t w = q2[i];
            out[2 * i]     = d * (float) (int8_t) (w & 0xFF);
            out[2 * i + 1] = d * (float) (int8_t) (w >> 8);
        }
    } else {
        const sycl::half * h = (const sycl::half *) row + c * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = (float) h[i];
        }
    }
}

// Q (f32, strided, [d, nq, H]) * qscale -> Q^T f16 [H][d][qpad], tokens past nq zero
void gqa_q_to_f16t(const gqa_params & p, sycl::half * qt, int qpad, dpct::queue_ptr stream) {
    const int64_t n = (int64_t) p.H * GQA_D * qpad;
    stream->parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> ix) {
        const int64_t i  = ix[0];
        const int     t  = (int) (i % qpad);
        const int     dd = (int) ((i / qpad) % GQA_D);
        const int     h  = (int) (i / ((int64_t) GQA_D * qpad));
        float v = 0.0f;
        if (t < p.nq) {
            v = ((const float *) (p.Q + (int64_t) h * p.nb02 + (int64_t) t * p.nb01))[dd] * p.qscale;
        }
        qt[i] = (sycl::half) v;
    });
}

// One work-group = one KV head x 16 tokens; sub-group s = query head s. Transposed: S^T = K Q^T (8 keys x 16 tokens a
// tile) and O^T += V^T P^T (8 dims x 16 tokens), so lane = token: the softmax statistics are per lane, no reductions.
template <bool Q8, int BK> void gqa_launch(const gqa_params p, const sycl::half * qt, int qpad, int nkvh,
                                           dpct::queue_ptr stream) {
    constexpr int NK = BK / 8;    // 8-key tiles of S^T
    constexpr int MS = BK + 1;    // mask row stride: lanes (tokens) read one column without bank conflicts
    const int ntiles = qpad / GQA_TQ;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::half, 1> sK(sycl::range<1>(BK * GQA_D), cgh);              // K [key][d]
        sycl::local_accessor<sycl::half, 1> sVT(sycl::range<1>(GQA_D * BK), cgh);             // V^T [d][key]
        sycl::local_accessor<sycl::half, 1> sPT(sycl::range<1>(GQA_NSG * BK * GQA_TQ), cgh);  // P^T [sg][key][token]
        sycl::local_accessor<float, 1>      sM(sycl::range<1>(GQA_TQ * MS), cgh);             // mask * log2(e) [token][key]

        auto body = [=](sycl::nd_item<2> it) {
            auto          sg   = it.get_sub_group();
            const int     tid  = (int) it.get_local_id(1);
            const int     s    = tid / 16;
            const int     t0   = (int) it.get_group(0) * GQA_TQ;
            const int     kvh  = (int) it.get_group(1);
            const bool    act  = s < p.G;
            const int     h    = kvh * p.G + (act ? s : 0);
            const char *  Kh   = p.K + kvh * p.nb12;
            const char *  Vh   = p.V + kvh * p.nb22;
            auto lsp = [](sycl::half * ptr) {
                return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(ptr);
            };
            auto gsp = [](const sycl::half * ptr) {
                return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                    const_cast<sycl::half *>(ptr));
            };
            const sycl::half * qh = qt + (int64_t) h * GQA_D * qpad + t0;   // Q^T [d][token] of this head and tile
            sycl::half *       Ps = &sPT[s * BK * GQA_TQ];

            mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, 8, 16> o[GQA_D / 8];
#pragma unroll
            for (int j = 0; j < GQA_D / 8; ++j) {
                mat::joint_matrix_fill(sg, o[j], 0.0f);
            }
            float m = GQA_MINF, l = 0.0f;   // this lane's token

            for (int kb = 0; kb < p.nkv; kb += BK) {
                bool any = false;
                for (int e = tid; e < GQA_TQ * BK; e += GQA_WG) {
                    const int t = e / BK, c = e % BK;
                    float v = 0.0f;
                    if (t0 + t < p.nq) {
                        v = p.mask ? (float) ((const sycl::half *) (p.mask + (int64_t) (t0 + t) * p.nb31))[kb + c] * GQA_LOG2E : 0.0f;
                        any = any || v > GQA_MINF;
                    }
                    sM[t * MS + c] = v;
                }
                if (!sycl::any_of_group(it.get_group(), any)) {
                    continue;
                }
                // K: lanes = consecutive 8-value chunks of one key, one 16-byte store each
                for (int u = tid; u < BK * (GQA_D / 8); u += GQA_WG) {
                    const int c = u % (GQA_D / 8), key = u / (GQA_D / 8);
                    float x[8];
                    gqa_load8<Q8>(Kh + (int64_t) (kb + key) * p.nb11, c, x);
                    sycl::vec<sycl::half, 8> hv;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        hv[i] = (sycl::half) x[i];
                    }
                    *reinterpret_cast<sycl::vec<sycl::half, 8> *>(&sK[key * GQA_D + c * 8]) = hv;
                }
                // V^T: lanes = consecutive keys, so each SLM store of a value row is contiguous
                for (int u = tid; u < BK * (GQA_D / 8); u += GQA_WG) {
                    const int key = u % BK, c = u / BK;
                    float x[8];
                    gqa_load8<Q8>(Vh + (int64_t) (kb + key) * p.nb21, c, x);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sVT[(c * 8 + i) * BK + key] = (sycl::half) x[i];
                    }
                }
                sycl::group_barrier(it.get_group());

                if (act) {
                    // S^T = K Q^T: NK tiles of 8 keys x 16 tokens
                    mat::joint_matrix<sycl::sub_group, float, mat::use::accumulator, 8, 16> st[NK];
#pragma unroll
                    for (int n = 0; n < NK; ++n) {
                        mat::joint_matrix_fill(sg, st[n], 0.0f);
                    }
#pragma unroll
                    for (int k = 0; k < GQA_D / 16; ++k) {
                        mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, 16, 16, mat::layout::row_major> qb;
                        mat::joint_matrix_load(sg, qb, gsp(qh + (int64_t) k * 16 * qpad), qpad);
#pragma unroll
                        for (int n = 0; n < NK; ++n) {
                            mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, 8, 16, mat::layout::row_major> ka;
                            mat::joint_matrix_load(sg, ka, lsp(&sK[n * 8 * GQA_D + k * 16]), GQA_D);
                            mat::joint_matrix_mad(sg, st[n], ka, qb, st[n]);
                        }
                    }
                    // online softmax down this lane's column (one token); the op test checks that lane = column
                    float bm = GQA_MINF;
#pragma unroll
                    for (int n = 0; n < NK; ++n) {
                        imat::joint_matrix_apply(sg, st[n], [&](float & v, size_t r, size_t c) {
                            v += sM[c * MS + n * 8 + r];
                            bm = sycl::fmax(bm, v);
                        });
                    }
                    const float mn    = sycl::fmax(m, bm);
                    const float alpha = sycl::exp2(m - mn);
                    m = mn;
                    float rs = 0.0f;
#pragma unroll
                    for (int n = 0; n < NK; ++n) {
                        imat::joint_matrix_apply(sg, st[n], [&](float & v, size_t r, size_t c) {
                            const float pv = sycl::exp2(v - mn);
                            rs += pv;
                            Ps[(n * 8 + r) * GQA_TQ + c] = (sycl::half) pv;
                        });
                    }
                    l = l * alpha + rs;
                    if (sycl::any_of_group(sg, alpha != 1.0f)) {   // the running max rarely moves after the first blocks
#pragma unroll
                        for (int j = 0; j < GQA_D / 8; ++j) {
                            imat::joint_matrix_apply(sg, o[j], [&](float & v, size_t, size_t) { v *= alpha; });
                        }
                    }
                    sycl::group_barrier(sg);
                    // O^T += V^T P^T
#pragma unroll
                    for (int k = 0; k < BK / 16; ++k) {
                        mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::b, 16, 16, mat::layout::row_major> pb;
                        mat::joint_matrix_load(sg, pb, lsp(Ps + k * 16 * GQA_TQ), GQA_TQ);
#pragma unroll
                        for (int j = 0; j < GQA_D / 8; ++j) {
                            mat::joint_matrix<sycl::sub_group, sycl::half, mat::use::a, 8, 16, mat::layout::row_major> va;
                            mat::joint_matrix_load(sg, va, lsp(&sVT[j * 8 * BK + k * 16]), BK);
                            mat::joint_matrix_mad(sg, o[j], va, pb, o[j]);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());   // before the next block overwrites sM, K and V^T
            }

            if (act) {
                const float il = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
                for (int j = 0; j < GQA_D / 8; ++j) {
                    imat::joint_matrix_apply(sg, o[j], [&](float & v, size_t r, size_t c) {
                        const int t = t0 + (int) c;
                        if (t < p.nq) {
                            p.dst[((int64_t) t * p.H + h) * GQA_D + j * 8 + r] = v * il;
                        }
                    });
                }
            }
        };
        cgh.parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) ntiles, (size_t) nkvh * GQA_WG),
                                           sycl::range<2>(1, GQA_WG)),
                         gqa_big_grf<decltype(body)>{ body });
    });
}
}  // namespace

void ggml_sycl_flash_attn_ext_gqa(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    gqa_params p;
    p.Q      = (const char *) Q->data;
    p.K      = (const char *) K->data;
    p.V      = (const char *) V->data;
    p.mask   = mask ? (const char *) mask->data : nullptr;
    p.dst    = (float *) dst->data;
    p.qscale = kq_scale * GQA_LOG2E;
    p.H      = (int) Q->ne[2];
    p.G      = (int) (Q->ne[2] / K->ne[2]);
    p.nq     = (int) Q->ne[1];
    p.nkv    = (int) K->ne[1];
    p.nb01 = Q->nb[1]; p.nb02 = Q->nb[2];
    p.nb11 = K->nb[1]; p.nb12 = K->nb[2];
    p.nb21 = V->nb[1]; p.nb22 = V->nb[2];
    p.nb31 = mask ? mask->nb[1] : 0;

    const int qpad = (p.nq + GQA_TQ - 1) / GQA_TQ * GQA_TQ;
    ggml_sycl_pool_alloc<sycl::half> q16(ctx.pool(), (size_t) p.H * qpad * GQA_D);
    gqa_q_to_f16t(p, q16.get(), qpad, ctx.stream());
    const int nkvh = (int) K->ne[2];
    if (K->type == GGML_TYPE_Q8_0) {
        gqa_launch<true, GQA_BK>(p, q16.get(), qpad, nkvh, ctx.stream());
    } else {
        gqa_launch<false, GQA_BK>(p, q16.get(), qpad, nkvh, ctx.stream());
    }
}

#else

void ggml_sycl_flash_attn_ext_gqa(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn-gqa: built without XMX");
}

#endif
