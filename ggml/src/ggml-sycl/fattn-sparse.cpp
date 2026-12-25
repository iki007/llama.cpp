#include "fattn.hpp"
#include "fattn-sparse.hpp"
#include "xmx.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;
static constexpr int64_t SPARSE_FA_MAX_ROWS  = 8;   // query rows (tokens x streams) handled one by one

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// Unordered output is fine: softmax over the selected set is permutation invariant.
static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g) {
    constexpr size_t WG = 256;
    const size_t global = (size_t) GGML_PAD(n_kv, (int64_t) WG);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n_kv || !sycl::isfinite((float) mask[i])) {
                return;
            }

            sycl::atomic_ref<int32_t,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(*count);

            const int32_t pos = ctr.fetch_add(1);
            if (pos < (int32_t) n_kv_g) {
                indices[pos] = (int32_t) i;
            }
        });
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code. Padding slots are zeroed.
static void sparse_fa_gather_rows(sycl::queue * stream,
                                  const uint8_t * __restrict__ src,
                                  uint8_t * __restrict__ dst,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const size_t row_size,
                                  const size_t src_nb1,
                                  const size_t src_nb2,
                                  const int64_t n_kv_g,
                                  const int64_t n_head) {
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);
    const size_t words = row_size / sizeof(uint32_t);

    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_kv_g, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            uint32_t * dst_row =
                (uint32_t *) (dst + ((size_t) (h * n_kv_g + slot)) * row_size);

            if (slot >= (int64_t) *count) {
                dst_row[w] = 0;
                return;
            }

            const uint32_t * src_row =
                (const uint32_t *) (src + (size_t) indices[slot] * src_nb1 +
                                    (size_t) h * src_nb2);
            dst_row[w] = src_row[w];
        });
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_applicable(const ggml_tensor * dst, int64_t & n_kv_g_out) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // src[5]: kv_rows, the mask columns are not cache rows then
    if (!Q || !K || !V || !mask || dst->src[5] || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // decode only (a few drafted tokens and/or parallel streams); prefill amortises the scan already
    if (Q->ne[1] * Q->ne[3] > SPARSE_FA_MAX_ROWS) {
        return false;
    }
    if (K->ne[3] != Q->ne[3] || V->ne[3] != Q->ne[3] || mask->ne[2] != 1 || mask->ne[3] != Q->ne[3] ||
        mask->ne[1] < Q->ne[1]) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }

    // nb[1] may stride over heads (interleaved cache); only ne[0] must be contiguous
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    const int64_t n_kv_g = GGML_PAD((int64_t) n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    if (n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1]) {
        return false;
    }

    n_kv_g_out = n_kv_g;
    return true;
}

#if defined(GGML_SYCL_DMMV_HAS_ESIMD)
#    include <sycl/ext/intel/esimd.hpp>
#    include <sycl/ext/intel/experimental/grf_size_properties.hpp>

// Prompt attention over the finite mask positions only: one thread per query token collects them, computes the scores of
// all heads against the shared K row (MQA) with XMX, then the softmax and the sum over V.
// K and V rows are read once per query, so it pays off when the context is much longer than n_kv_max.
static constexpr int64_t SPARSE_FA_PROMPT_MIN_RATIO = 8;

struct sparse_fa_prompt_kernel {
    static constexpr int D = 256; // head size
    static constexpr int H = 16;  // query heads

    const char *       q_d;
    const sycl::half * k_d;
    const sycl::half * v_d;
    const char *       m_d;
    float *            dst_d;
    int32_t *          idx_d; // [cap, n_q]
    float *            bias_d; // [cap, n_q]
    float *            p_d;   // [H, cap, n_q]
    size_t             q_nb1, q_nb2, m_nb1;
    int64_t            n_kv, cap;
    float              scale;

    [[intel::sycl_explicit_simd]] void operator()(sycl::nd_item<1> it) const {
        using namespace sycl::ext::intel::esimd;
        const int64_t      iq   = it.get_global_id(0);
        const sycl::half * m    = (const sycl::half *) (m_d + iq * m_nb1);
        int32_t *          idx  = idx_d + iq * cap;
        float *            bias = bias_d + iq * cap;
        float *            p    = p_d + iq * cap * H;

        // the selected positions
        int cnt = 0;
        for (int64_t i = 0; i < n_kv; i += 32) {
            const simd<sycl::half, 32> mv   = block_load<sycl::half, 32>(m + i, properties{ alignment<4> });
            uint32_t                   bits = pack_mask(mv > sycl::half(-65000.0f));
            while (bits != 0 && cnt < cap) {
                const int b = fbl(bits);
                bits &= bits - 1;
                idx[cnt]  = (int32_t) (i + b);
                bias[cnt] = (float) (sycl::half) mv[b];
                ++cnt;
            }
        }
        const int n_sel = cnt;
        while (cnt % 16 != 0) { // whole blocks of 16 keys
            idx[cnt]  = 0;
            bias[cnt] = -1e30f;
            ++cnt;
        }

        // scores: [8 keys, H] += K[8 keys, 16 dims] * Q[16 dims, H]
        {
            simd<sycl::half, D * H> qv; // pairs of dims interleaved over the heads
            auto                    qv32 = qv.template bit_cast_view<uint32_t>();
            for (int h = 0; h < H; ++h) {
                const float *       qp = (const float *) (q_d + iq * q_nb1 + h * q_nb2);
                simd<sycl::half, D> qh = block_load<float, D>(qp, properties{ alignment<4> }) * scale;
                qv32.template select<D / 2, H>(h) = qh.template bit_cast_view<uint32_t>().read();
            }
            simd<float, H> mx = -1e30f;
            for (int i = 0; i < cnt; i += 8) {
                simd<sycl::half, 8 * D> kb;
                for (int r = 0; r < 8; ++r) {
                    kb.template select<D, 1>(r * D) = block_load<sycl::half, D>(k_d + (int64_t) idx[i + r] * D, properties{ alignment<4> });
                }
                simd<float, 8 * H> s = 0.0f;
                for (int c = 0; c < D / 16; ++c) {
                    simd<sycl::half, 8 * 16> a;
                    for (int r = 0; r < 8; ++r) {
                        a.template select<16, 1>(r * 16) = kb.template select<16, 1>(r * D + c * 16);
                    }
                    const simd<sycl::half, 256> b = qv.template select<256, 1>(c * 256);
                    s = xmx::dpas<8, 8, float>(s, b, a);
                }
                const simd<float, 8> bi = block_load<float, 8>(bias + i, properties{ alignment<4> });
                for (int r = 0; r < 8; ++r) {
                    s.template select<H, 1>(r * H) += (float) bi[r];
                    mx = max<float, H>(mx, s.template select<H, 1>(r * H));
                }
                block_store<float, 8 * H>(p + i * H, s, properties{ alignment<4> });
            }
            // softmax without the division, the sum is applied to the output
            simd<float, H> sum = 0.0f;
            for (int i = 0; i < cnt; ++i) {
                const simd<float, H> e = exp(block_load<float, H>(p + i * H, properties{ alignment<4> }) - mx);
                sum += e;
                block_store<float, H>(p + i * H, e, properties{ alignment<4> });
            }
            block_store<float, H>(bias, n_sel > 0 ? simd<float, H>(1.0f / sum) : simd<float, H>(0.0f), properties{ alignment<4> });
        }

        // output: [8 heads, 16 dims] += P[8 heads, 16 keys] * V[16 keys, 16 dims], 64 dims at a time
        const simd<float, H> inv = block_load<float, H>(bias, properties{ alignment<4> });
        for (int d0 = 0; d0 < D; d0 += 64) {
            simd<float, 64 * H> acc = 0.0f; // [16 dims, H, 4]
            for (int i = 0; i < cnt; i += 16) {
                simd<sycl::half, 16 * 64> vb;
                for (int r = 0; r < 16; ++r) {
                    vb.template select<64, 1>(r * 64) = block_load<sycl::half, 64>(v_d + (int64_t) idx[i + r] * D + d0, properties{ alignment<4> });
                }
                const simd<float, 16 * H>  pf = block_load<float, 16 * H>(p + i * H, properties{ alignment<4> });
                simd<sycl::half, 16 * H>   ph = pf;
                simd<sycl::half, 16 * H>   a; // [16 keys, H]
                for (int h = 0; h < H; ++h) {
                    a.template select<16, 1>(h * 16) = ph.template select<16, H>(h);
                }
                for (int c = 0; c < 4; ++c) {
                    simd<sycl::half, 256> b;
                    for (int r = 0; r < 8; ++r) {
                        b.template select<16, 2>(r * 32)     = vb.template select<16, 1>((2 * r) * 64 + c * 16);
                        b.template select<16, 2>(r * 32 + 1) = vb.template select<16, 1>((2 * r + 1) * 64 + c * 16);
                    }
                    for (int h = 0; h < H; h += 8) {
                        simd<float, 128>            o  = acc.template select<128, 1>(c * 256 + h * 16);
                        const simd<sycl::half, 128> ah = a.template select<128, 1>(h * 16);
                        o = xmx::dpas<8, 8, float>(o, b, ah);
                        acc.template select<128, 1>(c * 256 + h * 16) = o;
                    }
                }
            }
            for (int h = 0; h < H; ++h) {
                for (int c = 0; c < 4; ++c) {
                    const simd<float, 16> o = acc.template select<16, 1>(c * 256 + h * 16) * (float) inv[h];
                    block_store<float, 16>(dst_d + (iq * H + h) * D + d0 + c * 16, o, properties{ alignment<4> });
                }
            }
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> };
    }
};

static bool sparse_fa_prompt(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (!Q || !K || !V || !mask || dst->src[5] || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    constexpr int D = sparse_fa_prompt_kernel::D;
    constexpr int H = sparse_fa_prompt_kernel::H;

    const int64_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t cap      = GGML_PAD(n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    const int64_t n_q      = Q->ne[1];
    const int64_t n_kv     = K->ne[1];
    if (n_kv_max <= 0 || cap * SPARSE_FA_PROMPT_MIN_RATIO > n_kv || n_q <= SPARSE_FA_MAX_ROWS || n_kv % 32 != 0 ||
        ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f ||
        Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16 ||
        Q->ne[0] != D || K->ne[0] != D || V->ne[0] != D || Q->ne[2] != H || K->ne[2] != 1 || V->ne[2] != 1 ||
        Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        mask->ne[0] < n_kv || mask->ne[1] < n_q || Q->nb[0] != sizeof(float) ||
        K->nb[0] != sizeof(sycl::half) || V->nb[0] != sizeof(sycl::half) ||
        K->nb[1] != D * sizeof(sycl::half) || V->nb[1] != D * sizeof(sycl::half) || mask->nb[1] % 4 != 0 ||
        ggml_sycl_info().devices[ctx.device].hw_info.arch != gpu_arch::intel_gpu_bmg_g31) {
        return false;
    }

    ggml_sycl_pool_alloc<int32_t> idx(ctx.pool(), cap * n_q);
    ggml_sycl_pool_alloc<float>   bias(ctx.pool(), cap * n_q);
    ggml_sycl_pool_alloc<float>   p(ctx.pool(), cap * H * n_q);

    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(n_q), sycl::range<1>(1)),
        sparse_fa_prompt_kernel{ (const char *) Q->data, (const sycl::half *) K->data, (const sycl::half *) V->data,
                                 (const char *) mask->data, (float *) dst->data, idx.get(), bias.get(), p.get(),
                                 Q->nb[1], Q->nb[2], mask->nb[1], n_kv, cap, ggml_get_op_params_f32(dst, 0) });
    return true;
}
#endif

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
#if defined(GGML_SYCL_DMMV_HAS_ESIMD)
    if (sparse_fa_enabled() && sparse_fa_prompt(ctx, dst)) {
        return true;
    }
#endif

    int64_t n_kv_g = 0;
    if (!sparse_fa_enabled() || !sparse_fa_applicable(dst, n_kv_g)) {
        return false;
    }

    // every query row has its own finite set: run each token of each stream as a single-row node
    const int64_t n_q      = dst->src[0]->ne[1];
    const int64_t n_stream = dst->src[0]->ne[3];
    if (n_q * n_stream > 1) {
        for (int64_t s = 0; s < n_stream; ++s) {
            for (int64_t i = 0; i < n_q; ++i) {
                ggml_tensor Q_r = *dst->src[0];
                ggml_tensor K_r = *dst->src[1];
                ggml_tensor V_r = *dst->src[2];
                ggml_tensor M_r = *dst->src[3];
                ggml_tensor D_r = *dst;

                Q_r.data = (char *) Q_r.data + s*Q_r.nb[3] + i*Q_r.nb[1];
                K_r.data = (char *) K_r.data + s*K_r.nb[3];
                V_r.data = (char *) V_r.data + s*V_r.nb[3];
                M_r.data = (char *) M_r.data + s*M_r.nb[3] + i*M_r.nb[1];
                D_r.data = (char *) D_r.data + s*D_r.nb[3] + i*D_r.nb[2]; // dst: [n_embd_v, n_head, n_q, n_stream]

                Q_r.ne[1] = M_r.ne[1] = D_r.ne[2] = 1;
                Q_r.ne[3] = K_r.ne[3] = V_r.ne[3] = M_r.ne[3] = D_r.ne[3] = 1;

                D_r.src[0] = &Q_r;
                D_r.src[1] = &K_r;
                D_r.src[2] = &V_r;
                D_r.src[3] = &M_r;

                ggml_sycl_flash_attn_ext(ctx, &D_r);
            }
        }
        return true;
    }

    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    // reset with a kernel: on Level Zero a queue memset is not always ordered before the next kernel
    stream->single_task([=]() { *d_cnt = 0; });

    sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                           d_idx, d_cnt, n_kv, n_kv_g);

    sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt,
                          k_row, K->nb[1], K->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt,
                          v_row, V->nb[1], V->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                          d_idx, d_cnt, n_kv_g, n_rows_m,
                          mask->nb[1] / sizeof(sycl::half));

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt = 0;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        fprintf(stderr, "[FA-SPARSE] n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d%s\n",
                (long long) n_kv, ggml_get_op_params_i32(dst, 4),
                (long long) n_kv_g, (int) h_cnt,
                h_cnt > (int32_t) n_kv_g ? "  OVERFLOW" : "");
    }

    // shallow copies retargeted at the gathered buffers; kernels are unchanged
    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_g;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_g * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_g * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_g;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_g * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_g * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering this path

    ggml_sycl_flash_attn_ext(ctx, &dst_g);

    return true;
}
