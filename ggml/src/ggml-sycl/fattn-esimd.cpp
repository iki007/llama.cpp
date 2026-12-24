// ESIMD flash-attention prefill for Xe2 (GGML_SYCL_FA_ESIMD=1, off by default).
//
// Shape: head size 128, 16 query heads per KV head, f32 Q, f16 K/V (any row/head stride), f32 dst [D][H][q].
// One ESIMD thread = one query position x one KV head = the 16 query rows of a GQA group. No SLM, no barriers:
//   S[16 x 16 keys] = Q (A, registers, pre-scaled by scale*log2 e) x K^T (B: transposed d32 2D block load = VNNI)
//   m = the first block's exact row max; later d = S - m, and only rows where some d > 8 are shifted by their max d
//   (rare), with the matching rescale; P = exp2(d) <= 2^8. Row sums are kept in 8 lanes per row (the two lane
//   halves of a block added first) and reduced once at the end.
//   Proofs (exact arithmetic, Lean 4) and float checks (Z3): development-runs/llamacpp-muse-glimmer-2026-12-19/formal/
//   O[16 x 128]    += P (A, f16) x V (B: VNNI-transformed 2D block load)
// Query t sees key j when j <= t + off (off < 0: every key). Each thread of a 32-thread work-group also prefetches
// 1/8 of the K/V block two blocks ahead into L1, so the group shares one stream of K/V. Each K and V chunk is loaded
// one chunk ahead of the dpas that uses it, so the loads overlap the matrix unit (v5; -13..-17 % against loading each
// chunk right before its dpas). The 8-lane row sums free the 8 registers the second buffer needs (256 GRF, no spill).

#include "fattn-esimd.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstdlib>

namespace esimd  = sycl::ext::intel::esimd;
namespace xmx    = sycl::ext::intel::esimd::xmx;
namespace xesimd = sycl::ext::intel::experimental::esimd;
namespace syclex = sycl::ext::oneapi::experimental;
using fp16 = sycl::half;

namespace {

constexpr int FA_D  = 128;  // head size
constexpr int FA_G  = 16;   // query heads per KV head = rows per thread
constexpr int FA_KB = 16;   // keys per block
constexpr int FA_WG = 32;   // threads per work-group
constexpr int FA_PF = 2;    // prefetch distance in blocks

struct fa_esimd_args {
    const float * Q;
    const fp16 *  K;
    const fp16 *  V;
    float *       O;
    int64_t q_tok, q_head;       // Q strides in floats
    int64_t k_head, v_head;      // K/V head strides in halves
    int     kv_pitch_b;          // K/V row stride in bytes (same for both)
    int     n_q, n_q_pad, n_kv, n_head, off;
    float   scale_log2;
};

template <typename Op>
ESIMD_INLINE esimd::simd<float, 16> row_reduce16(esimd::simd<float, 256> m, Op op) {
    auto v  = m.bit_cast_view<float, 16, 16>();
    esimd::simd<float, 128> a = op(v.select<16, 1, 8, 1>(0, 0).read(), v.select<16, 1, 8, 1>(0, 8).read());
    auto va = a.bit_cast_view<float, 16, 8>();
    esimd::simd<float, 64> b = op(va.select<16, 1, 4, 1>(0, 0).read(), va.select<16, 1, 4, 1>(0, 4).read());
    auto vb = b.bit_cast_view<float, 16, 4>();
    esimd::simd<float, 32> c = op(vb.select<16, 1, 2, 1>(0, 0).read(), vb.select<16, 1, 2, 1>(0, 2).read());
    auto vc = c.bit_cast_view<float, 16, 2>();
    return op(vc.select<16, 1, 1, 1>(0, 0).read(), vc.select<16, 1, 1, 1>(0, 1).read());
}

struct fmax_op {
    template <typename T> ESIMD_INLINE T operator()(T a, T b) const { return esimd::max(a, b); }
};

struct fa_esimd_kernel {
    fa_esimd_args a;

    void operator()(sycl::nd_item<1> ndi) const SYCL_ESIMD_KERNEL {
        const int gid = (int) ndi.get_global_id(0);
        const int lid = (int) ndi.get_local_id(0);
        const int g   = gid / a.n_q_pad;   // KV head
        const int t   = gid % a.n_q_pad;   // query position
        if (t >= a.n_q) {
            return;
        }

        // Q -> A operands, [r(2)][c(8)][row(8)][16 dims] f16, pre-scaled
        esimd::simd<fp16, 2 * 8 * 128> Qa;
#pragma unroll
        for (int h = 0; h < FA_G; ++h) {
            esimd::simd<float, FA_D> q = esimd::block_load<float, FA_D>(a.Q + t * a.q_tok + (int64_t) (g * FA_G + h) * a.q_head);
            q *= a.scale_log2;
            esimd::simd<fp16, FA_D> qh = q;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                Qa.select<16, 1>((((h / 8) * 8 + c) * 8 + (h % 8)) * 16) = qh.select<16, 1>(c * 16);
            }
        }

        esimd::simd<float, 2 * 8 * 128> Oacc = 0.0f;   // [r][dc][row][16 dims]
        esimd::simd<float, 16>  mrow = 0.0f;
        esimd::simd<float, 128> Lsum = 0.0f;   // per-lane partial row sums [row][8 lanes]

        const int limit = a.off >= 0 && t + a.off + 1 < a.n_kv ? t + a.off + 1 : a.n_kv;
        const unsigned widthB = FA_D * sizeof(fp16);
        const unsigned pitchB = (unsigned) a.kv_pitch_b;
        const fp16 * Kg = a.K + g * a.k_head;
        const fp16 * Vg = a.V + g * a.v_head;
        esimd::simd<int, 16> lane(0, 1);

        xesimd::config_2d_mem_access<uint32_t, 8, 16, 1> kp(reinterpret_cast<const uint32_t *>(Kg), widthB - 1, a.n_kv - 1, pitchB - 1, 0, 0);
        xesimd::config_2d_mem_access<fp16, 16, 16, 1>    vp(Vg, widthB - 1, a.n_kv - 1, pitchB - 1, 0, 0);
        const int piece = lid & 7;   // this thread prefetches 1/8 of a future block: K or V, 32 dims
        xesimd::config_2d_mem_access<fp16, 32, 16, 1> pp(piece < 4 ? Kg : Vg, widthB - 1, a.n_kv - 1, pitchB - 1, (piece & 3) * 32, 0);

        for (int kb = 0; kb < limit; kb += FA_KB) {
            const int pk = kb + FA_PF * FA_KB;
            if (pk < limit) {
                pp.set_y(pk);
                xesimd::lsc_prefetch_2d<fp16, 32, 16, 1, false, false, xesimd::cache_hint::cached, xesimd::cache_hint::cached>(pp);
            }

            // S = Q K^T : [r(2)][row(8)][16 keys]; chunk c+1 is loaded before the dpas of chunk c
            esimd::simd<float, 256> S = 0.0f;
            esimd::simd<uint32_t, 128> kt[2];
            kp.set_y(kb);
            kp.set_x(0);
            kt[0] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(kp);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c + 1 < 8) {
                    kp.set_x((c + 1) * 8);
                    kt[(c + 1) & 1] = xesimd::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(kp);
                }
                esimd::simd<fp16, 256> k16 = kt[c & 1].bit_cast_view<fp16>();
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    S.select<128, 1>(r * 128) = xmx::dpas<8, 8, float>(
                        S.select<128, 1>(r * 128).read(), k16, Qa.select<128, 1>((r * 8 + c) * 128).read());
                }
            }
            if (kb + FA_KB > limit) {
                esimd::simd_mask<16> dead = (lane + kb) >= limit;
#pragma unroll
                for (int row = 0; row < 16; ++row) {
                    S.select<16, 1>(row * 16).merge(-INFINITY, dead);
                }
            }

            if (kb == 0) {   // the first block always holds key 0, visible to every row: its max is finite
                mrow = row_reduce16(S, fmax_op{});
            }
#pragma unroll
            for (int row = 0; row < 16; ++row) {
                S.select<16, 1>(row * 16) = S.select<16, 1>(row * 16).read() - (float) mrow[row];
            }
            // any(S > 8) as a max tree and one compare
            esimd::simd<float, 128> t1 = esimd::max(S.select<128, 1>(0).read(), S.select<128, 1>(128).read());
            esimd::simd<float, 64>  t2 = esimd::max(t1.select<64, 1>(0).read(), t1.select<64, 1>(64).read());
            esimd::simd<float, 32>  t3 = esimd::max(t2.select<32, 1>(0).read(), t2.select<32, 1>(32).read());
            esimd::simd_mask<32> over = t3 > 8.0f;
            if (over.any()) {
                esimd::simd<float, 16> sh = row_reduce16(S, fmax_op{});
                sh.merge(0.0f, sh <= 8.0f);
                esimd::simd<float, 16> alpha = esimd::exp2(-sh);
#pragma unroll
                for (int row = 0; row < 16; ++row) {
                    S.select<16, 1>(row * 16)    = S.select<16, 1>(row * 16).read() - (float) sh[row];
                    Lsum.select<8, 1>(row * 8) = Lsum.select<8, 1>(row * 8).read() * (float) alpha[row];
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    esimd::simd<float, 128> arep = alpha.replicate_vs_w_hs<8, 1, 16, 0>(r * 8);
#pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        Oacc.select<128, 1>((r * 8 + dc) * 128) *= arep;
                    }
                }
                mrow += sh;
            }
            S = esimd::exp2(S);
            {
                auto Sv = S.bit_cast_view<float, 16, 16>();
                Lsum += Sv.select<16, 1, 8, 1>(0, 0).read() + Sv.select<16, 1, 8, 1>(0, 8).read();
            }
            esimd::simd<fp16, 256> P = S;

            // O += P V; chunk dc+1 is loaded before the dpas of chunk dc
            esimd::simd<fp16, 256> vbuf[2];
            vp.set_y(kb);
            vp.set_x(0);
            vbuf[0] = xesimd::lsc_load_2d<fp16, 16, 16, 1, false, true>(vp);
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                if (dc + 1 < 8) {
                    vp.set_x((dc + 1) * 16);
                    vbuf[(dc + 1) & 1] = xesimd::lsc_load_2d<fp16, 16, 16, 1, false, true>(vp);
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    Oacc.select<128, 1>((r * 8 + dc) * 128) = xmx::dpas<8, 8, float>(
                        Oacc.select<128, 1>((r * 8 + dc) * 128).read(), vbuf[dc & 1], P.select<128, 1>(r * 128).read());
                }
            }
        }

        esimd::simd<float, 16> inv;
        {
            auto v  = Lsum.bit_cast_view<float, 16, 8>();
            esimd::simd<float, 64> b = v.select<16, 1, 4, 1>(0, 0).read() + v.select<16, 1, 4, 1>(0, 4).read();
            auto vb = b.bit_cast_view<float, 16, 4>();
            esimd::simd<float, 32> c = vb.select<16, 1, 2, 1>(0, 0).read() + vb.select<16, 1, 2, 1>(0, 2).read();
            auto vc = c.bit_cast_view<float, 16, 2>();
            inv = 1.0f / (vc.select<16, 1, 1, 1>(0, 0).read() + vc.select<16, 1, 1, 1>(0, 1).read());
        }
#pragma unroll
        for (int h = 0; h < FA_G; ++h) {
            const int r = h / 8, row = h % 8;
            esimd::simd<float, FA_D> out;
#pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                out.select<16, 1>(dc * 16) = Oacc.select<16, 1>(((r * 8 + dc) * 8 + row) * 16);
            }
            out *= (float) inv[h];
            esimd::block_store<float, FA_D>(a.O + ((int64_t) t * a.n_head + g * FA_G + h) * FA_D, out);
        }
    }

    auto get(syclex::properties_tag) const {
        return syclex::properties{ sycl::ext::intel::experimental::grf_size<256> };
    }
};

}  // namespace

int ggml_sycl_fa_esimd_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_SYCL_FA_ESIMD");
        return e ? atoi(e) : 0;
    }();
    return mode;
}

bool ggml_sycl_fa_esimd_run(dpct::queue_ptr stream, const float * Q, int64_t q_tok, int64_t q_head,
                            const sycl::half * K, const sycl::half * V, int64_t kv_row, int64_t k_head, int64_t v_head,
                            float * O, int n_q, int n_kv, int n_kvh, int n_head, int off, float kq_scale) {
    const int mode = ggml_sycl_fa_esimd_mode();
    if (mode == 0 || n_head != FA_G * n_kvh || n_q < 1 || n_kv < 1) {
        return false;
    }
    // too few threads to fill the card: leave small batches to oneDNN (mode 2 forces it, for tests)
    if (mode != 2 && (int64_t) n_kvh * n_q < 1024) {
        return false;
    }
    // 2D block loads: 64-byte aligned head planes, row pitch a multiple of 16 bytes and at least the 256-byte row
    const int64_t pitch_b = kv_row * (int64_t) sizeof(sycl::half);
    auto aligned = [](const void * p, int64_t a) { return ((uintptr_t) p) % a == 0; };
    if (pitch_b < FA_D * 2 || pitch_b % 16 || pitch_b > (1 << 24) || n_kv > (1 << 24) ||
        (k_head * 2) % 64 || (v_head * 2) % 64 || !aligned(K, 64) || !aligned(V, 64) ||
        !aligned(Q, 16) || (q_tok * 4) % 16 || (q_head * 4) % 16 || !aligned(O, 16)) {
        return false;
    }

    fa_esimd_args a;
    a.Q = Q; a.K = K; a.V = V; a.O = O;
    a.q_tok = q_tok; a.q_head = q_head;
    a.k_head = k_head; a.v_head = v_head;
    a.kv_pitch_b = (int) pitch_b;
    a.n_q = n_q;
    a.n_q_pad = (n_q + FA_WG - 1) / FA_WG * FA_WG;
    a.n_kv = n_kv;
    a.n_head = n_head;
    a.off = off;
    a.scale_log2 = kq_scale * 1.4426950408889634f;

    const size_t nthreads = (size_t) n_kvh * a.n_q_pad;
    stream->parallel_for(sycl::nd_range<1>(nthreads, FA_WG), fa_esimd_kernel{ a });
    return true;
}
