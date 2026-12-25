//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_GEMM_HPP
#define GGML_SYCL_GEMM_HPP

#include "ggml-sycl.h"

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"

class DnnlGemmWrapper {
public:
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;

    template<typename T>
    static constexpr dt to_dt() {
        if constexpr (std::is_same_v<T, float>) return dt::f32;
        else if constexpr (std::is_same_v<T, sycl::half>) return dt::f16;
#ifdef GGML_SYCL_HAS_BF16
        else if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) return dt::bf16;
#endif
        else static_assert(0);
    }

    static void gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, dnnl_dim_t stra0, dnnl_dim_t stra1, dnnl_dim_t stra2,
        const void * b, dt bt, dnnl_dim_t strb0, dnnl_dim_t strb1, dnnl_dim_t strb2,
        void * c, dt ct, const queue_ptr & q, dnnl_dim_t batches_a, dnnl_dim_t batches_b) {

        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        // broadcast as a size-1 dimension: oneDNN f16 matmul is wrong for shifted, only 2-byte aligned base pointers
        const dnnl_dim_t outer = std::min(batches_a, batches_b);
        const dnnl_dim_t ra    = batches_a / outer;
        const dnnl_dim_t rb    = batches_b / outer;
        GGML_ASSERT(ra * outer == batches_a && rb * outer == batches_b);

        dnnl::memory::dims a_dims    = { outer, ra, m, k };
        dnnl::memory::dims a_strides = { stra2 * ra, stra2, stra1, stra0 };
        const auto a_in_md = dnnl::memory::desc(a_dims, at, a_strides);

        dnnl::memory::dims b_dims    = { outer, rb, k, n };
        dnnl::memory::dims b_strides = { strb2 * rb, strb2, strb0, strb1 };
        const auto b_in_md = dnnl::memory::desc(b_dims, bt, b_strides);

        dnnl::memory::dims   c_dims    = { outer, std::max(ra, rb), m, n };
        dnnl::memory::dims   c_strides = { m * n * std::max(ra, rb), m * n, 1, m };
        const auto c_md    = dnnl::memory::desc(c_dims, ct, c_strides);
        dnnl::primitive_attr primitive_attr;
        primitive_attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

#ifdef GGML_SYCL_F16
        primitive_attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
#endif

        auto a_mem = dnnl::memory(a_in_md, eng, const_cast<void*>(a));
        auto b_mem = dnnl::memory(b_in_md, eng, const_cast<void*>(b));
        auto matmul_pd = dnnl::matmul::primitive_desc(eng, a_in_md, b_in_md, c_md, primitive_attr);
        auto c_mem = dnnl::memory(matmul_pd.dst_desc(), eng, c);

        const auto scratchpad_md = matmul_pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;
        auto scratchpad_mem = dnnl::memory(scratchpad_md, eng, scratchpad_ptr);

        auto matmul_prim = dnnl::matmul(matmul_pd);

        std::unordered_map<int, dnnl::memory> matmul_args;
        matmul_args.insert({ DNNL_ARG_SRC, a_mem });
        matmul_args.insert({ DNNL_ARG_WEIGHTS, b_mem });

        matmul_args.insert({ DNNL_ARG_DST, c_mem });
        matmul_args.insert({ DNNL_ARG_SCRATCHPAD, scratchpad_mem });

        matmul_prim.execute(stream, matmul_args);
    }

    static void row_gemm(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, dt at, const void * b, dt bt, void * c, dt ct, const queue_ptr & q) {

        gemm(ctx, m, n, k, a, at, 1, k, k * m, b, bt, 1, k, n * k, c, ct, q, 1, 1);
    }

    // row_gemm with a = Q8_0 weights in the reorder layout ([m*k] int8, then [m][k/32] f16 scales) and f16 b, f32 c.
    // The weights are decoded inside the GEMM.
    static void row_gemm_q8_0(ggml_backend_sycl_context & ctx, int m, int n, int k,
        const void * a, const void * b, void * c, const queue_ptr & q) {
        auto stream = ctx.stream_dnnl(q);
        auto eng = ctx.engine_dnnl(q);

        // oneDNN ignores the strides of the scales, they must be [k/32][m]
        const int64_t n_grp = k / 32;
        ggml_sycl_pool_alloc<sycl::half> scales(ctx.pool(), n_grp * m);
        const sycl::half * d_in  = (const sycl::half *) ((const char *) a + (int64_t) m * k);
        sycl::half *       d_out = scales.get();
        q->parallel_for(sycl::range<2>(n_grp, m), [=](sycl::item<2> it) {
            d_out[it.get_linear_id()] = d_in[it.get_id(1) * n_grp + it.get_id(0)];
        });

        // the weights must be the second operand, so this computes c^T = b^T a^T
        const auto b_md = dnnl::memory::desc({ n, k }, dt::f16, dnnl::memory::dims{ k, 1 });
        const auto a_md = dnnl::memory::desc({ k, m }, dt::s8,  dnnl::memory::dims{ 1, k });
        const auto c_md = dnnl::memory::desc({ n, m }, dt::f32, dnnl::memory::dims{ m, 1 });
        const auto d_md = dnnl::memory::desc({ n_grp, m }, dt::f16, tag::ab);

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
        attr.set_fpmath_mode(dnnl::fpmath_mode::f16, /*apply_to_int=*/true);
        attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) + (1 << 1), { 32, 1 }, dt::f16);

        const auto pd = dnnl::matmul::primitive_desc(eng, b_md, a_md, c_md, attr);

        const auto scratchpad_md = pd.scratchpad_desc();
        ggml_sycl_pool_alloc<uint8_t> scratchpad(ctx.pool());
        void * scratchpad_ptr = scratchpad_md.get_size() > 0 ? scratchpad.alloc(scratchpad_md.get_size()) : nullptr;

        dnnl::matmul(pd).execute(stream, {
            { DNNL_ARG_SRC,        dnnl::memory(b_md, eng, const_cast<void *>(b)) },
            { DNNL_ARG_WEIGHTS,    dnnl::memory(a_md, eng, const_cast<void *>(a)) },
            { DNNL_ARG_DST,        dnnl::memory(c_md, eng, c) },
            { DNNL_ARG_SCRATCHPAD, dnnl::memory(scratchpad_md, eng, scratchpad_ptr) },
            { DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, dnnl::memory(d_md, eng, d_out) },
        });
    }
};

#endif

#endif // GGML_SYCL_GEMM_HPP
