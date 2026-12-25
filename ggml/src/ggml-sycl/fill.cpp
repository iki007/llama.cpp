#include "fill.hpp"
#include "common.hpp"

#include <algorithm>
#include <array>

#define SYCL_FILL_BLOCK_SIZE 256

template <typename T>
static void fill_kernel(T * dst, const int64_t k, const T value,
                        const sycl::nd_item<1> & item) {
    const int64_t i = (int64_t)item.get_global_id(0);
    if (i >= k) {
        return;
    }
    dst[i] = value;
}

// ggml_causal_mask: eight values per work-item
static void causal_mask_sycl(sycl::queue & q, sycl::half * dst, const int64_t n_kv, const int64_t n_tokens, const int64_t n_stream,
                             const int32_t * offsets) {
    std::array<int32_t, GGML_CAUSAL_MASK_MAX_STREAMS> off;
    std::copy_n(offsets, off.size(), off.begin());

    q.parallel_for(sycl::range<2>(n_tokens * n_stream, n_kv / 8), [=](sycl::item<2> item) {
        const int64_t row   = item[0];
        const int     block = item[1];
        const int     last  = int(row % n_tokens) + off[row / n_tokens]; // the last visible position

        sycl::vec<sycl::half, 8> v;
        for (int i = 0; i < 8; ++i) {
            v[i] = 8 * block + i <= last ? sycl::half(0.0f) : sycl::half(-INFINITY);
        }
        *reinterpret_cast<sycl::vec<sycl::half, 8> *>(dst + row * n_kv + 8 * (int64_t) block) = v;
    });
}

inline void ggml_sycl_op_fill(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_is_contiguous(dst));

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    if (const int32_t * offsets = ggml_causal_mask_offsets(dst)) {
        causal_mask_sycl(*stream, (sycl::half *) dst->data, dst->ne[0], dst->ne[1], dst->ne[3], offsets);
        return;
    }

    float value;
    memcpy(&value, dst->op_params, sizeof(float));

    const int64_t k = ggml_nelements(dst);
    const int64_t num_blocks = (k + SYCL_FILL_BLOCK_SIZE - 1) / SYCL_FILL_BLOCK_SIZE;
    void * dst_d = dst->data;

    switch (dst->type) {
        case GGML_TYPE_F32:
            stream->parallel_for(
                sycl::nd_range<1>(num_blocks * SYCL_FILL_BLOCK_SIZE, SYCL_FILL_BLOCK_SIZE),
                [=](sycl::nd_item<1> item) {
                    fill_kernel(static_cast<float *>(dst_d), k, value, item);
                });
            break;
        case GGML_TYPE_F16:
            {
                sycl::half h_value = sycl::half(value);
                stream->parallel_for(
                    sycl::nd_range<1>(num_blocks * SYCL_FILL_BLOCK_SIZE, SYCL_FILL_BLOCK_SIZE),
                    [=](sycl::nd_item<1> item) {
                        fill_kernel(static_cast<sycl::half *>(dst_d), k, h_value, item);
                    });
            }
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

void ggml_sycl_fill(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/0);
    ggml_sycl_op_fill(ctx, dst);
}
