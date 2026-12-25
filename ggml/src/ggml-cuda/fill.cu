#include "common-context.cuh"
#include "fill.cuh"
#include "convert.cuh"

#define CUDA_FILL_BLOCK_SIZE 256

template <typename T>
static __global__ void fill_kernel(T * dst, const int64_t k, const T value) {
    const int64_t i = (int64_t)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    dst[i] = value;
}

// ggml_causal_mask: one block per row, four F16 values per thread and step
static __global__ void causal_mask_kernel(uint64_t * dst, const int n4, const int offset) {
    const int  row  = blockIdx.x;
    const int  last = row + offset; // the last visible position
    uint64_t * out  = dst + (int64_t) row * n4;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        uint64_t v = 0;
        for (int k = 0; k < 4; ++k) {
            v |= 4*i + k <= last ? 0 : uint64_t(0xFC00) << (16*k); // -inf
        }
        out[i] = v;
    }
}

void ggml_cuda_op_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(dst));

    if (const int32_t * offsets = ggml_causal_mask_offsets(dst)) {
        for (int64_t s = 0; s < dst->ne[3]; ++s) {
            causal_mask_kernel<<<dst->ne[1], CUDA_FILL_BLOCK_SIZE, 0, stream>>>(
                (uint64_t *) ((char *) dst_d + s*dst->nb[3]), int(dst->ne[0]/4), offsets[s]);
        }
        return;
    }

    float value;
    memcpy(&value, dst->op_params, sizeof(float));

    const int64_t k = ggml_nelements(dst);
    const int64_t num_blocks = (k + CUDA_FILL_BLOCK_SIZE - 1) / CUDA_FILL_BLOCK_SIZE;

    switch (dst->type) {
        case GGML_TYPE_F32:
            fill_kernel<<<num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((float *)dst_d, k, value);
            break;
        case GGML_TYPE_F16:
            fill_kernel<<<num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((half *)dst_d, k, ggml_cuda_cast<half>(value));
            break;
        case GGML_TYPE_BF16:
            fill_kernel<<<num_blocks, CUDA_FILL_BLOCK_SIZE, 0, stream>>>((nv_bfloat16 *)dst_d, k, ggml_cuda_cast<nv_bfloat16>(value));
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
