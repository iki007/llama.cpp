#pragma once

#include "common.hpp"

// Own Xe2 flash-attention prefill kernel (fattn-esimd.cpp). GGML_SYCL_FA_ESIMD: 0/unset = off, 1 = batches with at least
// 1024 (KV heads x tokens) threads, 2 = every batch (tests).
int  ggml_sycl_fa_esimd_mode();

// Head size 128, n_head == 16 * n_kvh, f32 Q (strides in floats), f16 K/V (row and head strides in halves, same row stride),
// f32 dst contiguous [D][n_head][n_q]. Query t sees key j when j <= t + off (off < 0: all keys). Returns false, having
// queued nothing, when the mode, shape or alignment does not fit.
bool ggml_sycl_fa_esimd_run(dpct::queue_ptr stream, const float * Q, int64_t q_tok, int64_t q_head,
                            const sycl::half * K, const sycl::half * V, int64_t kv_row, int64_t k_head, int64_t v_head,
                            float * O, int n_q, int n_kv, int n_kvh, int n_head, int off, float kq_scale);
