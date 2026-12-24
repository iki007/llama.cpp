#pragma once

#include "common.hpp"

// GQA prompt attention on XMX (fattn-gqa.cpp), GGML_SYCL_FA_GQA=N: batches of at least N tokens.
bool ggml_sycl_flash_attn_ext_gqa_supported(int device, const ggml_tensor * dst);
void ggml_sycl_flash_attn_ext_gqa(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
