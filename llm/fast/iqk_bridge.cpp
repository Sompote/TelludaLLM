// Build against ik_llama.cpp only. No ggml tensor, enum or allocator crosses
// the library boundary. The host passes raw rows with checked byte lengths.
#include "ggml.h"
#include "iqk/iqk_mul_mat.h"
#include "iqk/iqk_quantize.h"
#include <cstring>
#include <cstdlib>

#ifndef __AVX2__
#error "The Telluda IQK bridge requires x86 AVX2"
#endif

// The fork has its own FP16 lookup table, initialized by its first context.
// Function-local initialization serializes the first call from the worker pool.
static void ensure_iqk_tables() {
    static const bool ready = [] {
        auto * ctx = ggml_init({4096, nullptr, true});
        if (!ctx) std::abort();
        ggml_free(ctx);
        return true;
    }();
    (void) ready;
}

// Convert host Q8_K blocks to the fork's layout, which adds a scaled sum.
// Keep the host quantization exactly, including its per-block scale.
extern "C" bool telluda_iqk_expert(int bits, int width, int rows, const void * w,
                                  int stride, const void * x, float * y) {
    ensure_iqk_tables();
    ggml_type type;
    switch (bits) {
        case 1: type = GGML_TYPE_IQ2_XXS; break;
        case 2: type = GGML_TYPE_IQ2_XS; break;
        case 3: type = GGML_TYPE_IQ2_S; break;
        case 4: type = GGML_TYPE_IQ3_XXS; break;
        default: return false;
    }
    if (!((width == 2048 && rows == 64) || (width == 512 && rows == 256)) ||
        ggml_row_size(type, width) != size_t(stride)) return false;
    alignas(64) block_q8_K q[8];
    const auto * in = static_cast<const unsigned char *>(x);
    for (int b = 0; b < width/256; ++b, in += 292) {
        std::memcpy(&q[b].d, in, 4);
        std::memcpy(q[b].qs, in + 4, 256);
        std::memcpy(q[b].bsums, in + 260, 32);
        int sum = 0;
        for (auto v : q[b].bsums) sum += v;
        q[b].sum = q[b].d*sum;
    }
    return iqk_mul_mat(rows, 1, width, type, w, stride, GGML_TYPE_Q8_K,
                       q, sizeof(block_q8_K)*(width/256), y, rows*sizeof(float), 0, 1);
}

// The AVX2 K-quant kernels use a different input quantizer. Its workspace
// fits in the host's existing Q8_K scratch (288 vs 292 bytes per 256 values).
extern "C" void telluda_iqk_pack(const float * x, void * dst, int width) {
    ensure_iqk_tables();
    static_assert(sizeof(block_q8_2_x4) == 144);
    quantize_row_q8_2_x4(x, dst, width);
}

extern "C" bool telluda_iqk_dense(int bits, int width, int rows, const void * w,
                                 int stride, const void * x, float * y) {
    const auto type = bits == 4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    if (ggml_row_size(type, width) != size_t(stride)) return false;
    return iqk_mul_mat(rows, 1, width, type, w, stride, GGML_TYPE_Q8_2_X4, x,
                       ggml_row_size(GGML_TYPE_Q8_2_X4, width), y, rows*sizeof(float), 0, 1);
}
