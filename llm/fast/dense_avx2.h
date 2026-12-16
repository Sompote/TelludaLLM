// Short Qwen4 projections after ggml has packed input columns into Q8_K.
// Retain the host AVX2 dot product's lane assignment and reduction order.
#if !defined(__AVX2__) || !defined(__FMA__) || !defined(__F16C__)
#error "The dense AVX2 plugin needs AVX2, FMA and F16C"
#endif
#include <immintrin.h>

static inline float telluda_sum4(__m128 x) {
    x = _mm_add_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_add_ss(x, _mm_movehdup_ps(x)));
}

static inline float telluda_sum8(__m256 x) {
    return telluda_sum4(_mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)));
}

static inline __m256i telluda_load32(const void * p) {
    return _mm256_loadu_si256((const __m256i *)p);
}

// Each nibble group shares one six-bit scale. The upper two bits for
// groups 4..7 are packed into the high bits of the first eight bytes.
static inline __m128i telluda_k4_params(const uint8_t * s) {
    const __m128i low = _mm_loadl_epi64((const __m128i *)s);
    const __m128i tail = _mm_loadu_si32(s + 8);
    const __m128i nibbles = _mm_unpacklo_epi32(tail, _mm_srli_epi16(tail, 4));
    const __m128i high = _mm_or_si128(_mm_and_si128(nibbles, _mm_set1_epi8(15)),
                                     _mm_and_si128(_mm_srli_epi16(low, 2), _mm_set1_epi8(48)));
    // Interleave [scale0..3,min0..3] and [scale4..7,min4..7].
    return _mm_unpacklo_epi32(_mm_and_si128(low, _mm_set1_epi8(63)), high);
}

static inline __attribute__((always_inline)) void telluda_q4_rows(
        const block_q4_K * w, const block_q8_K * x, int nb, float * out, int stride, int cols) {
    __m256 total[4] = {0};
    __m128 correction[4] = {0};
    for (int b = 0; b < nb; ++b) {
        const __m128i par = telluda_k4_params(w[b].scales);
        const __m256i scales = _mm256_broadcastsi128_si256(par);
        const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(par, 8));
        __m256i dot[4] = {0};
        for (int g = 0; g < 4; ++g) {
            const __m256i packed = telluda_load32(w[b].qs + 32*g);
            const __m256i lo = _mm256_and_si256(packed, _mm256_set1_epi8(15));
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), _mm256_set1_epi8(15));
            // Select one scale byte and zero the high byte of each 16-bit lane.
            const __m256i sl = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short)(0x8000 + 2*g)));
            const __m256i sh = _mm256_shuffle_epi8(scales, _mm256_set1_epi16((short)(0x8001 + 2*g)));
            for (int c = 0; c < cols; ++c) {
                const int8_t * a = x[b+c*nb].qs + 64*g;
                const __m256i l = _mm256_maddubs_epi16(lo, telluda_load32(a));
                const __m256i h = _mm256_maddubs_epi16(hi, telluda_load32(a + 32));
                dot[c] = _mm256_add_epi32(dot[c], _mm256_add_epi32(
                        _mm256_madd_epi16(sl, l), _mm256_madd_epi16(sh, h)));
            }
        }
        const float scale = _cvtsh_ss(w[b].d);
        const float offset = -_cvtsh_ss(w[b].dmin);
        for (int c = 0; c < cols; ++c) {
            const block_q8_K * a = x + b + c*nb;
            const __m256i s = telluda_load32(a->bsums);
            const __m128i pairs = _mm_hadd_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            const __m128 adjust = _mm_cvtepi32_ps(_mm_madd_epi16(mins, pairs));
            correction[c] = _mm_fmadd_ps(_mm_set1_ps(offset*a->d), adjust, correction[c]);
            total[c] = _mm256_fmadd_ps(_mm256_set1_ps(scale*a->d), _mm256_cvtepi32_ps(dot[c]), total[c]);
        }
    }
    for (int c = 0; c < cols; ++c) out[c*stride] = telluda_sum8(total[c]) + telluda_sum4(correction[c]);
}

static inline __attribute__((always_inline)) void telluda_q6_rows(
        const block_q6_K * w, const block_q8_K * x, int nb, float * out, int stride, int cols) {
    __m256 total[4] = {0};
    for (int b = 0; b < nb; ++b) {
        const __m128i scales = _mm_loadu_si128((const __m128i *)w[b].scales);
        const __m256i scale16 = _mm256_cvtepi8_epi16(scales);
        __m256i dot[4] = {0};
        for (int g = 0; g < 2; ++g) {
            const __m256i upper = telluda_load32(w[b].qh + 32*g);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                const __m256i packed = telluda_load32(w[b].ql + 64*g + 32*(j%2));
                const __m256i lo = _mm256_and_si256(_mm256_srli_epi16(packed, 4*(j/2)), _mm256_set1_epi8(15));
                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(upper, 2*j), _mm256_set1_epi8(3));
                const __m256i weights = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
                const int idx = 8*g + 2*j;
                const __m128i mask = _mm_unpacklo_epi64(_mm_set1_epi8(idx), _mm_set1_epi8(idx+1));
                const __m256i mult = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, mask));
                for (int c = 0; c < cols; ++c) {
                    const __m256i q = telluda_load32(x[b+c*nb].qs + 16*idx);
                    dot[c] = _mm256_add_epi32(dot[c], _mm256_madd_epi16(mult, _mm256_maddubs_epi16(weights, q)));
                }
            }
        }
        const float scale = _cvtsh_ss(w[b].d);
        for (int c = 0; c < cols; ++c) {
            const block_q8_K * a = x + b + c*nb;
            const __m256i sums = _mm256_madd_epi16(scale16, telluda_load32(a->bsums));
            const __m256i signed_dot = _mm256_sub_epi32(dot[c], _mm256_slli_epi32(sums, 5));
            total[c] = _mm256_fmadd_ps(_mm256_set1_ps(scale*a->d), _mm256_cvtepi32_ps(signed_dot), total[c]);
        }
    }
    for (int c = 0; c < cols; ++c) out[c*stride] = telluda_sum8(total[c]);
}

static bool telluda_dense(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    if (params->use_ref || (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) ||
        w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->ne[1] < 1 || x->ne[1] > 4 || w->ne[0] % QK_K || w->ne[0] > 16384 ||
        w->ne[1] > 32768 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(dst) ||
        type_traits_cpu[w->type].vec_dot_type != GGML_TYPE_Q8_K) return false;

    const int rows = w->ne[1], nb = w->ne[0]/QK_K;
    // Paired tests favor the host for short batched K/V matrices. The
    // single-column SSM projection had no consistent gain from this kernel.
    if (w->type == GGML_TYPE_Q6_K && ((rows <= 512 && x->ne[1] > 1) ||
            (nb == 16 && x->ne[1] == 1))) return false;

    // Keep enough tiles to balance even 512-row key/value projections.
    const int tile = rows <= 512 ? 16 : (nb <= 8 ? 64 : 32);
    if (params->ith == 0) {
        static atomic_flag seen[2][4] = { { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT },
                                          { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT } };
        if (!atomic_flag_test_and_set_explicit(&seen[w->type == GGML_TYPE_Q6_K][x->ne[1]-1], memory_order_relaxed)) {
            fprintf(stderr, "Telluda AVX2: %s, %d tokens\n", ggml_type_name(w->type), (int)x->ne[1]);
        }
    }
    for (int job = params->ith; job*tile < rows; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int end = MIN(rows, (job+1)*tile);
        for (int r = job*tile; r < end; ++r) {
            const void * row = (const char *)w->data + r*w->nb[1];
            float * y = (float *)dst->data + r;
            // Fixed column counts let clang keep the accumulators in registers.
            #define TELLUDA_ROWS(n) case n: \
                if (w->type == GGML_TYPE_Q4_K) telluda_q4_rows(row, params->wdata, nb, y, rows, n); \
                else telluda_q6_rows(row, params->wdata, nb, y, rows, n); \
                break
            switch (x->ne[1]) {
                TELLUDA_ROWS(1);
                TELLUDA_ROWS(2);
                TELLUDA_ROWS(3);
                TELLUDA_ROWS(4);
            }
            #undef TELLUDA_ROWS
        }
    }
    return true;
}
