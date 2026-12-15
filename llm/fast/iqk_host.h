// Only the optional IQK plugin links the fork's isolated math library.
bool telluda_iqk_expert(int, int, int, const void *, int, const void *, float *);
bool telluda_iqk_dense(int, int, int, const void *, int, const void *, float *);
void telluda_iqk_pack(const float *, void *, int);
static bool iqk_dense_enabled = false;

static bool iqk_expert_tile(enum ggml_type type, int width, int rows, const void * w,
                            int stride, const void * x, float * y) {
    int format;
    switch (type) {
        case GGML_TYPE_IQ2_XXS: format = 1; break;
        case GGML_TYPE_IQ2_XS:  format = 2; break;
        case GGML_TYPE_IQ2_S:   format = 3; break;
        case GGML_TYPE_IQ3_XXS: format = 4; break;
        default: return false;
    }
    if (ggml_type_size(GGML_TYPE_Q8_K) != 292 ||
        !telluda_iqk_expert(format, width, rows, w, stride, x, y)) return false;
    static atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!atomic_flag_test_and_set_explicit(&logged, memory_order_relaxed)) {
        fprintf(stderr, "Telluda IQK: expert matvec active\n");
    }
    return true;
}

static bool iqk_dense_matvec(const struct ggml_compute_params * params, struct ggml_tensor * dst) {
    const struct ggml_tensor * w = dst->src[0];
    const struct ggml_tensor * x = dst->src[1];
    if (!iqk_dense_enabled || params->use_ref ||
        (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] % 256 || w->ne[1] % 64 ||
        w->ne[0] > 16384 || w->ne[1] > 32768 ||
        x->type != GGML_TYPE_F32 || ggml_nrows(x) != 1 ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
        params->wsize < (size_t)(w->ne[0]/256)*288) return false;

    const int bits = w->type == GGML_TYPE_Q4_K ? 4 : 6;
    const int width = w->ne[0];
    const int tiles = w->ne[1]/64;
    atomic_int * failed = &params->threadpool->current_chunk;
    if (params->ith == 0) {
        atomic_store_explicit(failed, 0, memory_order_relaxed);
        telluda_iqk_pack(x->data, params->wdata, width);
    }
    ggml_barrier(params->threadpool);
    const int first = 64*(params->ith*tiles/params->nth);
    const int rows = 64*((params->ith+1)*tiles/params->nth) - first;
    if (rows && !telluda_iqk_dense(bits, width, rows, (const char *)w->data + first*w->nb[1],
                                    w->nb[1], params->wdata, (float *)dst->data + first)) {
        atomic_store_explicit(failed, 1, memory_order_relaxed);
    }
    // All threads must agree before the host reuses scratch on fallback.
    ggml_barrier(params->threadpool);
    const bool ok = !atomic_load_explicit(failed, memory_order_relaxed);
    if (!ok) {
        ggml_barrier(params->threadpool);
        return false;
    }
    if (params->ith == 0) {
        static atomic_flag q4 = ATOMIC_FLAG_INIT, q6 = ATOMIC_FLAG_INIT;
        atomic_flag * logged = bits == 4 ? &q4 : &q6;
        if (!atomic_flag_test_and_set_explicit(logged, memory_order_relaxed)) {
            fprintf(stderr, "Telluda IQK: Q%d_K matvec active\n", bits);
        }
    }
    return true;
}
