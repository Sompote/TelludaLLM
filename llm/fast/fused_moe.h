// Included in ggml-cpu.c. Apply the gate/up fusion pattern from ik_llama.cpp
// using the host's existing quantizer, dot products and vector SwiGLU.
static bool telluda_fuse_moe = false;

static bool telluda_try_moe(const struct ggml_cgraph * graph, int i,
                            const struct ggml_compute_params * params) {
    const enum ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    const int outputs[] = { i + 2 };
    if (!ggml_can_fuse_subgraph(graph, i, 3, ops, outputs, 1)) {
        return false;
    }
    const struct ggml_tensor * y = graph->nodes[i+2];
    const struct ggml_tensor * gate = y->src[0];
    const struct ggml_tensor * up = y->src[1];
    if (ggml_get_glu_op(y) != GGML_GLU_OP_SWIGLU ||
        !((gate == graph->nodes[i] && up == graph->nodes[i+1]) ||
          (gate == graph->nodes[i+1] && up == graph->nodes[i])) ||
        gate->src[1] != up->src[1] || gate->src[2] != up->src[2] ||
        gate->src[3] || up->src[3]) {
        return false;
    }

    const struct ggml_tensor * x = gate->src[1];
    const struct ggml_tensor * ids = gate->src[2];
    const struct ggml_tensor * g = gate->src[0];
    const struct ggml_tensor * u = up->src[0];
    enum { width = 2048, rows = 512, selected = 8, tile = 64, tiles = rows/tile };
    if (g->type != u->type || (g->type != GGML_TYPE_IQ2_XXS && g->type != GGML_TYPE_IQ2_XS) ||
        g->ne[0] != width || g->ne[1] != rows || g->ne[2] != 256 || g->ne[3] != 1 ||
        !ggml_are_same_shape(g, u) || !ggml_is_contiguous(g) || !ggml_is_contiguous(u) ||
        x->type != GGML_TYPE_F32 || x->ne[0] != width || ggml_nrows(x) != 1 ||
        !ggml_is_contiguous(x) || ids->type != GGML_TYPE_I32 || ids->ne[0] != selected ||
        ggml_nrows(ids) != 1 || ids->nb[0] != sizeof(int32_t) ||
        y->type != GGML_TYPE_F32 || y->ne[0] != rows || ggml_nrows(y) != selected ||
        !ggml_is_contiguous(y) || type_traits_cpu[g->type].vec_dot_type != GGML_TYPE_Q8_K) {
        return false;
    }

    // MUL_MAT_ID already reserves scratch for the quantized input and ID map.
    // Snapshot both before any writes, including when the allocator reuses inputs.
    const size_t bytes = ggml_row_size(GGML_TYPE_Q8_K, width);
    if (params->wsize < bytes + selected*sizeof(int32_t)) {
        return false;
    }
    int32_t * picks = (int32_t *) ((char *) params->wdata + bytes);
    if (params->ith == 0) {
        static atomic_flag reported = ATOMIC_FLAG_INIT;
        if (!atomic_flag_test_and_set_explicit(&reported, memory_order_relaxed)) {
            fprintf(stderr, "Telluda fused MoE: gate + up + SwiGLU, %d workers\n", params->nth);
        }
        type_traits_cpu[GGML_TYPE_Q8_K].from_float(x->data, params->wdata, width);
        memcpy(picks, ids->data, selected*sizeof(int32_t));
        atomic_store_explicit(&params->threadpool->current_chunk, params->nth, memory_order_relaxed);
    }
    ggml_barrier(params->threadpool);

    const ggml_vec_dot_t dot = type_traits_cpu[g->type].vec_dot;
    float gate_tile[tile], up_tile[tile];
    for (int job = params->ith; job < selected*tiles; job = ggml_threadpool_chunk_add(params->threadpool, 1)) {
        const int slot = job / tiles;
        const int first = (job % tiles)*tile;
        const int expert = picks[slot];
        float * out = (float *) y->data + slot*rows + first;
        if (expert == -1) {
            memset(out, 0, tile*sizeof(float));
            continue;
        }
        GGML_ASSERT(expert >= 0 && expert < 256);
        const char * wg = (const char *) g->data + expert*g->nb[2] + first*g->nb[1];
        const char * wu = (const char *) u->data + expert*u->nb[2] + first*u->nb[1];
        for (int r = 0; r < tile; ++r) {
            dot(width, gate_tile+r, 0, wg+r*g->nb[1], 0, params->wdata, 0, 1);
            dot(width, up_tile+r,   0, wu+r*u->nb[1], 0, params->wdata, 0, 1);
        }
        ggml_vec_swiglu_f32(tile, out, gate_tile, up_tile);
    }
    return true;
}
