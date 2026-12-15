// Emit deterministic FP32 outputs for byte comparison between CPU plugins.
// Run each plugin in its own process so they cannot share a backend registry.
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_workers path/to/libggml-cpu.so\n");
        return 1;
    }
    auto reg = ggml_backend_load(argv[1]);
    if (!reg) return 1;
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (!backend || !set_threads) return 1;

    std::mt19937 rnd(34);
    for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
        for (int k : {512, 2048}) {
            auto ctx = ggml_init({150ul << 20, nullptr, false});
            auto w = ggml_new_tensor_3d(ctx, type, k, 1048576/k, 256);
            auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, k == 512 ? 8 : 1, 1);
            auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, 1);
            // Include both boundary IDs, a duplicate, and a masked expert.
            const int32_t picks[] = {0, 12, 43, 98, 221, 255, 12, -1};
            std::memcpy(ids->data, picks, sizeof(picks));
            for (int e : picks) {
                if (e < 0) continue;
                auto data = static_cast<uint8_t *>(w->data) + w->nb[2]*e;
                for (size_t off = 0; off < w->nb[2]; off += ggml_type_size(type)) {
                    data[off] = 0;
                    data[off+1] = 0x34; // FP16 scale of 0.25
                    for (size_t b = 2; b < ggml_type_size(type); ++b) data[off+b] = rnd() & 255;
                }
            }
            for (int i = 0; i < ggml_nelements(x); ++i) {
                static_cast<float *>(x->data)[i] = float(int(rnd()%401) - 200)/90;
            }
            auto y = ggml_mul_mat_id(ctx, w, x, ids);
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            for (int n : {1, 4, 6, 8}) {
                std::memset(y->data, 255, ggml_nbytes(y));
                set_threads(backend, n);
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
                for (int i = 0; i < ggml_nelements(y); ++i) {
                    if (!std::isfinite(static_cast<float *>(y->data)[i])) return 1;
                }
                if (std::fwrite(y->data, 1, ggml_nbytes(y), stdout) != ggml_nbytes(y)) return 1;
            }
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
}
