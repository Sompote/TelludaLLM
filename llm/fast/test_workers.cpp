// Emit deterministic FP32 outputs for byte comparison between CPU plugins.
// Run each plugin in its own process so they cannot share a backend registry.
#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Alternate the same six-worker graph between ordinary and fused execution.
// Marking gate as an output forces ordinary execution without changing the math.
static bool time_moe(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * gate,
                     ggml_tensor * y, ggml_type type) {
    const auto flags = gate->flags;
    std::vector<unsigned char> reference(ggml_nbytes(y));
    for (int pair = -1; pair < 12; ++pair) {
        for (int pos = 0; pos < 2; ++pos) {
            const bool fused = pair < 0 ? pos == 1 : pos == pair%2;
            gate->flags = flags;
            if (!fused) ggml_set_output(gate);
            // Fusion should leave the private intermediate untouched.
            std::memset(gate->data, 255, ggml_nbytes(gate));
            const int runs = pair < 0 ? 3 : 10;
            const auto start = std::chrono::steady_clock::now();
            for (int j = 0; j < runs; ++j) {
                if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return false;
            }
            const auto elapsed = std::chrono::steady_clock::now() - start;
            if (std::isfinite(static_cast<float *>(gate->data)[0]) == fused) return false;
            if (pair < 0 && !fused) std::memcpy(reference.data(), y->data, reference.size());
            if (std::memcmp(reference.data(), y->data, reference.size())) return false;
            if (pair >= 0) {
                const double us = std::chrono::duration<double, std::micro>(elapsed).count()/runs;
                std::printf("%s,%d,%s,%.3f\n", ggml_type_name(type), pair, fused ? "fused" : "workers", us);
            }
        }
    }
    gate->flags = flags;
    return true;
}

int main(int argc, char ** argv) {
    const bool bench = argc == 3 && std::strcmp(argv[2], "--bench") == 0;
    const bool dense = argc == 3 && std::strcmp(argv[2], "--dense") == 0;
    const bool batch = argc == 3 && std::strcmp(argv[2], "--batch") == 0;
    const bool moe = bench || (argc == 3 && std::strcmp(argv[2], "--moe") == 0);
    if (argc != 2 && !moe && !dense && !batch) {
        std::fprintf(stderr, "usage: test_workers path/to/libggml-cpu.so [--moe|--bench|--dense|--batch]\n");
        return 1;
    }
    auto reg = ggml_backend_load(argv[1]);
    if (!reg) return 1;
    auto backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    auto set_threads = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (!backend || !set_threads) return 1;

    std::mt19937 rnd(34);
    if (dense) {
        for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K}) {
            for (int k : {256, 2048, 8192}) {
                auto ctx = ggml_init({8ul << 20, nullptr, false});
                auto w = ggml_new_tensor_2d(ctx, type, k, 512);
                auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
                std::vector<float> weights(k*512);
                auto sample = [&]() { return float(int(rnd()%2001) - 1000)/1000; };
                for (auto & v : weights) v = sample();
                if (ggml_quantize_chunk(type, weights.data(), w->data, 0, 512, k, nullptr) != ggml_nbytes(w)) return 1;
                for (int i = 0; i < k; ++i) static_cast<float *>(x->data)[i] = sample();
                auto y = ggml_mul_mat(ctx, w, x);
                auto graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, y);
                for (int n : {1, 4, 6, 8}) {
                    set_threads(backend, n);
                    std::memset(y->data, 255, ggml_nbytes(y));
                    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
                    if (std::fwrite(y->data, 1, ggml_nbytes(y), stdout) != ggml_nbytes(y)) return 1;
                }
                ggml_free(ctx);
            }
        }
        ggml_backend_free(backend);
        return 0;
    }
    if (bench) std::puts("weight_type,pair,mode,microseconds_per_graph");
    for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS}) {
        if (bench && type != GGML_TYPE_IQ2_XXS && type != GGML_TYPE_IQ2_XS) continue;
        for (int k : {512, 2048}) {
            if (moe && k != 2048) continue;
            auto ctx = ggml_init({(moe ? 300ul : 150ul) << 20, nullptr, false});
            auto w = ggml_new_tensor_3d(ctx, type, k, 1048576/k, 256);
            const int tokens = batch ? (k == 512 ? 8 : 4) : 1;
            auto x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k, k == 512 ? 8 : 1, tokens);
            auto ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 8, tokens);
            // Include both boundary IDs, a duplicate, and a masked expert.
            const int32_t picks[] = {0, 12, 43, 98, 221, 255, bench ? 65 : 12, bench ? 15 : -1};
            for (int t = 0; t < tokens; ++t) {
                for (int s = 0; s < 8; ++s) {
                    // Mix tiled and queued experts in the same down projection.
                    const int expert = picks[(s+t)%8];
                    static_cast<int32_t *>(ids->data)[t*8+s] = t % 2 && expert == 43 ? -1 : expert;
                }
            }
            auto fill = [&](ggml_tensor * weights) {
                for (int e : picks) {
                    if (e < 0) continue;
                    auto data = static_cast<uint8_t *>(weights->data) + weights->nb[2]*e;
                    for (size_t off = 0; off < weights->nb[2]; off += ggml_type_size(type)) {
                        data[off] = 0;
                        data[off+1] = 0x34; // FP16 scale of 0.25
                        for (size_t b = 2; b < ggml_type_size(type); ++b) data[off+b] = rnd() & 255;
                    }
                }
            };
            fill(w);
            for (int i = 0; i < ggml_nelements(x); ++i) {
                static_cast<float *>(x->data)[i] = float(int(rnd()%401) - 200)/90;
            }
            auto gate = ggml_mul_mat_id(ctx, w, x, ids);
            auto y = gate;
            if (moe) {
                auto w_up = ggml_dup_tensor(ctx, w);
                fill(w_up);
                auto up = ggml_mul_mat_id(ctx, w_up, x, ids);
                y = ggml_swiglu_split(ctx, gate, up);
            }
            auto graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, y);
            if (bench) {
                set_threads(backend, 6);
                if (!time_moe(backend, graph, gate, y, type)) {
                    std::fprintf(stderr, "Wrong fusion state or mismatched MoE output\n");
                    return 1;
                }
                ggml_free(ctx);
                continue;
            }
            auto emit = [](ggml_tensor * t) {
                for (int i = 0; i < ggml_nelements(t); ++i) {
                    if (!std::isfinite(static_cast<float *>(t->data)[i])) return false;
                }
                return std::fwrite(t->data, 1, ggml_nbytes(t), stdout) == ggml_nbytes(t);
            };
            // An externally visible gate must prevent fusion and remain available.
            for (int expose = 0; expose <= int(moe); ++expose) {
                if (expose) ggml_set_output(gate);
                for (int n : {1, 4, 6, 8}) {
                    std::memset(y->data, 255, ggml_nbytes(y));
                    if (expose) std::memset(gate->data, 255, ggml_nbytes(gate));
                    set_threads(backend, n);
                    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) return 1;
                    if (!emit(y) || (expose && !emit(gate))) return 1;
                }
            }
            ggml_free(ctx);
        }
    }
    ggml_backend_free(backend);
}
