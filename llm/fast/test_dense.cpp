// Alternate two isolated backends on identical projections and verify every FP32 output.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct runner {
    ggml_backend_reg_t reg;
    ggml_backend_t cpu;
    ggml_threadpool_t pool;

    template <class T> T symbol(const char * name) {
        auto fn = ggml_backend_reg_get_proc_address(reg, name);
        if (!fn) std::abort();
        return reinterpret_cast<T>(fn);
    }
    runner(const char * path, int threads) {
        reg = ggml_backend_load(path);
        if (!reg) std::abort();
        cpu = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
        auto params = ggml_threadpool_params_default(threads);
        params.poll = 0;
        pool = symbol<decltype(&ggml_threadpool_new)>("ggml_threadpool_new")(&params);
        if (!cpu || !pool) std::abort();
        symbol<decltype(&ggml_backend_cpu_set_threadpool)>("ggml_backend_cpu_set_threadpool")(cpu, pool);
        symbol<ggml_backend_set_n_threads_t>("ggml_backend_set_n_threads")(cpu, threads);
    }
    ~runner() {
        ggml_backend_free(cpu);
        symbol<decltype(&ggml_threadpool_free)>("ggml_threadpool_free")(pool);
    }
};

struct shape {
    ggml_type type;
    int width, rows, copies;
};

int main(int argc, char ** argv) {
    const bool rowpack = argc == 5 && std::strcmp(argv[4], "--rowpack") == 0;
    if (argc != 4 && !rowpack) return 1;
    int threads = std::atoi(argv[3]);
    if (threads < 1 || threads > GGML_MAX_N_THREADS) {
        std::fprintf(stderr, "Expected a thread count from 1 to %d\n", GGML_MAX_N_THREADS);
        return 1;
    }
    runner ref(argv[1], threads), fast(argv[2], threads);
    if (ref.reg == fast.reg) return 1;
    std::mt19937 rnd(72);
    auto sample = [&]() { return (int(rnd() % 2001) - 1000) / 700.f; };
    std::printf("type,width,rows,copies,threads,tokens,pair,workers_us,%s_us\n", rowpack ? "rowpack" : "dense");
    for (shape d : {shape{GGML_TYPE_Q4_K, 2048, 12288, 3},
                    {GGML_TYPE_Q6_K, 4096, 2048, 6},
                    {GGML_TYPE_Q6_K, 2048, 8192, 3},
                    {GGML_TYPE_Q4_K, 256, 8192, 24},
                    {GGML_TYPE_Q6_K, 2048, 512, 32},
                    {GGML_TYPE_Q8_0, 8192, 260, 16},
                    {GGML_TYPE_Q8_0, 2048, 512, 32},
                    {GGML_TYPE_Q8_0, 512, 2048, 32},
                    {GGML_TYPE_Q4_K, 256, 79, 1},
                    {GGML_TYPE_Q6_K, 512, 37, 1}}) {
        if (!rowpack && d.type == GGML_TYPE_Q8_0) continue;
        // Repeat packed rows to fill distinct addresses well beyond the shared cache.
        std::vector<float> src(d.width * 128);
        for (float & v : src)
            v = sample();
        std::vector<unsigned char> q(128 * ggml_row_size(d.type, d.width));
        if (ggml_quantize_chunk(d.type, src.data(), q.data(), 0, 128, d.width, nullptr) != q.size()) return 2;
        for (int cols : {1, 2, 3, 4, 5}) {
            auto ctx = ggml_init({64ul << 20, nullptr, false});
            auto graph = ggml_new_graph(ctx);
            std::vector<ggml_tensor *> outputs;
            for (int copy = 0; copy < d.copies; ++copy) {
                auto w = ggml_new_tensor_2d(ctx, d.type, d.width, d.rows);
                for (size_t off = 0; off < ggml_nbytes(w); off += q.size())
                    std::memcpy((char *)w->data + off, q.data(), std::min(q.size(), ggml_nbytes(w) - off));
                auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.width, cols);
                for (int i = 0; i < d.width * cols; ++i)
                    ((float *)x->data)[i] = sample();
                outputs.push_back(ggml_mul_mat(ctx, w, x));
                ggml_build_forward_expand(graph, outputs.back());
            }
            const size_t size = ggml_nbytes(outputs[0]);
            std::vector<unsigned char> reference(size * outputs.size());
            const int pairs = cols == 5 || d.copies == 1 || (rowpack && cols > 1) ? 0 : 10;
            for (int pair = -1; pair < pairs; ++pair) {
                double us[2];
                for (int pos = 0; pos < 2; ++pos) {
                    const int which = pair < 0 ? pos : (pair + pos) % 2;
                    for (auto out : outputs)
                        std::memset(out->data, 255, size);
                    auto start = std::chrono::steady_clock::now();
                    if (ggml_backend_graph_compute(which ? fast.cpu : ref.cpu, graph) != GGML_STATUS_SUCCESS)
                        return 3;
                    us[which] =
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                            .count() /
                        d.copies;
                    for (size_t i = 0; i < outputs.size(); ++i) {
                        auto expected = reference.data() + i * size;
                        auto actual = (float *)outputs[i]->data;
                        if (pair < 0 && !which) {
                            for (size_t j = 0; j < size / 4; ++j)
                                if (!std::isfinite(actual[j])) return 4;
                            std::memcpy(expected, actual, size);
                        } else if (std::memcmp(expected, actual, size)) {
                            std::fprintf(stderr, "Mismatch: %s width=%d rows=%d tokens=%d pair=%d\n",
                                         ggml_type_name(d.type), d.width, d.rows, cols, pair);
                            return 5;
                        }
                    }
                }
                if (pair >= 0)
                    std::printf("%s,%d,%d,%d,%d,%d,%d,%.3f,%.3f\n", ggml_type_name(d.type), d.width, d.rows,
                                d.copies, threads, cols, pair, us[0], us[1]);
            }
            ggml_free(ctx);
        }
    }
}
