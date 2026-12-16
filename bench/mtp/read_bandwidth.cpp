// Read a working set larger than the last-level cache on the Intel test host.
// This is a reference for logical weight throughput, not a DRAM counter.
#include <immintrin.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

static constexpr size_t bytes = 384ull << 20;

static uint64_t scan(const unsigned char *data, size_t length) {
    const auto *p = reinterpret_cast<const __m256i *>(data);
    __m256i a = _mm256_setzero_si256(), b = a, c = a, d = a;
    for (size_t i = 0; i < length / 32; i += 4) {
        a = _mm256_add_epi64(a, _mm256_load_si256(p + i));
        b = _mm256_add_epi64(b, _mm256_load_si256(p + i + 1));
        c = _mm256_add_epi64(c, _mm256_load_si256(p + i + 2));
        d = _mm256_add_epi64(d, _mm256_load_si256(p + i + 3));
    }
    alignas(32) uint64_t sums[4];
    _mm256_store_si256(reinterpret_cast<__m256i *>(sums),
                       _mm256_add_epi64(_mm256_add_epi64(a, b), _mm256_add_epi64(c, d)));
    return sums[0] + sums[1] + sums[2] + sums[3];
}

int main() {
    using clock = std::chrono::steady_clock;
    auto *data = static_cast<unsigned char *>(std::aligned_alloc(64, bytes));
    if (!data) return 1;
    for (size_t i = 0; i < bytes; ++i) data[i] = (i * 13 + (i >> 16)) & 255;
    const uint64_t reference = scan(data, bytes);
    std::puts("series,threads,pass,ms,GiB_per_s");
    int series = 0;
    for (int threads : {1, 6, 8, 6}) {
        ++series;
        const size_t chunk = bytes / threads;
        for (int pass = -1; pass <= 15; ++pass) {
            std::vector<std::thread> pool;
            uint64_t sums[8];
            const auto start = clock::now();
            for (int i = 0; i < threads; ++i) {
                pool.emplace_back([&, i] { sums[i] = scan(data + i * chunk, chunk); });
            }
            for (auto &t : pool) t.join();
            const double seconds = std::chrono::duration<double>(clock::now() - start).count();
            uint64_t sum = 0;
            for (int i = 0; i < threads; ++i) sum += sums[i];
            if (sum != reference) return 2;
            if (pass > 0) std::printf("%d,%d,%d,%.4f,%.3f\n", series, threads, pass,
                                      seconds * 1000, bytes / double(1ull << 30) / seconds);
        }
    }
    std::free(data);
}
