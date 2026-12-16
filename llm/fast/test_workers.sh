#!/bin/sh
# Compare optimized paths to the unmodified host CPU backend.
set -eu
src="$HOME/src/llama.cpp"
bin="$src/build-host/bin"
here=$(cd "$(dirname "$0")" && pwd)
dest="$here/build"
clang++ -std=c++17 -O2 -I"$src/ggml/include" "$here/test_workers.cpp" \
  -L"$bin" -lggml -lggml-base -Wl,-rpath,"$bin" -o "$dest/test_workers"
unset GGML_CPU_DISABLE_FUSION TELLUDA_FUSED_MOE
if [ "${1:-}" = --rowpack ]; then
    unset TELLUDA_BATCH_MOE
    for test in '' --dense --moe --batch; do
        "$dest/test_workers" "$dest/workers/libggml-cpu.so" ${test:+"$test"} > "$dest/reference.bin"
        "$dest/test_workers" "$dest/rowpack/libggml-cpu.so" ${test:+"$test"} \
            > "$dest/rowpack.bin" 2> "$dest/test_rowpack.log"
        cmp "$dest/reference.bin" "$dest/rowpack.bin"
        case "$test" in
            --dense) grep -F 'Telluda row packing: dense' "$dest/test_rowpack.log" ;;
            --batch) if grep -F 'Telluda row packing:' "$dest/test_rowpack.log"; then exit 1; fi ;;
            *) grep -F 'Telluda row packing: expert' "$dest/test_rowpack.log" ;;
        esac
    done
    echo "Single-row packing and batch fallback match the worker plugin."
    exit 0
fi
compare() {
    "$dest/test_workers" "$bin/libggml-cpu.so" "$@" > "$dest/reference.bin"
    TELLUDA_BATCH_MOE=1 TELLUDA_FUSED_MOE=1 "$dest/test_workers" "$dest/workers/libggml-cpu.so" "$@" \
        > "$dest/workers.bin" 2> "$dest/test_workers.log"
    cmp "$dest/reference.bin" "$dest/workers.bin"
    if [ "${1:-}" = --batch ]; then
        grep -F 'Telluda batch queue:' "$dest/test_workers.log"
        return
    fi
    grep -F 'Telluda CPU expert queue:' "$dest/test_workers.log"
}
compare
compare --moe
grep -F 'Telluda fused MoE:' "$dest/test_workers.log"
compare --batch
echo "Worker, batch and fused outputs match the host CPU plugin."
