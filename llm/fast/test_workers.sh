#!/bin/sh
# Compare both optimized paths to the unmodified host CPU backend.
set -eu
src="$HOME/src/llama.cpp"
bin="$src/build-host/bin"
here=$(cd "$(dirname "$0")" && pwd)
dest="$here/build"
clang++ -std=c++17 -O2 -I"$src/ggml/include" "$here/test_workers.cpp" \
  -L"$bin" -lggml -lggml-base -Wl,-rpath,"$bin" -o "$dest/test_workers"
unset GGML_CPU_DISABLE_FUSION TELLUDA_FUSED_MOE
compare() {
    "$dest/test_workers" "$bin/libggml-cpu.so" "$@" > "$dest/reference.bin"
    TELLUDA_FUSED_MOE=1 "$dest/test_workers" "$dest/workers/libggml-cpu.so" "$@" \
        > "$dest/workers.bin" 2> "$dest/test_workers.log"
    cmp "$dest/reference.bin" "$dest/workers.bin"
    grep -F 'Telluda CPU expert queue:' "$dest/test_workers.log"
}
compare
compare --moe
grep -F 'Telluda fused MoE:' "$dest/test_workers.log"
echo "Worker and fused outputs match the host CPU plugin."
