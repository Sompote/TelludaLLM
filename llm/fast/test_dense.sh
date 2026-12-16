#!/bin/sh
set -eu
src="$HOME/src/llama.cpp"
bin="$src/build-host/bin"
here=$(cd "$(dirname "$0")" && pwd)
dest="$here/build"
clang++ -std=c++17 -O2 -I"$src/ggml/include" "$here/test_dense.cpp" \
  -L"$bin" -lggml -lggml-base -Wl,-rpath,"$bin" -o "$dest/test_dense"
case "${2:-}" in
    --rowpack) plugin=rowpack ;;
    '') plugin=dense ;;
    *) echo "usage: test_dense.sh [threads] [--rowpack]" >&2; exit 1 ;;
esac
"$dest/test_dense" "$dest/workers/libggml-cpu.so" "$dest/$plugin/libggml-cpu.so" "${1:-6}" ${2:+"$2"}
