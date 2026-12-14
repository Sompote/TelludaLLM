#!/bin/zsh
# Compile one ggml-cuda .cu file to PTX (device only, sm_61) with Telluda's clang 15.
# usage: ./ptxc.sh <file.cu> [out.ptx]
CL=~/ENV5/telluda/toolchain/clang+llvm-15.0.7-x86_64-apple-darwin21.0/bin/clang++
R=${0:A:h}/cuda-sdk; G=~/src/llama.cpp/ggml; SDK=$(xcrun --show-sdk-path)
out=${2:-${0:A:h}/ptx/${1:t:r}.ptx}
exec $CL -x cuda --cuda-path=$R --cuda-gpu-arch=sm_61 --cuda-device-only -S -O2 -std=c++17 -w -isysroot $SDK \
  -mllvm -inline-threshold=100000 -I$G/include -I$G/src -I$G/src/ggml-cuda \
  -DGGML_CUDA_FORCE_MMQ -DGGML_CUDA_NO_VMM -DNDEBUG $(cat ${0:A:h}/fa_defs.txt) ${=EXTRA} "$1" -o "$out"
