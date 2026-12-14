#!/bin/zsh
# Full (host + device) compile of one ggml-cuda .cu file to an object for macOS x86_64.
# Device code becomes PTX inside a Telluda fat-binary container (stand-in ptxas/fatbinary in cuda-sdk/bin).
CL=~/ENV5/telluda/toolchain/clang+llvm-15.0.7-x86_64-apple-darwin21.0/bin/clang++
H=${0:A:h}; R=$H/cuda-sdk; G=~/src/llama.cpp/ggml; SDK=$(xcrun --show-sdk-path)
out=${2:-$H/obj/${1:t:r}.o}
exec $CL -x cuda --cuda-path=$R --cuda-gpu-arch=sm_61 -c -O2 -std=c++17 -w -fPIC -isysroot $SDK \
  -Xclang -target-sdk-version=11.5 -Wno-unknown-cuda-version -mllvm -inline-threshold=100000 \
  -I$G/include -I$G/src -I$G/src/ggml-cuda -DGGML_CUDA_FORCE_MMQ -DGGML_CUDA_NO_VMM -DGGML_BACKEND_DL -DGGML_BACKEND_BUILD -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_BUILD -DNDEBUG \
  $(cat $H/fa_defs.txt) ${=EXTRA} "$1" -o "$out"
