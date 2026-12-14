#!/bin/zsh
# Link ggml-cuda (compiled by objc.sh) + Telluda's cudart/cuBLAS shims into a llama.cpp backend
# plug-in, libggml-cuda.so, next to the host build's binaries (GGML_BACKEND_DL loads it at start).
set -e
H=${0:A:h}; T=~/ENV5/telluda; B=~/src/llama.cpp/build-host/bin
CL=$T/toolchain/clang+llvm-15.0.7-x86_64-apple-darwin21.0/bin/clang++
SDK=$(xcrun --show-sdk-path)
# shims (rebuilt every time: they are small)
$CL -x cuda --cuda-path=$H/cuda-sdk --cuda-gpu-arch=sm_61 -c -O2 -std=c++17 -fPIC -isysroot $SDK -Xclang -target-sdk-version=11.5 \
    -Wno-unknown-cuda-version -mllvm -inline-threshold=100000 $T/cudart/telluda_gemm.cu -o $H/shim_gemm.o
clang++ -c -O2 -std=c++17 -fPIC -I$H/cuda-sdk/include $T/cudart/telluda_cublas.cpp -o $H/shim_cublas.o
clang -c -O2 -fPIC -Wno-deprecated-declarations -I$H/cuda-sdk/include $T/cudart/telluda_cudart.c -o $H/shim_cudart.o
clang++ -dynamiclib -o $B/libggml-cuda.so $H/obj/*.o $H/shim_gemm.o $H/shim_cublas.o $H/shim_cudart.o \
    -isysroot $SDK -L$B -lggml-base -L$T/target/release -ltelluda \
    -Wl,-rpath,$T/target/release -Wl,-rpath,@loader_path -framework Metal -framework Foundation ${=LDEXTRA}
echo "linked $B/libggml-cuda.so"
