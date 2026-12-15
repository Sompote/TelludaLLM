#!/bin/zsh
# Start llama-server on the Telluda CUDA plug-in (or CPU with MODE=cpu); SPEC="--spec-type draft-mtp ..." adds MTP drafting.
M=${QWEN_MODEL:-$HOME/models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
B=~/src/llama.cpp/build-host/bin
T=${T:-8}; PORT=${PORT:-8099}
if [[ $MODE == control || $MODE == stream ]]; then
  scheduler=${0:A:h}/../../llm/fast/build/stream
  if [[ ! -f $scheduler/libggml-base.1.dylib ]]; then
    print -u2 "Build the optimized backend with python3 llm/fast/build.py"
    exit 1
  fi
  unset TELLUDA_STREAM
  [[ $MODE == stream ]] && export TELLUDA_STREAM=1
  export DYLD_LIBRARY_PATH=$scheduler${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}
  set -- --no-repack "$@"
  MODE=router
fi
case ${MODE:-gpu} in
  cpu) DEV=(-dev none) ;;
  head) DEV=(-dev CUDA0 -ngl 1 --no-op-offload) ;;
  resident)
    # llama.cpp counts the output and the unused prediction block in -ngl.
    # Keep six complete decoding blocks in VRAM without per-token weight uploads.
    export TELLUDA_DEVICE=${TELLUDA_DEVICE:-amd} TELLUDA_NARROW_DIRECT=1
    DEV=(-dev CUDA0 -ngl 8 -ot per_layer_token_embd=CPU --no-op-offload
         --no-repack -ub 8 -lv 4) ;;
  experts)
    # Keep the backing tensors on the host. Cache selected experts on CUDA0.
    # Telluda's private heap cannot directly dereference mmap'd host weights.
    export LLAMA_MOE_CACHE_IN_GRAPH=0 TELLUDA_NARROW_DIRECT=1
    export TELLUDA_DEVICE=${TELLUDA_DEVICE:-amd}
    # Bound each microbatch to 64 selections per block so every quantization
    # group can use the cache during prompt processing as well as decoding.
    DEV=(-dev CUDA0 -ngl 99 --cpu-moe -ot per_layer_token_embd=CPU
         --moe-cache-mib 896 --moe-cache-cpu-share 0 --no-op-offload
         --no-repack -ub 8 -lv 4) ;;
  gpu|direct|router)
    overrides=per_layer_token_embd=CPU
    if [[ $MODE == router ]]; then
      # Place the router projection on the CPU with the routed experts.
      overrides+=',ffn_gate_inp[.]weight=CPU'
    fi
    DEV=(-dev CUDA0 -ngl 99 --n-cpu-moe ${NCPUMOE:-99} -ot "$overrides" --no-op-offload)
    if [[ $MODE == direct || $MODE == router ]]; then
      export TELLUDA_NARROW_DIRECT=1
    fi ;;
  *) print -u2 "Unknown MODE: $MODE"; exit 2 ;;
esac
export TELLUDA_HEAP_MB=${TELLUDA_HEAP_MB:-3500} TELLUDA_ROUTE=gpu
exec $B/llama-server -m "$M" -t $T -fa ${FA:-on} -c 4096 --port $PORT --no-warmup --jinja ${=DEV} ${=SPEC} "$@"
