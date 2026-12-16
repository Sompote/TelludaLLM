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
  resident|workers|rowpack|dense|mtp|mtp-dense|repacked|fused|iqk|iqk-all|profile)
    unset TELLUDA_FUSED_MOE TELLUDA_IQK_DENSE TELLUDA_BATCH_MOE
    [[ $MODE == iqk-all ]] && export TELLUDA_IQK_DENSE=1
    [[ $MODE == fused ]] && export TELLUDA_FUSED_MOE=1
    repack=(--no-repack)
    [[ $MODE == repacked ]] && repack=(--no-host --repack)
    if [[ $MODE != resident ]]; then
      plugin=workers
      [[ $MODE == rowpack ]] && plugin=rowpack
      [[ $MODE == iqk || $MODE == iqk-all ]] && plugin=iqk
      [[ $MODE == profile ]] && plugin=profile
      [[ $MODE == dense || $MODE == mtp-dense ]] && plugin=dense
      B=${0:A:h}/../../llm/fast/build/$plugin
      if [[ $MODE == profile ]]; then
        export DYLD_LIBRARY_PATH=$B${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}
      fi
      if [[ ! -x $B/llama-server || ! -f $B/libggml-cpu.so ]]; then
        print -u2 "Build the CPU plugin with python3 llm/fast/build.py --$plugin"
        exit 1
      fi
    fi
    # The IQ2 suffix is smaller than IQ3. Keep each suffix contiguous so
    # the CPU hands off the hidden state to the GPU only once per step.
    devices=(-dev CUDA0)
    blocks=${RESIDENT_BLOCKS:-6}
    if [[ ${M:t} == Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf ]]; then
      blocks=${RESIDENT_BLOCKS:-11}
      case $blocks in
        [1-9]|10) ;;
        11) export TELLUDA_HEAP_MB=3584 ;;
        14)
          # A single Radeon exposes two private heaps as logical CUDA devices.
          # Equal halves put eight blocks in the first, six plus output in the second.
          export TELLUDA_HEAP_MB=2450 TELLUDA_POOLS=vram:2450 TELLUDA_STAGING=1 TELLUDA_HEAP=private
          devices=(-dev CUDA0,CUDA1 -sm layer -ts 1,1) ;;
        *) print -u2 "Use 1 to 11 blocks, or 14 with IQ2"; exit 2 ;;
      esac
    elif [[ ${M:t} == *-UD-IQ3_XXS-* && $blocks != [1-7] ]]; then
      print -u2 "Use 1 to 7 resident IQ3 blocks with the 3500 MiB heap"
      exit 2
    elif [[ $blocks != [1-9] && $blocks != 10 ]]; then
      print -u2 "Use 1 to 10 blocks"
      exit 2
    fi
    if [[ $MODE == profile && $blocks != 10 && $blocks != 11 ]]; then
      print -u2 "The profile analyzer expects ten or eleven GPU blocks"
      exit 2
    fi
    # llama.cpp counts both the output and the optional prediction block.
    print -u2 "Telluda resident: $blocks active GPU blocks"
    export TELLUDA_DEVICE=${TELLUDA_DEVICE:-amd} TELLUDA_NARROW_DIRECT=1
    if [[ $MODE == mtp || $MODE == mtp-dense ]]; then
      if [[ $blocks != 11 ]]; then
        print -u2 "MTP requires eleven GPU blocks"
        exit 2
      fi
      # Keep the prediction block and shared vocabulary projection in one
      # private pool. Limit the draft state buffer to 65 rows of 8192 floats.
      export TELLUDA_BATCH_MOE=1
      export TELLUDA_HEAP_MB=2100 TELLUDA_POOLS=vram:2250 TELLUDA_STAGING=1 TELLUDA_HEAP=private
      devices=(-dev CUDA0,CUDA1 -sm layer -ts 1,1 -b 64)
      draft_max=${DRAFT_MAX:-3}
      if [[ $draft_max != [1-3] ]]; then
        print -u2 "DRAFT_MAX must be 1, 2 or 3"
        exit 2
      fi
      SPEC="--spec-type draft-mtp --spec-draft-n-max $draft_max --spec-draft-n-min 1"
    fi
    DEV=("${devices[@]}" -ngl $((blocks + 2)) -ot per_layer_token_embd=CPU --no-op-offload
         "${repack[@]}" -ub 8 -lv 4) ;;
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
