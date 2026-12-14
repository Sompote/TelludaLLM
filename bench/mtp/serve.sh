#!/bin/zsh
# Start llama-server on the Telluda CUDA plug-in (or CPU with MODE=cpu); SPEC="--spec-type draft-mtp ..." adds MTP drafting.
M=~/models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
B=~/src/llama.cpp/build-host/bin
T=${T:-8}; PORT=${PORT:-8099}
if [[ $MODE == cpu ]]; then DEV=(-dev none); else DEV=(-dev CUDA0 -ngl 99 --n-cpu-moe ${NCPUMOE:-99} -ot per_layer_token_embd=CPU --no-op-offload); fi
export TELLUDA_HEAP_MB=${TELLUDA_HEAP_MB:-3500} TELLUDA_ROUTE=gpu
exec $B/llama-server -m $M -t $T -fa on -c 4096 --port $PORT --no-warmup --jinja ${=DEV} ${=SPEC} "$@"
