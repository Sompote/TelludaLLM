#!/bin/zsh
# Layer split: last NGL layers fully on GPU (attention + experts), the rest fully on CPU -> 2 crossings per token.
# usage: split/run.sh vk|telluda NGL...   (cool start each, 32 tokens, -p 16)
cd ${0:A:h}/..
M=~/models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
mode=$1; shift
if [[ $mode == vk ]]; then B=~/src/llama.cpp/build-vk/bin; D=Vulkan0
  export VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json GGML_VK_VISIBLE_DEVICES=0
else B=~/src/llama.cpp/build-host/bin; D=CUDA0; export TELLUDA_ROUTE=gpu TELLUDA_DEVICE=amd TELLUDA_HEAP_MB=${TELLUDA_HEAP_MB:-6500}; fi
cool() { for i in $(seq 1 90); do [[ $(pmset -g therm | awk '/CPU_Speed_Limit/{print $3}') -ge 100 ]] && return; sleep 10; done; }
lim() { pmset -g therm | awk '/CPU_Speed_Limit/{print $3}'; }
for N in "$@"; do cool; s=$(lim)
  r=$($B/llama-bench -m $M -t 8 -fa 0 -p 16 -n 32 -r 1 -dev $D -ngl $N -ot per_layer_token_embd=CPU -nopo 1 -o csv 2>split/err_${mode}_$N.log | tail -2 | awk -F, '{print $(NF-1)}' | tr '\n' ' ')
  echo "$mode ngl=$N pp16/tg32 tok/s: $r limit $s->$(lim)  $(grep -oE 'Vulkan0 model buffer size *= *[0-9.]+ MiB|CUDA0 model buffer size *= *[0-9.]+ MiB' split/err_${mode}_$N.log | head -1)"
done
