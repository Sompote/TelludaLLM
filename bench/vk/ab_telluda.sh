#!/bin/zsh
# Fair A/B: same build, same prompt, 32 tokens, each run starts at CPU_Speed_Limit 100. Modes: gpu (dense on 5500M) / cpu (-dev none).
cd ${0:A:h}/..
M=~/models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf; B=~/src/llama.cpp/build-host/bin; export TELLUDA_HEAP_MB=3500 TELLUDA_ROUTE=gpu TELLUDA_DEVICE=amd
export VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json GGML_VK_VISIBLE_DEVICES=0
cool() { for i in $(seq 1 90); do [[ $(pmset -g therm | awk '/CPU_Speed_Limit/{print $3}') -ge 100 ]] && return; sleep 10; done; }
lim() { pmset -g therm | awk '/CPU_Speed_Limit/{print $3}'; }
for round in 1 2 3; do for mode in telluda cpu; do
  if [[ $mode == telluda ]]; then DEV=(-dev CUDA0 -ngl 99 --n-cpu-moe 41 -ot per_layer_token_embd=CPU --no-op-offload); else DEV=(-dev none); fi
  $B/llama-server -m $M -t 8 -fa off -c 4096 --port 8098 --no-warmup --jinja ${=DEV} > vk/abt_$mode.log 2>&1 &
  for i in $(seq 1 200); do curl -s localhost:8098/health | grep -q ok && break; sleep 2; done
  python3 mtp/ask.py 8098 4 >/dev/null      # page weights in
  cool; s=$(lim)
  echo "round$round $mode $(python3 mtp/ask.py 8098 32)  limit $s->$(lim)"
  pkill -f "llama-server.*8098"; sleep 5
done; done
