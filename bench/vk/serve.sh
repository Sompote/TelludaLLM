#!/bin/zsh
# llama-server on the Vulkan (MoltenVK) build, AMD 5500M = Vulkan0. NCPUMOE = expert layers kept on CPU.
M=~/models/qwen4-35b/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
B=~/src/llama.cpp/build-vk/bin
export VK_ICD_FILENAMES=$(brew --prefix molten-vk)/etc/vulkan/icd.d/MoltenVK_icd.json GGML_VK_VISIBLE_DEVICES=0
T=${T:-8}; PORT=${PORT:-8098}
exec $B/llama-server -m $M -t $T -fa ${FA:-off} -c 4096 --port $PORT --no-warmup --jinja \
  -dev Vulkan0 -ngl 99 --n-cpu-moe ${NCPUMOE:-41} -ot per_layer_token_embd=CPU --no-op-offload ${=SPEC} "$@"
