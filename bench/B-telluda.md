| model                          |       size |     params | backend    |  n_cpu_moe | threads |  fa | dev          | ot                    |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ---------: | ------: | --: | ------------ | --------------------- | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw |  26.75 GiB |    56.38 B | BLAS,CUDA  |         99 |       6 |   1 | CUDA0        | per_layer_token_embd=CPU |            pp64 |          4.69 ± 0.56 |
| qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw |  26.75 GiB |    56.38 B | BLAS,CUDA  |         99 |       6 |   1 | CUDA0        | per_layer_token_embd=CPU |            tg32 |          2.33 ± 0.24 |

build: b59625c (1)
