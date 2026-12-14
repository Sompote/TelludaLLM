| model                          |       size |     params | backend    | threads |  fa | dev          |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --: | ------------ | --------------: | -------------------: |
| qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw |  26.75 GiB |    56.38 B | BLAS,CUDA  |       6 |   1 | none         |            pp64 |          6.21 ± 1.01 |
| qwen4exp 35B.A3B IQ3_XXS - 3.0625 bpw |  26.75 GiB |    56.38 B | BLAS,CUDA  |       6 |   1 | none         |            tg32 |          2.70 ± 0.20 |

build: b59625c (1)
