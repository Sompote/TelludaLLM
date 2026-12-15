"""Compare both optional IQK paths to host ggml on deterministic inputs."""
from array import array
from pathlib import Path
import math
import os
import subprocess

here = Path(__file__).resolve().parent
build = here / "build"
host = Path.home() / "src/llama.cpp/build-host/bin/libggml-cpu.so"
plugin = build / "iqk/libggml-cpu.so"


def compute(path, dense):
    args = [build / "test_workers", path]
    if dense:
        args.append("--dense")
    result = subprocess.run(args, check=True, capture_output=True,
                            env=dict(os.environ, TELLUDA_IQK_DENSE=str(int(dense))))
    if path == plugin:
        for op in (["Q4_K", "Q6_K"] if dense else ["expert"]):
            if f"Telluda IQK: {op} matvec active" not in result.stderr.decode():
                raise RuntimeError(f"{op} was not dispatched")
    return array("f", result.stdout)


def check(dense):
    reference = compute(host, dense)
    output = compute(plugin, dense)
    formats = ["Q4_K", "Q6_K"] if dense else ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS"]
    sizes = [512]*3 if dense else [2048*8, 512*8]
    offset = 0
    for fmt in formats:
        errors = []
        for size in sizes:
            for threads in [1, 4, 6, 8]:
                a = reference[offset:offset+size]
                b = output[offset:offset+size]
                if len(a) != size or len(b) != size:
                    raise RuntimeError("Truncated output")
                offset += size
                error = math.sqrt(sum((x-y)**2 for x, y in zip(a, b))/sum(x*x for x in a))
                # The dense kernels quantize the float input in groups of 32
                # instead of 256. Experts keep the original activation values.
                if not math.isfinite(error) or error > (0.02 if dense else 1e-6):
                    raise RuntimeError(f"{fmt}, {threads} threads, relative L2 error {error}")
                errors.append(error)
        print(f"{fmt}: {len(errors)} tensors, maximum relative L2 error {max(errors):.6g}")
    if offset != len(output) or offset != len(reference):
        raise RuntimeError("Unexpected output length")


if __name__ == "__main__":
    subprocess.run([here / "test_workers.sh"], check=True)
    check(False)
    check(True)
