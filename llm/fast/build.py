"""Build an isolated ggml scheduler using the current llama.cpp b59625c Ninja objects."""
from pathlib import Path
import shlex
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HOST = Path.home() / "src/llama.cpp/build-host"
OUT = HERE / "build/stream"


def build(work):
    commands = subprocess.check_output(
        ["ninja", "-t", "commands", "ggml-base"], cwd=HOST, text=True
    ).splitlines()
    compile_line, = [line for line in commands if line.endswith("/ggml-backend.cpp")]
    args = shlex.split(compile_line)
    source = Path(args[-1])
    patched = work / source.name
    subprocess.run(["patch", "-s", "-o", patched, source, HERE / "stream.patch"],
                   cwd=work, check=True)

    # Reuse the host ABI, include paths and optimizations. Keep all output local.
    original_obj = args[args.index("-o") + 1]
    flags = args[:args.index("-MD")]
    obj = work / "ggml-backend.cpp.o"
    subprocess.run([*flags, "-c", patched, "-o", obj], cwd=HOST, check=True)
    link_line, = [line for line in commands if " -dynamiclib " in line and original_obj in line]
    link = shlex.split(link_line.removeprefix(": && ").removesuffix(" && :"))
    link[link.index(original_obj)] = obj
    library = work / "libggml-base.1.dylib"
    link[link.index("-o") + 1] = library
    subprocess.run(link, cwd=HOST, check=True)
    library.replace(OUT / library.name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        build(Path(directory))
