"""Build isolated scheduler or CPU plugins using llama.cpp b59625c Ninja objects."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HOST = Path.home() / "src/llama.cpp/build-host"


def build(work, out, workers):
    target = "ggml-cpu" if workers else "ggml-base"
    filename = "ggml-cpu.c" if workers else "ggml-backend.cpp"
    patch = "workers.patch" if workers else "stream.patch"
    commands = subprocess.check_output(
        ["ninja", "-t", "commands", target], cwd=HOST, text=True
    ).splitlines()
    compile_line, = [line for line in commands if line.endswith("/" + filename)]
    args = shlex.split(compile_line)
    source = Path(args[-1])
    patched = work / source.name
    subprocess.run(["patch", "-s", "-o", patched, source, HERE / patch],
                   cwd=work, check=True)

    if workers:
        shutil.copy2(HERE / "fused_moe.h", work)

    # Reuse the host ABI, include paths and optimizations. Keep all output local.
    original_obj = args[args.index("-o") + 1]
    flags = args[:args.index("-MD")]
    obj = work / (filename + ".o")
    subprocess.run([*flags, "-c", patched, "-o", obj], cwd=HOST, check=True)
    kind = " -bundle " if workers else " -dynamiclib "
    link_line, = [line for line in commands if kind in line and original_obj in line]
    link = shlex.split(link_line.removeprefix(": && ").removesuffix(" && :"))
    link[link.index(original_obj)] = obj
    library = work / ("libggml-cpu.so" if workers else "libggml-base.1.dylib")
    link[link.index("-o") + 1] = library
    subprocess.run(link, cwd=HOST, check=True)
    if workers:
        # Backend discovery looks next to the executable. Use a local copy
        # and link the other libraries without replacing the host CPU plugin.
        for name in ("llama-server", "libllama-server-impl.dylib"):
            shutil.copy2(HOST / "bin" / name, work / name)
            (work / name).replace(out / name)
        for f in (HOST / "bin").iterdir():
            dst = out / f.name
            if f.suffix in (".so", ".dylib") and f.name != library.name and not dst.exists():
                dst.symlink_to(f)
    library.replace(out / library.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", action="store_true", help="Build the CPU expert queue plugin")
    options = parser.parse_args()
    output = HERE / "build" / ("workers" if options.workers else "stream")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        build(Path(directory), output, options.workers)
