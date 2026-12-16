"""Build isolated scheduler or CPU plugins using llama.cpp b59625c Ninja objects."""
import argparse
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
HOST = Path.home() / "src/llama.cpp/build-host"
IK_REV = "cbccaf356e139553a06ad11f0ff22e77378ab524"


def build_iqk(work, out):
    src = HERE / "build/ik-src"
    build_dir = HERE / "build/ik"
    if not (src / ".git").exists() or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=src, text=True).strip() != IK_REV:
        raise SystemExit(f"Check out ik_llama.cpp {IK_REV} at {src}")
    subprocess.run(["cmake", "-S", src, "-B", build_dir, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF",
                    "-DGGML_NATIVE=ON", "-DGGML_OPENMP=OFF", "-DGGML_IQK_MUL_MAT=ON",
                    "-DGGML_IQK_FLASH_ATTENTION=OFF", "-DGGML_METAL=OFF",
                    "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_BUILD_TESTS=OFF"],
                   check=True)
    subprocess.run(["cmake", "--build", build_dir, "--target", "ggml", "-j", "4"], check=True)
    # Bind the fork's symbols privately. Only raw matrix operations are exported.
    lib = work / "libtelluda-iqk.dylib"
    subprocess.run(["clang++", "-std=c++17", "-march=native", "-O3", "-dynamiclib",
                    HERE / "iqk_bridge.cpp", "-I", src / "ggml/include", "-I", src / "ggml/src",
                    build_dir / "ggml/src/libggml.a", "-framework", "Accelerate", "-Wl,-dead_strip",
                    *[f"-Wl,-exported_symbol,_telluda_iqk_{name}" for name in ("expert", "dense", "pack")],
                    f"-Wl,-install_name,@loader_path/{lib.name}", "-o", lib], check=True)
    return lib.replace(out / lib.name)


def build(work, out, workers, iqk, profile=False, dense=False, rowpack=False):
    target = "ggml-cpu" if workers else "ggml-base"
    filename = "ggml-cpu.c" if workers else "ggml-backend.cpp"
    patch = "workers.patch" if workers else ("profile_base.patch" if profile else "stream.patch")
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
    if workers and not (profile or iqk):
        subprocess.run(["patch", "-s", patched, HERE / "batch.patch"], cwd=work, check=True)
    if rowpack:
        subprocess.run(["patch", "-s", patched, HERE / "rowpack.patch"], cwd=work, check=True)
    if dense:
        shutil.copy2(HERE / "dense_avx2.h", work)
        subprocess.run(["patch", "-s", patched, HERE / "dense.patch"], cwd=work, check=True)
    if workers and profile:
        shutil.copy2(HERE / "profile_cpu.h", work)
        subprocess.run(["patch", "-s", patched, HERE / "profile_cpu.patch"], cwd=work, check=True)
    if iqk:
        bridge = build_iqk(work, out)
        shutil.copy2(HERE / "iqk_host.h", work)
        subprocess.run(["patch", "-s", patched, HERE / "iqk.patch"], cwd=work, check=True)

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
    if iqk:
        link.append(bridge)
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
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--workers", action="store_true", help="Build the CPU expert queue plugin")
    modes.add_argument("--iqk", action="store_true", help="Build isolated ik_llama.cpp CPU kernels")
    modes.add_argument("--profile", action="store_true", help="Build instrumented CPU and scheduler libraries")
    modes.add_argument("--dense", action="store_true", help="Build AVX2 projection kernels for one to four tokens")
    modes.add_argument("--rowpack", action="store_true", help="Pack each single-token activation row on one worker")
    options = parser.parse_args()
    mode = next((name for name, selected in vars(options).items() if selected), "stream")
    output = HERE / "build" / mode
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as directory:
        if options.profile:
            build(Path(directory), output, False, False, profile=True)
        build(Path(directory), output, mode != "stream", options.iqk, profile=options.profile,
              dense=options.dense, rowpack=options.rowpack)
