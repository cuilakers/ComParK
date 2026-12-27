import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WINDOWS = os.name == "nt"
PY = ('& ' if WINDOWS else '') + f'"{sys.executable}"'


def run(*args):
    subprocess.run(args, cwd=ROOT, check=True)


def build(target, source):
    folder = Path("build")
    (ROOT / folder).mkdir(exist_ok=True)
    print(f"Building {target} from source...", flush=True)
    binary = folder / (target + (".exe" if WINDOWS else ""))
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-ffp-contract=off"]
    if shutil.which("g++"):
        run("g++", *flags, "-pthread", source, "-o", binary)
    elif WINDOWS and shutil.which("cl"):
        run("cl", "/nologo", "/EHsc", "/std:c++17", "/O2", "/fp:strict", "/utf-8",
            "/Fo" + str(folder / (target + ".obj")), "/Fe" + str(binary), source)
    elif importlib.util.find_spec("ziglang"):
        run(sys.executable, "-m", "ziglang", "c++", *flags, source, "-o", binary)
    elif shutil.which("clang++"):
        run("clang++", *flags, "-pthread", source, "-o", binary)
    elif shutil.which("cmake"):
        output = folder / "cmake"
        run("cmake", "-S", ".", "-B", output, "-DCMAKE_BUILD_TYPE=Release")
        run("cmake", "--build", output, "--config", "Release", "--target", target)
        binary = output / binary.name
    else:
        sys.exit("No C++ compiler found. Install a C++17 compiler or run:\n"
                 f'{PY} -m pip install ziglang==0.13.0')
    return ROOT / binary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=["paper", "ene"])
    parser.add_argument("threads", type=int, nargs="?")
    args = parser.parse_args()
    if args.threads is not None and not 1 <= args.threads <= 128:
        parser.error("Use 1 to 128 threads.")
    if args.experiment == "paper":
        binary = build("compark", "src/main.cpp")
        options = ["--threads", str(args.threads)] if args.threads else []
        for app, name in [("movie", "Movie Recommendation"), ("cut", "Maximum Weighted Cut")]:
            print(name, flush=True)
            run(binary, app, *options)
        plot = ["plot.py", "results"]
    else:
        binary = build("ene_movie", "additional/ene/main.cpp")
        print("Movie Recommendation (ENE)", flush=True)
        run(binary, str(args.threads or 4))
        plot = ["additional/ene/plot.py"]
    if not importlib.util.find_spec("matplotlib"):
        sys.exit("CSV files saved. To generate the figure, run:\n"
                 f'{PY} -m pip install "matplotlib>=3.5"\n'
                 f'{PY} ' + " ".join(plot))
    run(sys.executable, *plot)
    print("Saved " + ("results/exp.pdf" if args.experiment == "paper" else "additional/ene/results/ene_movie.pdf"))


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
