# ComParK

Extract the archive and open a terminal in the folder containing `run.py`. The datasets are included in `data/`.

## Setup

Use Python 3.8 or later. If you already have a C++17 compiler such as MinGW-w64 g++ or GCC, install Matplotlib with `python -m pip install "matplotlib>=3.5"`. On Linux, use `python3` in place of `python`.

If you have Python but no C++ compiler, install both dependencies with one command.

```sh
python -m pip install "matplotlib>=3.5" ziglang==0.13.0
```

The scripts build the C++ programs from source in `build/`. CMake is optional.

## Run

| Experiment | Windows (PowerShell) | Linux |
| --- | --- | --- |
| Main comparison | `.\run_paper.bat` | `sh run_paper.sh` |
| Additional comparison with ENE | `.\run_ene.bat` | `sh run_ene.sh` |

You can also run `python run.py paper` or `python run.py ene`. The two experiments run independently.

## Results

| Experiment | Tables | Figure |
| --- | --- | --- |
| Main comparison | [`results/cut.csv`](results/cut.csv), [`results/movie.csv`](results/movie.csv) | [`results/exp.pdf`](results/exp.pdf) |
| Additional comparison with ENE | [`additional/ene/results/ene_movie.csv`](additional/ene/results/ene_movie.csv) | [`additional/ene/results/ene_movie.pdf`](additional/ene/results/ene_movie.pdf) |

To redraw the figures from the included tables, run `python plot.py results` and `python additional/ene/plot.py`.
