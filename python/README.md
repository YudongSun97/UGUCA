# uguca python interface

Uses [nanobind](https://github.com/wjakob/nanobind) to create a python interface for the uguca library.

The module is built with the stable ABI, so it works with any Python >= 3.12.
Type hints (`.pyi` stubs) are generated automatically at the end of each build.

## Requirements

The same as for the C++ library: a C++ compiler, [CMake](https://cmake.org/), [FFTW](http://www.fftw.org) (3.x) and MPI.
They cannot be installed with pip; on a cluster, load the corresponding modules first.
Python packages (only `numpy`) are installed automatically.

## Installation

`pip` and `uv` build uguca themselves: they run CMake with `-DUCA_PYTHON=ON` through
[scikit-build-core](https://scikit-build-core.readthedocs.io/). No manual compilation is needed.

### In your own project

Add uguca as a git submodule and install it from there:

```bash
git submodule add https://gitlab.com/uguca/uguca.git uguca
uv add ./uguca           # or: pip install ./uguca
```

To get a newer uguca later: `git submodule update --remote uguca`, then `uv sync --reinstall-package uguca`.

> **Note:** the precomputed kernels are installed with the package, so `readPrecomputedKernels()`
> finds them whatever the install (submodule, clone or git URL). To use other kernels, pass their
> folder: `material.readPrecomputedKernels("/path/to/kernels/")`.

### Inside the uguca repository (development)

```bash
uv sync                      # uguca + numpy
uv sync --group examples     # + matplotlib, for the examples
uv sync --group benchmarks   # + matplotlib, scipy, requests, beautifulsoup4, for the benchmarks
```

Changes to the Python files in `python/uguca/` take effect immediately.
After changing C++ code, rebuild with `uv sync --reinstall-package uguca`.

### Manual build

The previous way still works:

1. Compile the uguca library with `-DUCA_PYTHON=ON`.
2. `cd build/python`
3. `pip install .`

## Examples and benchmarks

```bash
cd examples/python
uv run python basic_example.py
uv run python basic_example_plot.py
uv run mpirun -n 4 python fracture-3d.py                     # parallel run

uv run --group benchmarks python ../../benchmarks/python/TPV3/TPV3.py -N 256
```

The C++ examples and benchmarks are built and run as described in the main [README](../README.md).