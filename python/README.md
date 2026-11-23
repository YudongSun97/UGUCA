# uguca python interface

Uses [nanobind](https://github.com/wjakob/nanobind) to create a python interface for the uguca library.

The module is built with the stable ABI, so it works with any Python >= 3.12.
Type hints (`.pyi` stubs) are generated automatically at the end of each build.

## Installation

1. Compile the uguca library with `-DUCA_PYTHON=ON`.
2. `cd build/python`
3. `pip install .` (or `pip install -e . --config-settings editable_mode=compat` for editable mode)
