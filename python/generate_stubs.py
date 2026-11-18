#!/bin/python3
"""Generate stubs for the uguca module.

The stubs are generated from the installed uguca package (the compiled
extension in build/python) and written to python/uguca/puguca.

Usage (from anywhere inside the repository):
    uv run --with pybind11-stubgen --with black python python/generate_stubs.py

Dependencies:
    - pybind11-stubgen
    - black
"""

import os
import subprocess
import sys

MODULE_NAME = "uguca.puguca"
OUTPUT_DIR = "python"
ENUM_LOCATIONS = [
    "SolverMethod:uguca.puguca",
    "Format:uguca.puguca.io",
    "SpatialDirection:uguca.puguca",
    "EvolutionLaw:uguca.puguca.interface.RateAndStateLaw",
]

# change directory to root of the project where the .git folder is located
while not os.path.exists(".git"):
    os.chdir("..")
    if os.getcwd() == "/":
        raise RuntimeError("Error: Could not find the root of the project")

# Generate stubs for the uguca module
print("Generating stubs for the uguca module")
command = [sys.executable, "-m", "pybind11_stubgen", MODULE_NAME, "-o", OUTPUT_DIR]
for location in ENUM_LOCATIONS:
    command += ["--enum-class-locations", location]
subprocess.run(command, check=True)

# use black to format the generated stubs
print("Formatting the generated stubs with black")
subprocess.run([sys.executable, "-m", "black", os.path.join(OUTPUT_DIR, "uguca")],
               check=True)