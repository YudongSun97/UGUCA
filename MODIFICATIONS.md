# Modifications to uguca

This branch (`yudong-2025`) is a modified version of
[uguca](https://gitlab.com/uguca/uguca), based on upstream commit
`4ac740f` (merge of `20-quasi-dynamic-implement-quasi-dynamic-half-space`).

uguca is Copyright (C) 2021 ETH Zurich (David S. Kammer) and is licensed under
the GNU Lesser General Public License v3.0 or later (see `COPYING.LESSER` and
`COPYING`). These modifications are distributed under the same license.

Modified by Yudong Sun. They were used to run UGUCA from FDRA earthquake-cycle
output (rate-and-state friction, SongMcLaskey laboratory-scale setups).

## Changes

### 1. Node range for the velocity update (`bi`, `be`) — 2023-07-28

`HalfSpace::computeVelocity` updates the velocity only for nodes `n` with
`bi*N <= n < be*N` (`0 <= bi < be <= 1`); nodes outside that range are not
updated by it. This was used to impose the slip rate in the boundary zones
taken from FDRA. The defaults `bi = 0`, `be = 1` give the original behavior.

| File | Change |
|---|---|
| `src/half_space/half_space.hh`, `.cc` | `computeVelocity(bool predicting = false, float bi = 0., float be = 1.)` and the private `computeVelocity(NodalField &, float bi = 0., float be = 1.)`; the node loop runs over `[int(bi*N), int(be*N))` |
| `src/interface/interface.hh`, `.cc` | `init(bool velocity_initial_conditions = false, float bi = 0., float be = 1.)`, `advanceTimeStep(bool dynamic = true, float bi = 0., float be = 1.)`, `computeVelocity(bool predicting = false, float bi = 0., float be = 1.)` pass `(bi, be)` on to the half spaces |

### 2. Spatially variable reference friction `f0` — 2024-10-07

`RateAndStateLaw::f0` was a single `double`; it is now a per-node
`NodalFieldComponent`, like `a`, `b` and `Dc`.

| File | Change |
|---|---|
| `src/interface/laws/rate_and_state_law.hh`, `.cc` | constructor argument renamed `f0` → `f0_default` (all nodes are set to it); new accessor `getf0()`; `computeCohesiveForces` and `computeTheta` use `f0_p[i]`; `f0` is registered for restart |

Code that constructs `RateAndStateLaw` positionally does not need to change.
To set a profile, fill `law.getf0()` after construction.

### 3. Precomputed kernels for ν = 0.30 — 2024-10-08

New files `kernels/nu0.30_h00.txt`, `nu0.30_h01.txt`, `nu0.30_h11.txt`,
generated with the existing script: `./laplace_inverse.py 0.30` (needs `mpmath`).

### 4. Test update — 2026-12-28

`test/test_interface.cc`: the mock `HalfSpace::computeVelocity` uses the new
`(bool, float, float)` signature so it still overrides the virtual function.
With this change the test results match upstream `4ac740f`.

## Not included

Two earlier local edits only applied to the MIT Engaging cluster and are not part of this branch:
`UCA_SIMULATIONS ON` in `CMakeLists.txt` (needs a local `simulations/` directory)
and the cluster-specific Python path in the first line of `kernels/laplace_inverse.py`.
