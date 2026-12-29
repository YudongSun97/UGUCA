# BP1-FD-cycle

SEAS benchmark **BP1-FD** (2D antiplane, vertical strike-slip fault in a
half-space, regularized rate-and-state friction with aging law) simulated over
full earthquake cycles (1500 yr) with a hybrid quasi-dynamic / fully dynamic
solver. Problem description: `SEAS_BP1_FD.pdf`
(https://strike.scec.org/cvws/seas/download/SEAS_BP1_FD.pdf).

Modified by Yudong Sun (branch `cycle-dev`, based on upstream `main` 9515f1f).

## Method

The solver is the library class `EarthquakeCycleSolver`
(`src/interface/earthquake_cycle_solver.{hh,cc}`); this driver only sets up
BP1-FD and writes SEAS output.

| phase | solver | time step |
|---|---|---|
| interseismic / nucleation / postseismic (QD) | static elastic convolution (`HalfSpaceAdaptive`, `_quasi_dynamic`) + radiation damping `eta = mu/(2 cs)` | adaptive explicit RK 2(3) (Bogacki–Shampine) with FDRA's step-size control |
| coseismic (FD) | UGUCA spectral BIM (`_dynamic`) | fixed, `dt = 0.35 dx / cs` |

* **QD step (FDRA method).** The state `y = (u, theta)` is integrated with the
  Bogacki–Shampine 3(2) pair exactly as in FDRA's `private/ode.m` (`Pair23`):
  error `= h |F E|` with `E = [-5/72, 1/12, 1/9, -1/8]`, infinity norm, accept
  when `err <= RelTol`; on the first rejection
  `h *= max(0.5, 0.8 (RelTol/err)^(1/3))`, on later ones `h *= 0.5`; after an
  accepted step without rejection `h *= min(5, 0.8 (RelTol/err)^(1/3))`.
  At every stage the slip rate is solved (safeguarded Newton) from
  `tau0 + tau_static(u) - eta V = sigma a asinh(V/(2V0) exp((f0 + b ln(V0 theta/L))/a))`.
  Error scales: theta relative (`max(|theta|, |theta_new|)`), slip absolute
  with scale `L` (option `-s`). (FDRA also carries `V` as a state with a
  relative tolerance; here `V` is algebraic, so slip is controlled against
  `L` instead of a pure relative slip tolerance, which would loosen as slip
  accumulates over 1500 yr.) The step is capped at `-m` years (0.1 yr).
* **Switching.** QD → FD when `max V >= V_on` (1e-3 m/s, the SEAS seismic
  threshold); FD → QD when `max V < V_off` (5e-4 m/s). Entering FD fills the
  displacement history with the current value (steady state, as
  `HalfSpaceAdaptive` does); leaving FD hands `u` and `theta` back to the
  RK23 integrator.
* **Free surface.** Mirror symmetry in a periodic domain of `N` nodes: node
  `i` ↔ `N-1-i`; the surface lies between nodes `N/2-1` and `N/2`, node
  depths are `(j + 1/2) dx`. Below `Wf = 40 km` the slip rate is imposed
  (`Vp`). Default `N = 16384`, `dx = 25 m` → fault half-length 204.8 km.

## Using EarthquakeCycleSolver in another problem

```cpp
UnimatShearInterface interface(mesh, {_z}, mat, law, _adaptive);
// ... set load, constant pressure, a, b, Dc, initial velocity ...
interface.setTimeStep(0.35 * interface.getStableTimeStep()); // FD time step
law.init();
interface.init(true);
// set the initial theta here: Interface::init() advances theta by one dt
EarthquakeCycleSolver solver(mesh, interface, law);
solver.setRelTol(1e-6);
solver.setSwitchThresholds(1e-3, 5e-4);
solver.setMaxQDTimeStep(0.1 * 3.1536e7);
solver.setMirrorSymmetry(true);            // optional free surface
solver.imposeSlipRate(i, Vp);              // optional loading nodes
solver.init();
while (solver.getTime() < tf) {
  solver.advance(tf);
  // solver.getMode(), hasSwitched(), getSlip(), getSlipRate(),
  // getShearStress(), getTheta(), getMaxSlipRate() ...
}
```

Supported: `UnimatShearInterface` (`_adaptive`), `RateAndStateLaw`
(regularized; aging or slip law; zero plate velocity) with constant contact
pressure, slip along `_x` (mode II) or `_z` (mode III). MPI: all ranks call
the same methods; nodal data live on the mesh root.

Note: UGUCA plans FFTs with `FFTW_MEASURE`, so repeated runs differ at
round-off level (relative ~1e-12 after a few steps), which slightly shifts
event times (~1e-13 relative) between runs.

## Run

```
BP1-FD-cycle [-N 16384] [-d 25] [-T 1500] [-r 1e-6] [-o 1e-3] [-O 5e-4]
             [-f 0.35] [-m 0.1] [-s L] [-p 0.1] [-w prefix]
mpirun -n 16 ./BP1-FD-cycle -w bp1
```

Output (SEAS format): `<prefix>_fltst_dpXXX` (12 stations, 5 columns),
`<prefix>_slip.dat`, `<prefix>_stress.dat` (81 depths every 500 m),
plus `<prefix>_global.dat` (t, mode, step, log10 Vmax) and
`<prefix>_events.dat` (FD windows).
