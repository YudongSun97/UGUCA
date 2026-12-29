/**
 * @file   BP1-FD-cycle.cc
 *
 * @brief  SEAS benchmark BP1-FD over full earthquake cycles (1500 yr) with a
 *         hybrid quasi-dynamic / fully-dynamic solver:
 *
 *  - Quasi-dynamic (QD) phases: state y = (u_top, theta) is integrated with
 *    the adaptive explicit Runge-Kutta 2(3) pair of Bogacki & Shampine and
 *    the step-size control of FDRA (Segall/Bradley, private/ode.m Pair23):
 *    error = h * |F E| / scale (inf-norm), accept if error <= RelTol,
 *    reject -> h *= max(0.5, 0.8 (RelTol/err)^(1/3)) (then halve),
 *    accept -> h *= min(5, 0.8 (RelTol/err)^(1/3)).
 *    The slip rate is solved algebraically at every stage from
 *       tau0 + tau_static(u) - eta V = sigma a asinh(V/(2V0) exp(psi/a)),
 *    where tau_static is UGUCA's quasi-dynamic (steady-state) convolution.
 *  - Fully dynamic (FD) phases: UGUCA's spectral BIM with fixed time step
 *    (HalfSpaceAdaptive, SolverMethod::_dynamic). When entering FD the
 *    displacement history is filled with the current value (steady state).
 *  - Switch QD -> FD when max slip rate >= V_on, FD -> QD when < V_off.
 *
 *  Free surface by mirror symmetry: node i <-> N-1-i, the free surface lies
 *  between nodes N/2-1 and N/2, node depths are (j + 1/2) dx.
 *
 * Copyright (C) 2021 ETH Zurich (David S. Kammer)
 * Modified by Yudong Sun: hybrid QD (FDRA RK23) / FD earthquake-cycle driver.
 *
 * This file is part of uguca.
 *
 * uguca is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * uguca is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with uguca.  If not, see <https://www.gnu.org/licenses/>.
 */

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "material.hh"
#include "rate_and_state_law.hh"
#include "static_communicator_mpi.hh"
#include "uca_simple_mesh.hh"
#include "unimat_shear_interface.hh"

using namespace uguca;

static const double YEAR = 3.1536e7; // 365 days, as in the SEAS reference

/* -------------------------------------------------------------------------- */
// solve g(V) = S - eta V - A asinh(Z V) = 0 (g is strictly decreasing)
static double solveSlipRate(double S, double eta, double A, double Z,
                            double guess) {
  double lo, hi;
  if (S >= 0) {
    lo = 0.0;
    hi = S / eta;
  } else {
    lo = S / eta;
    hi = 0.0;
  }
  if (hi - lo == 0.0) return 0.0;
  double V = guess;
  if (!(V > lo && V < hi)) V = (S >= 0) ? std::min(1e-9, 0.5 * hi) : std::max(-1e-9, 0.5 * lo);
  for (int it = 0; it < 300; ++it) {
    double zv = Z * V;
    double g = S - eta * V - A * std::asinh(zv);
    double gp = -eta - A * Z / std::sqrt(1.0 + zv * zv);
    if (g > 0)
      lo = V;
    else
      hi = V;
    double Vn = V - g / gp;
    if (!(Vn > lo)) Vn = (lo == 0.0) ? 0.1 * V : 0.5 * (lo + V);
    if (!(Vn < hi)) Vn = (hi == 0.0) ? 0.1 * V : 0.5 * (V + hi);
    if (std::abs(Vn - V) <= 1e-13 * std::abs(Vn) || g == 0.0) return Vn;
    V = Vn;
  }
  throw std::runtime_error("solveSlipRate: not converged");
}

/* -------------------------------------------------------------------------- */
struct Sampler { // linear interpolation along the primary (fault) half
  std::vector<double> depth;
  std::vector<int> i0, i1;
  std::vector<double> w;
  void init(const std::vector<double> & z, int N, double dx) {
    depth = z;
    for (double zs : z) {
      double jf = zs / dx - 0.5;
      int j0 = (jf < 0) ? 0 : (int)std::floor(jf);
      double ww = (jf < 0) ? 0.0 : jf - j0;
      i0.push_back(N / 2 + j0);
      i1.push_back(N / 2 + std::min(j0 + 1, N / 2 - 1));
      w.push_back(ww);
    }
  }
  double operator()(const std::vector<double> & f, int k) const {
    return (1 - w[k]) * f[i0[k]] + w[k] * f[i1[k]];
  }
};

/* -------------------------------------------------------------------------- */
int main(int argc, char * argv[]) {

  StaticCommunicatorMPI * comm = StaticCommunicatorMPI::getInstance();
  int world_rank = comm->whoAmI();

  // ---------------------------------------------------------------------------
  // default parameters
  int N = 16384;           // number of nodes (mirrored domain)
  double dx = 25.0;        // node spacing (m)
  double tf_yr = 1500.0;   // simulated time (yr)
  double rel_tol = 1e-6;   // RK23 RelTol (FDRA 'tight')
  double V_on = 1e-3;      // QD -> FD switch (m/s)
  double V_off = 5e-4;     // FD -> QD switch (m/s)
  double tsf = 0.35;       // FD time step factor (dt = tsf dx / cs)
  double hmax_yr = 0.1;    // max QD step (yr)
  double slip_scale = -1;  // slip error scale (m), default Dc
  std::string out = "BP1-FD-cycle";

  int c;
  while ((c = getopt(argc, argv, "hN:d:T:r:o:O:f:m:s:w:")) != -1) {
    switch (c) {
      case 'N': N = atoi(optarg); break;
      case 'd': dx = atof(optarg); break;
      case 'T': tf_yr = atof(optarg); break;
      case 'r': rel_tol = atof(optarg); break;
      case 'o': V_on = atof(optarg); break;
      case 'O': V_off = atof(optarg); break;
      case 'f': tsf = atof(optarg); break;
      case 'm': hmax_yr = atof(optarg); break;
      case 's': slip_scale = atof(optarg); break;
      case 'w': out = optarg; break;
      default:
        if (world_rank == 0)
          fprintf(stderr,
                  "%s [-N nodes(%d)] [-d dx(%g)] [-T yr(%g)] [-r RelTol(%g)]\n"
                  "  [-o V_on(%g)] [-O V_off(%g)] [-f dt factor(%g)]\n"
                  "  [-m max QD step yr(%g)] [-s slip err scale m (Dc)] [-w out prefix]\n",
                  argv[0], N, dx, tf_yr, rel_tol, V_on, V_off, tsf, hmax_yr);
        return -1;
    }
  }

  // ---------------------------------------------------------------------------
  // BP1-FD problem parameters
  double Cp = 6000.0, Cs = 3464.0, rho = 2670.0;
  double a0 = 0.010, a_max = 0.025, b0 = 0.015, Dc = 0.008;
  double V0 = 1.0e-6, f0 = 0.6;
  double sigma_n = 50.0e6, V_init = 1.0e-9, V_p = 1.0e-9;
  double H = 15e3, h_tr = 3e3, Wf = 40e3;
  double tau0 = sigma_n * a_max *
                std::asinh(V_init / (2.0 * V0) *
                           std::exp((f0 + b0 * std::log(V0 / V_init)) / a_max));
  if (slip_scale <= 0) slip_scale = Dc;

  double mu = Cs * Cs * rho;
  double lambda = Cp * Cp * rho - 2.0 * mu;
  double nu = 0.5 * (lambda / (lambda + mu));
  double E = mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
  double eta = mu / (2.0 * Cs); // radiation damping for slip rate

  double length_x = N * dx;
  double tf = tf_yr * YEAR;
  double hmax = hmax_yr * YEAR;

  // ---------------------------------------------------------------------------
  SimpleMesh mesh(length_x, N);
  int root = mesh.getRoot();
  bool is_root = (world_rank == root);

  RateAndStateLaw law(mesh, a_max, b0, Dc, V0, f0, Dc / V_init,
                      RateAndStateLaw::EvolutionLaw::AgingLaw, false, 0.0, _z);
  Material mat(E, nu, rho);
  mat.readPrecomputedKernels();
  UnimatShearInterface interface(mesh, {_z}, mat, law, _adaptive);

  interface.getLoad().setAllValuesTo(tau0, _z);
  law.getConstantPressure().setAllValuesTo(sigma_n, _y);

  HalfSpace & top = interface.getTop();
  NodalField & u_top = top.getDisp();
  NodalField & v_top = top.getVelo();
  const NodalField & internal = top.getInternal();
  const NodalField & cohesion = interface.getCohesion();
  NodalField & theta_law = law.getTheta();
  NodalField & a_law = law.getA();
  NodalField & b_law = law.getB();
  v_top.setAllValuesTo(V_init / 2.0, _z);

  // nodal data live on root only (nn = 0 elsewhere)
  int nn = mesh.getNbLocalNodes();
  const TwoDVector & coords = mesh.getLocalCoords();
  double x_s = 0.5 * (N - 1) * dx; // free surface (mirror plane)
  std::vector<double> z(nn), a(nn), b(nn, b0);
  std::vector<char> fric(nn);
  std::vector<double> u(nn, 0.0), th(nn), V(nn, V_init), tau(nn, tau0);
  for (int i = 0; i < nn; ++i) {
    z[i] = std::abs(coords(i, _x) - x_s);
    fric[i] = z[i] < Wf;
    if (z[i] < H)
      a[i] = a0;
    else if (z[i] < H + h_tr)
      a[i] = a0 + (a_max - a0) * (z[i] - H) / h_tr;
    else
      a[i] = a_max;
    th[i] = Dc / V0 *
            std::exp(a[i] / b[i] * std::log(2.0 * V0 / V_init * std::sinh(tau0 / a[i] / sigma_n)) -
                     f0 / b[i]);
    a_law(i) = a[i];
    b_law(i) = b[i];
    theta_law(i) = th[i];
  }

  double dt_fd = tsf * interface.getStableTimeStep();
  interface.setTimeStep(dt_fd);
  interface.initPredictorCorrector(0);
  law.init();
  interface.init(true);

  if (world_rank == 0) {
    printf("BP1-FD-cycle: N=%d dx=%g m L=%g km (fault half %g km) tf=%g yr\n",
           N, dx, length_x / 1e3, length_x / 2e3, tf_yr);
    printf("  nu=%g mu=%g eta=%g tau0=%.6f MPa\n", nu, mu, eta, tau0 / 1e6);
    printf("  QD: RK23 (Bogacki-Shampine, FDRA control) RelTol=%g slip_scale=%g m hmax=%g yr\n",
           rel_tol, slip_scale, hmax_yr);
    printf("  FD: dt=%g s; switch QD->FD at Vmax>=%g, FD->QD at Vmax<%g\n",
           dt_fd, V_on, V_off);
    fflush(stdout);
  }

  // ---------------------------------------------------------------------------
  // output
  std::vector<double> st_depth = {0, 2.5e3, 5e3, 7.5e3, 10e3, 12.5e3, 15e3,
                                  17.5e3, 20e3, 25e3, 30e3, 35e3};
  std::vector<double> sd_depth;
  for (int k = 0; k <= 80; ++k) sd_depth.push_back(500.0 * k);
  Sampler st, sd;
  std::vector<FILE *> st_files;
  FILE *f_slip = nullptr, *f_stress = nullptr, *f_glob = nullptr, *f_ev = nullptr;
  char date[32];
  {
    std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof(date), "%Y/%m/%d", std::localtime(&now));
  }
  if (is_root) {
    st.init(st_depth, N, dx);
    sd.init(sd_depth, N, dx);
    for (double zs : st_depth) {
      char fn[512];
      snprintf(fn, sizeof(fn), "%s_fltst_dp%03d", out.c_str(), (int)std::round(zs / 100.0));
      FILE * f = fopen(fn, "w");
      fprintf(f,
              "# problem=SEAS Benchmark BP1-FD\n# code=uguca (cycle-dev: QD RK23 + FD hybrid)\n"
              "# modeler=Yudong Sun\n# date=%s\n# element size=%g m\n"
              "# location= on fault, %g km depth\n# RelTol=%g, FD dt=%g s, V_on=%g, V_off=%g\n"
              "# Column #1 = Time (s)\n# Column #2 = Slip (m)\n# Column #3 = Slip rate (log10 m/s)\n"
              "# Column #4 = Shear stress (MPa)\n# Column #5 = State (log10 s)\n#\n"
              "# The line below lists the names of the data fields\nt slip slip_rate shear_stress state\n"
              "# Here is the time-series data.\n",
              date, dx, zs / 1e3, rel_tol, dt_fd, V_on, V_off);
      st_files.push_back(f);
    }
    for (int s = 0; s < 2; ++s) {
      std::string fn = out + (s == 0 ? "_slip.dat" : "_stress.dat");
      FILE * f = fopen(fn.c_str(), "w");
      fprintf(f,
              "# problem=SEAS Benchmark BP1-FD\n# code=uguca (cycle-dev)\n# modeler=Yudong Sun\n"
              "# date=%s\n# element size=%g m\n# domain: mirrored, fault half %g km\n"
              "# Row #1 = Depth (m) with two zeros first\n# Column #1 = Time (s)\n"
              "# Column #2 = Max slip rate (log10 m/s)\n# Columns #3-83 = %s\n"
              "# The line below lists the names of the data fields\nz\nt max_slip_rate %s\n"
              "# Here are the data\n",
              date, dx, length_x / 2e3, s == 0 ? "Slip (m)" : "Shear stress (MPa)",
              s == 0 ? "slip" : "stress");
      fprintf(f, "%21.13e %14.6e", 0.0, 0.0);
      for (double zz : sd_depth) fprintf(f, " %14.6e", zz);
      fprintf(f, "\n");
      (s == 0 ? f_slip : f_stress) = f;
    }
    f_glob = fopen((out + "_global.dat").c_str(), "w");
    fprintf(f_glob, "# t(s) t(yr) mode(0=QD,1=FD) step_size(s) log10(Vmax) nsteps\n");
    f_ev = fopen((out + "_events.dat").c_str(), "w");
    fprintf(f_ev, "# FD windows: t_start(s) t_start(yr) t_end(s) duration(s) Vmax_peak\n");
  }

  // working arrays (root)
  std::vector<double> k1u(nn), k1t(nn), k2u(nn), k2t(nn), k3u(nn), k3t(nn), k4u(nn), k4t(nn);
  std::vector<double> yu(nn), yt(nn), unew(nn), tnew(nn), Vs(nn), Vnew(nn), taus(nn), taunew(nn);
  std::vector<double> slip(nn), logV(nn), tauMPa(nn), logth(nn);

  // QD right-hand side: (uu, tt) -> (du, dt), slip rate VV, shear stress TT
  auto evalQD = [&](const std::vector<double> & uu, const std::vector<double> & tt,
                    std::vector<double> & du, std::vector<double> & dth,
                    std::vector<double> & VV, std::vector<double> & TT,
                    const std::vector<double> & Vg) -> bool {
    for (int i = 0; i < nn; ++i) u_top(i, _z) = uu[i];
    top.computeInternal(false, false, _quasi_dynamic); // collective
    bool ok = true;
    for (int i = 0; i < nn; ++i) {
      double S = tau0 + internal(i, _z);
      if (!fric[i]) {
        VV[i] = V_p;
        du[i] = 0.5 * V_p;
        dth[i] = 0.0;
        TT[i] = S - eta * V_p;
        continue;
      }
      if (!(tt[i] > 0) || !std::isfinite(tt[i]) || !std::isfinite(S)) {
        ok = false;
        VV[i] = Vg[i];
        du[i] = dth[i] = 0.0;
        TT[i] = S;
        continue;
      }
      double Z = std::exp((f0 + b[i] * std::log(V0 * tt[i] / Dc)) / a[i]) / (2.0 * V0);
      double v = solveSlipRate(S, eta, sigma_n * a[i], Z, Vg[i]);
      VV[i] = v;
      du[i] = 0.5 * v;
      dth[i] = 1.0 - std::abs(v) * tt[i] / Dc;
      TT[i] = S - eta * v;
    }
    return ok;
  };

  // FD slip rate from the friction law, V = sinh(tau/(a sigma)) / Z(theta).
  // The half-space velocity v = cs/mu (load + internal - tau) suffers from
  // cancellation for locked nodes (|V| << 1e-12 m/s); inverting the friction
  // law with the cohesion tau computed by RateAndStateLaw is well conditioned.
  auto fdSlipRate = [&](int i) {
    if (!fric[i]) return V_p;
    double x = cohesion(i, _z) / (a[i] * sigma_n);
    double lnZ = (f0 + b[i] * std::log(V0 * theta_law(i) / Dc)) / a[i] - std::log(2.0 * V0);
    double ax = std::abs(x);
    double v = (ax > 20.0) ? std::exp(ax - std::log(2.0) - lnZ) : std::sinh(ax) / std::exp(lnZ);
    return std::copysign(v, x);
  };

  auto mirror = [&](std::vector<double> & f) {
    for (int i = N / 2; i < nn; ++i) f[N - 1 - i] = f[i];
  };

  auto vmaxOf = [&](const std::vector<double> & VV) {
    double vm = 0;
    for (int i = 0; i < nn; ++i)
      if (fric[i]) vm = std::max(vm, std::abs(VV[i]));
    comm->broadcast(&vm, 1, root);
    return vm;
  };

  // fill slip, logV, tauMPa, logth from the current mode's data (root)
  auto collect = [&](int mode) {
    for (int i = 0; i < nn; ++i) {
      double uu, vv, tt, th_i;
      if (mode == 0) {
        uu = u[i]; vv = V[i]; tt = tau[i]; th_i = th[i];
      } else {
        uu = u_top(i, _z); vv = fdSlipRate(i); tt = cohesion(i, _z); th_i = theta_law(i);
        if (!fric[i]) tt = tau0 + internal(i, _z) - eta * vv;
      }
      slip[i] = 2.0 * uu;
      logV[i] = std::log10(std::max(std::abs(vv), 1e-300));
      tauMPa[i] = tt / 1e6;
      logth[i] = std::log10(std::max(th_i, 1e-300));
    }
  };

  double t = 0.0;
  unsigned long long nsteps = 0, nrej = 0, nfd = 0;
  double t_st = -1e300, t_sd = -1e300;
  double vmax_now = V_init;
  auto writeStations = [&](int mode, double hstep) {
    if (!is_root) return;
    for (size_t k = 0; k < st_files.size(); ++k)
      fprintf(st_files[k], "%21.13e %14.6e %14.6e %14.6e %14.6e\n", t, st(slip, k), st(logV, k),
              st(tauMPa, k), st(logth, k));
    fprintf(f_glob, "%21.13e %14.6e %d %14.6e %14.6e %llu\n", t, t / YEAR, mode, hstep,
            std::log10(vmax_now), nsteps);
  };
  auto writeSD = [&]() {
    if (!is_root) return;
    for (int s = 0; s < 2; ++s) {
      FILE * f = (s == 0) ? f_slip : f_stress;
      const std::vector<double> & fld = (s == 0) ? slip : tauMPa;
      fprintf(f, "%21.13e %14.6e", t, std::log10(vmax_now));
      for (size_t k = 0; k < sd_depth.size(); ++k) fprintf(f, " %14.6e", sd(fld, k));
      fprintf(f, "\n");
    }
  };
  auto flushAll = [&]() {
    if (!is_root) return;
    for (FILE * f : st_files) fflush(f);
    fflush(f_slip); fflush(f_stress); fflush(f_glob); fflush(f_ev);
  };

  // ---------------------------------------------------------------------------
  // time integration
  auto wall0 = std::chrono::steady_clock::now();
  auto wall = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  };

  int mode = 0; // 0 = QD, 1 = FD
  double h = 1.0;
  evalQD(u, th, k1u, k1t, V, tau, V);
  vmax_now = vmaxOf(V);
  collect(0);
  writeStations(0, 0.0);
  writeSD();
  t_st = t_sd = 0.0;

  double t_fd_start = 0, vpeak = 0;
  int n_fd_st = std::max(1, (int)std::round(0.1 / dt_fd));
  int n_fd_sd = std::max(1, (int)std::round(1.0 / dt_fd));
  unsigned long long fd_count = 0;
  int n_events = 0;
  const double pw = 1.0 / 3.0;

  while (t < tf) {
    if (mode == 0) {
      // ------------------------------------------------ QD: one RK23 step
      bool nofailed = true;
      double err = 0;
      for (;;) {
        double hmin = 16.0 * std::numeric_limits<double>::epsilon() * std::max(t, 1.0);
        if (t + h > tf) h = tf - t;
        bool ok = true;
        for (int i = 0; i < nn; ++i) {
          yu[i] = u[i] + 0.5 * h * k1u[i];
          yt[i] = th[i] + 0.5 * h * k1t[i];
        }
        ok &= evalQD(yu, yt, k2u, k2t, Vs, taus, V);
        for (int i = 0; i < nn; ++i) {
          yu[i] = u[i] + 0.75 * h * k2u[i];
          yt[i] = th[i] + 0.75 * h * k2t[i];
        }
        ok &= evalQD(yu, yt, k3u, k3t, Vs, taus, V);
        for (int i = 0; i < nn; ++i) {
          unew[i] = u[i] + h * (2.0 / 9.0 * k1u[i] + 1.0 / 3.0 * k2u[i] + 4.0 / 9.0 * k3u[i]);
          tnew[i] = th[i] + h * (2.0 / 9.0 * k1t[i] + 1.0 / 3.0 * k2t[i] + 4.0 / 9.0 * k3t[i]);
        }
        ok &= evalQD(unew, tnew, k4u, k4t, Vnew, taunew, V);
        // FDRA error estimate: h * |F E| / scale, E = [-5/72 1/12 1/9 -1/8]
        err = 0;
        for (int i = 0; i < nn; ++i) {
          if (!fric[i]) continue;
          double eu = h * (-5.0 / 72.0 * k1u[i] + 1.0 / 12.0 * k2u[i] + 1.0 / 9.0 * k3u[i] -
                           1.0 / 8.0 * k4u[i]);
          double et = h * (-5.0 / 72.0 * k1t[i] + 1.0 / 12.0 * k2t[i] + 1.0 / 9.0 * k3t[i] -
                           1.0 / 8.0 * k4t[i]);
          double e = std::max(std::abs(eu) / slip_scale,
                              std::abs(et) / std::max(std::abs(th[i]), std::abs(tnew[i])));
          if (!std::isfinite(e)) ok = false;
          err = std::max(err, e);
        }
        if (!ok) err = std::numeric_limits<double>::infinity();
        comm->broadcast(&err, 1, root);
        if (err > rel_tol) {
          ++nrej;
          if (h <= hmin) throw std::runtime_error("RK23: step size underflow");
          if (nofailed) {
            nofailed = false;
            h = std::max(hmin, h * std::max(0.5, 0.8 * std::pow(rel_tol / err, pw)));
          } else {
            h = std::max(hmin, 0.5 * h);
          }
          continue;
        }
        break;
      }
      // accept
      double h_used = h;
      t += h;
      ++nsteps;
      std::swap(u, unew);
      std::swap(th, tnew);
      std::swap(k1u, k4u);
      std::swap(k1t, k4t);
      std::swap(V, Vnew);
      std::swap(tau, taunew);
      if (is_root) {
        mirror(u); mirror(th); mirror(k1u); mirror(k1t); mirror(V); mirror(tau);
      }
      if (nofailed) {
        double fac = (err > 0) ? 0.8 * std::pow(rel_tol / err, pw) : 5.0;
        h = std::min(5.0, fac) * h;
      }
      h = std::min(h, hmax);
      vmax_now = vmaxOf(V);

      bool to_fd = vmax_now >= V_on;
      double st_int = std::min(0.1 * YEAR, 0.5 * Dc / vmax_now);
      if (t - t_st >= st_int || to_fd || t >= tf) {
        collect(0);
        writeStations(0, h_used);
        t_st = t;
        if (t - t_sd >= 5.0 * YEAR || to_fd || t >= tf) {
          writeSD();
          t_sd = t;
        }
      }
      if (world_rank == 0 && nsteps % 2000 == 0) {
        printf("QD t=%12.6f yr h=%10.3e s Vmax=%9.3e steps=%llu rej=%llu fd=%llu wall=%.0fs\n",
               t / YEAR, h_used, vmax_now, nsteps, nrej, nfd, wall());
        fflush(stdout);
        flushAll();
      }
      if (to_fd) {
        // hand over QD state to UGUCA
        for (int i = 0; i < nn; ++i) {
          u_top(i, _z) = u[i];
          v_top(i, _z) = 0.5 * V[i];
          theta_law(i) = th[i];
        }
        mode = 1;
        t_fd_start = t;
        vpeak = vmax_now;
        fd_count = 0;
        ++n_events;
        if (world_rank == 0) {
          printf(">>> event %d: QD->FD at t=%.6f yr (%.6e s), Vmax=%.3e, wall=%.0fs\n", n_events,
                 t / YEAR, t, vmax_now, wall());
          fflush(stdout);
        }
      }
    } else {
      // ------------------------------------------------ FD: one UGUCA step
      if (is_root) {
        for (int i = N / 2; i < nn; ++i) {
          if (!fric[i]) v_top(i, _z) = 0.5 * V_p;
          u_top(N - 1 - i, _z) = u_top(i, _z);
          v_top(N - 1 - i, _z) = v_top(i, _z);
        }
      }
      interface.advanceTimeStep(_dynamic);
      t += dt_fd;
      ++nsteps;
      ++nfd;
      ++fd_count;
      double vm = 0;
      for (int i = 0; i < nn; ++i)
        if (fric[i]) vm = std::max(vm, std::abs(fdSlipRate(i)));
      comm->broadcast(&vm, 1, root);
      if (!std::isfinite(vm)) throw std::runtime_error("FD: non-finite slip rate");
      vmax_now = vm;
      vpeak = std::max(vpeak, vm);
      bool to_qd = vmax_now < V_off;

      if (fd_count % n_fd_st == 0 || to_qd || t >= tf) {
        collect(1);
        writeStations(1, dt_fd);
        t_st = t;
        if (fd_count % n_fd_sd == 0 || to_qd || t >= tf) {
          writeSD();
          t_sd = t;
        }
      }
      if (world_rank == 0 && fd_count % 20000 == 0) {
        printf("FD t=%.6f yr (+%.3f s) Vmax=%9.3e wall=%.0fs\n", t / YEAR, t - t_fd_start,
               vmax_now, wall());
        fflush(stdout);
      }
      if (to_qd) {
        for (int i = 0; i < nn; ++i) {
          u[i] = u_top(i, _z);
          th[i] = theta_law(i);
          V[i] = fdSlipRate(i); // initial guess for the QD solve
        }
        evalQD(u, th, k1u, k1t, V, tau, V);
        vmax_now = vmaxOf(V);
        mode = 0;
        h = dt_fd;
        if (is_root)
          fprintf(f_ev, "%21.13e %14.6e %21.13e %14.6e %14.6e\n", t_fd_start, t_fd_start / YEAR, t,
                  t - t_fd_start, vpeak);
        if (world_rank == 0) {
          printf("<<< event %d: FD->QD at t=%.6f yr, FD duration %.3f s (%llu steps), "
                 "peak V=%.3e, Vmax(QD)=%.3e, wall=%.0fs\n",
                 n_events, t / YEAR, t - t_fd_start, fd_count, vpeak, vmax_now, wall());
          fflush(stdout);
        }
        flushAll();
      }
    }
  }

  if (is_root) {
    for (FILE * f : st_files) fclose(f);
    fclose(f_slip); fclose(f_stress); fclose(f_glob); fclose(f_ev);
  }
  if (world_rank == 0)
    printf("done: t=%.6f yr, steps=%llu (FD %llu), rejected=%llu, events=%d, wall=%.0fs\n",
           t / YEAR, nsteps, nfd, nrej, n_events, wall());

  StaticCommunicatorMPI::getInstance()->finalize();
  return 0;
}
