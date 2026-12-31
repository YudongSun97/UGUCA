/**
 * @file   BP7-FD-cycle.cc
 *
 * @brief  SEAS benchmark BP7-FD-A/S (3D whole space, circular VW asperity,
 *         two-component slip) with the hybrid quasi-dynamic (FDRA RK23) /
 *         fully dynamic solver EarthquakeCycleSolver.
 *
 *  Coordinates: benchmark (x1, x2, x3) = uguca (y, x, z); the fault plane is
 *  periodic with period L = N dx in x2 and x3, centred on (0, 0). Rate-and-
 *  state friction (vectorial, regularized) for |x2| <= lf and |x3| <= Wf,
 *  slip rate (Vp, 0) imposed outside. Nucleation: shear traction perturbation
 *  in x2 around (-50 m, -50 m) during 0 < t < T (time-dependent load).
 *
 *  Output (SEAS BP7 format): on-fault stations, global.dat, catalog.dat,
 *  slip/stress profiles (8 files), rupture.dat (first event). Off-fault
 *  stations are not available (boundary integral method, no volume field).
 *
 *  FD time stepping (-c, see EarthquakeCycleSolver::setFDScheme):
 *    0 forward Euler, 1 predictor-corrector without stress update (first
 *    order), 2 predictor-corrector with predicted stress (second order),
 *    3 uguca Interface predictor-corrector (first order; imposed nodes are
 *    not held at Vp in its predictor; kept for comparison).
 *
 * Copyright (C) 2021 ETH Zurich (David S. Kammer)
 * Modified by Yudong Sun: BP7-FD earthquake-cycle driver.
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
#include <stdexcept>
#include <string>
#include <vector>

#include "earthquake_cycle_solver.hh"
#include "preint_kernel.hh"
#include "half_space_dynamic.hh"
#include "material.hh"
#include "rate_and_state_law.hh"
#include "static_communicator_mpi.hh"
#include "uca_simple_mesh.hh"
#include "unimat_shear_interface.hh"

using namespace uguca;
using Mode = EarthquakeCycleSolver::Mode;

static const double YEAR = 3.1536e7; // 365 days
static const double DAY = 86400.0;

/* -------------------------------------------------------------------------- */
int main(int argc, char * argv[]) {

  int world_rank = StaticCommunicatorMPI::getInstance()->whoAmI();

  // ---------------------------------------------------------------------------
  // default parameters
  int N = 256;            // nodes per direction (periodic fault plane)
  double dx = 10.0;       // node spacing (m)
  double tf_yr = 10.0;    // simulated time (yr)
  double rel_tol = 1e-6;  // RK23 RelTol
  double V_on = 1e-3;     // QD -> FD switch (m/s)
  double V_off = 5e-4;    // FD -> QD switch (m/s)
  double tsf = 0.3;       // FD time step factor (dt = tsf dx / cs, <= 0.35 in 3D)
  double hmax_day = 7.0;  // max QD step (day)
  int version = 1;        // 1: Drs = 0.50 mm, 2: Drs = 0.53 mm
  bool slip_law = false;  // BP7-FD-S
  // FD scheme (see header). Event 1 at f=0.3 (N=128, dx=10): peak slip rate
  // 0.703 (0), 0.717 (1), 0.752 m/s (2); 2 is within 0.4% of its dt -> 0
  // limit and costs ~2x per FD step. bwang: 0.750 m/s.
  int fd_scheme = 2;
  double tsf_max = -1.0;   // override of uguca's 0.35 limit on -f (testing)
  double fd_out = 0.01;   // FD station / global output interval (s)
  double fd_prof = 0.05;  // FD profile output interval (s)
  std::string out = "BP7-FD";

  int c;
  while ((c = getopt(argc, argv, "hN:d:T:r:o:O:f:F:m:v:Sc:p:P:w:")) != -1) {
    switch (c) {
      case 'N': N = atoi(optarg); break;
      case 'd': dx = atof(optarg); break;
      case 'T': tf_yr = atof(optarg); break;
      case 'r': rel_tol = atof(optarg); break;
      case 'o': V_on = atof(optarg); break;
      case 'O': V_off = atof(optarg); break;
      case 'f': tsf = atof(optarg); break;
      case 'F': tsf_max = atof(optarg); break;
      case 'm': hmax_day = atof(optarg); break;
      case 'v': version = atoi(optarg); break;
      case 'S': slip_law = true; break;
      case 'c': fd_scheme = atoi(optarg); break;
      case 'p': fd_out = atof(optarg); break;
      case 'P': fd_prof = atof(optarg); break;
      case 'w': out = optarg; break;
      default:
        if (world_rank == 0)
          fprintf(stderr,
                  "%s [-N nodes/dir(%d)] [-d dx(%g)] [-T yr(%g)] [-r RelTol(%g)]\n"
                  "  [-o V_on(%g)] [-O V_off(%g)] [-f dt factor(%g)] [-F max dt factor] [-m max QD step day(%g)]\n"
                  "  [-v version 1|2 (%d)] [-S slip law] [-c FD scheme 0-3 (%d)] [-p FD station output s(%g)]\n"
                  "  [-P FD profile output s(%g)] [-w out prefix]\n",
                  argv[0], N, dx, tf_yr, rel_tol, V_on, V_off, tsf, hmax_day, version, fd_scheme, fd_out,
                  fd_prof);
        return -1;
    }
  }
  if (N % 2) throw std::runtime_error("N must be even");

  // ---------------------------------------------------------------------------
  // BP7 parameters (Table 1)
  double rho = 2670.0, Cs = 3464.0, nu = 0.25;
  double a0 = 0.004, a_max = 0.016, b0 = 0.01, sigma_n = 25e6;
  double Drs = (version == 2) ? 0.53e-3 : 0.50e-3;
  double V_p = 1e-9, V_init = 1e-9, V_zero = 1e-20, V0 = 1e-6, f0 = 0.6;
  double R_vw = 200.0, Wf = 400.0, lf = 400.0;
  double dtau0 = 1.75e6, R_nuc = 150.0, T_nuc = 1.0, y2 = -50.0, y3 = -50.0;

  double mu = Cs * Cs * rho;
  double E = 2.0 * mu * (1.0 + nu);
  double L = N * dx;
  double tf = tf_yr * YEAR;
  double Vnorm = std::sqrt(V_init * V_init + V_zero * V_zero);
  std::string problem = std::string("BP7-FD-") + (slip_law ? "S" : "A");

  // ---------------------------------------------------------------------------
  SimpleMesh mesh(L, N, L, N);
  bool is_root = (world_rank == mesh.getRoot());

  auto evol = slip_law ? RateAndStateLaw::EvolutionLaw::SlipLaw
                       : RateAndStateLaw::EvolutionLaw::AgingLaw;
  RateAndStateLaw law(mesh, a_max, b0, Drs, V0, f0, Drs / V_init, evol, fd_scheme > 0, 0.0, _x);
  law.setVectorialShear(true);
  Material mat(E, nu, rho);
  mat.readPrecomputedKernels();
  UnimatShearInterface interface(mesh, {_x, _y, _z}, mat, law, _adaptive);

  law.getConstantPressure().setAllValuesTo(sigma_n, _y);
  interface.getLoad().setAllValuesTo(0.0, _y);
  interface.getTop().getVelo().setAllValuesTo(V_init / 2.0, _x);
  interface.getTop().getVelo().setAllValuesTo(V_zero / 2.0, _z);

  // geometry (nodal data on root only)
  int nn = mesh.getNbLocalNodes();
  const TwoDVector & coords = mesh.getLocalCoords();
  std::vector<double> X2(nn), X3(nn);
  std::vector<char> frictional(nn);
  std::vector<double> tau0(nn);
  NodalField & load = interface.getLoad();
  for (int i = 0; i < nn; ++i) {
    X2[i] = coords(i, _x) - 0.5 * L;
    X3[i] = coords(i, _z) - 0.5 * L;
    double r = std::sqrt(X2[i] * X2[i] + X3[i] * X3[i]);
    frictional[i] = (std::abs(X2[i]) <= lf + 1e-6 && std::abs(X3[i]) <= Wf + 1e-6);
    double a = (r <= R_vw + 1e-6) ? a0 : a_max;
    law.getA()(i) = a;
    // eq. (28): steady-state stress at V_init (no radiation damping term)
    tau0[i] = sigma_n * a *
              std::asinh(Vnorm / (2.0 * V0) * std::exp((f0 + b0 * std::log(V0 / Vnorm)) / a));
    load(i, _x) = tau0[i] * V_init / Vnorm;
    load(i, _z) = tau0[i] * V_zero / Vnorm;
  }
  auto node = [&](double x2, double x3) {
    int i = (int)std::lround((x2 + 0.5 * L) / dx);
    int j = (int)std::lround((x3 + 0.5 * L) / dx);
    int k = i * N + j;
    if (std::abs(X2[k] - x2) > 1e-6 || std::abs(X3[k] - x3) > 1e-6)
      throw std::runtime_error("station not on a node");
    return k;
  };

  // nucleation perturbation (eqs. 29-32)
  std::vector<int> nuc_nodes;
  std::vector<double> nuc_G1;
  for (int i = 0; i < nn; ++i) {
    double r = std::sqrt((X2[i] - y2) * (X2[i] - y2) + (X3[i] - y3) * (X3[i] - y3));
    if (r < R_nuc) {
      nuc_nodes.push_back(i);
      nuc_G1.push_back(std::exp(r * r / (r * r - R_nuc * R_nuc)));
    }
  }
  auto G2 = [&](double t) {
    if (t <= 0.0) return 0.0;
    if (t >= T_nuc) return 1.0;
    return std::exp((t - T_nuc) * (t - T_nuc) / (t * (t - 2.0 * T_nuc)));
  };
  auto loadFunction = [&](double t) {
    double g = G2(t);
    for (size_t k = 0; k < nuc_nodes.size(); ++k) {
      int i = nuc_nodes[k];
      load(i, _x) = tau0[i] * V_init / Vnorm + dtau0 * nuc_G1[k] * g;
    }
  };

  if (tsf_max > 0.0) HalfSpaceDynamic::setMaxTimeStepFactor(tsf_max);
  double dt_fd = tsf * interface.getStableTimeStep();
  interface.setTimeStep(dt_fd);
  if (fd_scheme < 0 || fd_scheme > 3) {
    if (world_rank == 0) fprintf(stderr, "-c must be 0, 1, 2 or 3\n");
    return -1;
  }
  interface.initPredictorCorrector(fd_scheme > 0 ? 1 : 0);
  PreintKernel::setLinearHistory(fd_scheme == 2);
  law.init();
  interface.init(true);

  // initial state (eq. 24), set after interface.init() (which advances theta)
  law.getTheta().setAllValuesTo(Drs / V_init);

  // ---------------------------------------------------------------------------
  // earthquake-cycle solver
  EarthquakeCycleSolver solver(mesh, interface, law);
  solver.setRelTol(rel_tol);
  solver.setSwitchThresholds(V_on, V_off);
  solver.setMaxQDTimeStep(hmax_day * DAY);
  solver.setInitialQDTimeStep(1e-3);
  for (int i = 0; i < nn; ++i)
    if (!frictional[i]) solver.imposeSlipRate(i, V_p, 0.0);
  solver.setLoadFunction(loadFunction);
  solver.setFDScheme(fd_scheme == 3 ? 0 : fd_scheme);
  solver.init(0.0);

  if (world_rank == 0) {
    printf("%s (version %d, Drs=%g mm): N=%d^2 dx=%g m L=%g m (periodic) tf=%g yr\n",
           problem.c_str(), version, Drs * 1e3, N, dx, L, tf_yr);
    printf("  mu=%g GPa nu=%g tau0(VW)=%.6f MPa tau0(VS)=%.6f MPa, nucleation nodes=%zu\n",
           mu / 1e9, nu, sigma_n * a0 * std::asinh(Vnorm / (2 * V0) * std::exp((f0 + b0 * std::log(V0 / Vnorm)) / a0)) / 1e6,
           sigma_n * a_max * std::asinh(Vnorm / (2 * V0) * std::exp((f0 + b0 * std::log(V0 / Vnorm)) / a_max)) / 1e6,
           nuc_nodes.size());
    printf("  QD: RK23 (FDRA control) RelTol=%g hmax=%g day\n", rel_tol, hmax_day);
    printf("  FD: dt=%g s, scheme=%d; QD->FD at Vmax>=%g, FD->QD at Vmax<%g; output every %g s (profiles %g s)\n",
           dt_fd, fd_scheme, V_on, V_off, fd_out, fd_prof);
    fflush(stdout);
  }

  // ---------------------------------------------------------------------------
  // output setup
  char date[32];
  {
    std::time_t now = std::time(nullptr);
    std::strftime(date, sizeof(date), "%Y/%m/%d", std::localtime(&now));
  }
  auto header = [&](FILE * f) {
    fprintf(f,
            "# problem=SEAS Benchmark %s (version %d, Drs = %g mm)\n"
            "# code=uguca (cycle-dev: hybrid QD RK23 / FD spectral BIM)\n"
            "# modeler=Yudong Sun\n# date=%s\n# element size=%g m\n"
            "# computational domain: periodic fault plane %g m x %g m (whole space)\n"
            "# RelTol=%g, FD dt=%g s, V_on=%g m/s, V_off=%g m/s\n",
            problem.c_str(), version, Drs * 1e3, date, dx, L, L, rel_tol, dt_fd, V_on, V_off);
  };

  // on-fault stations
  struct St { double x2, x3; int k = 0; FILE * f = nullptr; };
  std::vector<St> st = {{0, 0}, {-100, 0}, {0, 100}, {100, 0}, {0, -100}, {-100, -100},
                        {-100, 100}, {100, -100}, {100, 100}, {-300, 0}, {0, 300},
                        {300, 0}, {0, -300}};
  // profiles
  std::vector<int> prof_strike, prof_depth;
  std::vector<double> prof_x;
  for (int k = 0; k <= 80; ++k) prof_x.push_back(-400.0 + 10.0 * k);
  // regions for global.dat
  std::vector<int> regA, regVW;
  // rupture.dat region
  std::vector<int> regR;
  std::vector<FILE *> prof_files(8, nullptr);
  FILE *f_glob = nullptr, *f_cat = nullptr, *f_log = nullptr;
  const char * prof_names[8] = {"slip_2_depth", "slip_2_strike", "stress_2_depth",
                                "stress_2_strike", "slip_3_depth", "slip_3_strike",
                                "stress_3_depth", "stress_3_strike"};
  if (is_root) {
    for (auto & s : st) {
      s.k = node(s.x2, s.x3);
      char fn[512];
      snprintf(fn, sizeof(fn), "%s_fltst_strk%+04ddp%+04d", out.c_str(), (int)s.x2, (int)s.x3);
      s.f = fopen(fn, "w");
      header(s.f);
      fprintf(s.f,
              "# location= on fault, x2 = %g m, x3 = %g m\n"
              "# Column #1 = Time (s)\n# Column #2 = Slip 2 (m)\n# Column #3 = Slip 3 (m)\n"
              "# Column #4 = Slip rate 2 (log10 m/s)\n# Column #5 = Slip rate 3 (log10 m/s)\n"
              "# Column #6 = Shear stress 2 (MPa)\n# Column #7 = Shear stress 3 (MPa)\n"
              "# Column #8 = State (log10 s)\n"
              "# The line below lists the names of the data fields\n"
              "t slip_2 slip_3 slip_rate_2 slip_rate_3 shear_stress_2 shear_stress_3 state\n"
              "# Here is the time-series data.\n",
              s.x2, s.x3);
    }
    for (double x : prof_x) {
      prof_strike.push_back(node(x, 0.0));
      prof_depth.push_back(node(0.0, x));
    }
    for (int i = 0; i < nn; ++i) {
      double r = std::sqrt(X2[i] * X2[i] + X3[i] * X3[i]);
      if (r <= 1.5 * R_vw + 1e-6) regA.push_back(i);
      if (r <= R_vw + 1e-6) regVW.push_back(i);
      if (std::abs(X2[i]) <= lf + 1e-6 && std::abs(X3[i]) <= Wf + 1e-6) regR.push_back(i);
    }
    for (int p = 0; p < 8; ++p) {
      std::string pn = prof_names[p];
      bool depth = pn.find("depth") != std::string::npos;
      bool stress = pn.find("stress") != std::string::npos;
      std::string comp = pn.substr(0, pn.find('_', pn.find('_') + 1)); // slip_2 / stress_3
      FILE * f = fopen((out + "_" + pn + ".dat").c_str(), "w");
      header(f);
      fprintf(f,
              "# Row #1 = %s (m) with two zeros first\n# Column #1 = Time (s)\n"
              "# Column #2 = Max slip rate (log10 m/s)\n# Columns #3-83 = %s %s (%s)\n"
              "# The line below lists the names of the data fields\n%s\nt\nmax_slip_rate\n%s\n"
              "# Here are the data\n",
              depth ? "Depth x3" : "Strike x2", stress ? "Shear stress" : "Slip",
              comp.substr(comp.size() - 1).c_str(), stress ? "MPa" : "m", depth ? "x3" : "x2",
              comp.c_str());
      fprintf(f, "%21.13e %14.6e", 0.0, 0.0);
      for (double x : prof_x) fprintf(f, " %14.6e", x);
      fprintf(f, "\n");
      prof_files[p] = f;
    }
    f_glob = fopen((out + "_global.dat").c_str(), "w");
    header(f_glob);
    fprintf(f_glob,
            "# location= 1.5 times VW patch radius\n# Column #1 = Time (s)\n"
            "# Column #2 = Max slip rate (log10 m/s)\n# Column #3 = Moment rate (N-m/s)\n"
            "# Column #4 = Moment rate of VW patch (N-m/s)\n"
            "# The line below lists the names of the data fields\n"
            "t max_slip_rate moment_rate moment_rate_vw\n# Here is the time-series data.\n");
    f_cat = fopen((out + "_catalog.dat").c_str(), "w");
    header(f_cat);
    fprintf(f_cat,
            "# Column #1 = Event number\n# Column #2 = Event start time (s)\n"
            "# Column #3 = Event end time (s)\n# Column #4 = Rupture area (m^2)\n"
            "# Column #5 = Stress avg at start time (MPa)\n# Column #6 = Stress avg at end time (MPa)\n"
            "# Column #7 = Avg slip in rupture area (m)\n"
            "# The line below lists the names of the data fields\n"
            "event_no t_start t_end rup_area avg_stress_start avg_stress_end avg_slip\n"
            "# Here are the data\n");
    f_log = fopen((out + "_steps.dat").c_str(), "w");
    fprintf(f_log, "# t(s) mode(0=QD,1=FD) step(s) log10(Vmax fault) nsteps\n");
  }

  // ---------------------------------------------------------------------------
  // output functions
  auto lg = [](double v) { return std::log10(std::max(std::abs(v), 1e-300)); };
  auto writeStations = [&](int mode) {
    if (!is_root) return;
    const std::vector<double> & s = solver.getSlip();
    const std::vector<double> & V = solver.getSlipRate();
    const std::vector<double> & T = solver.getShearStress();
    const std::vector<double> & th = solver.getTheta();
    const std::vector<double> & Vn = solver.getSlipRateNorm();
    double t = solver.getTime();
    for (auto & x : st) {
      int k = x.k;
      fprintf(x.f, "%21.13e %14.6e %14.6e %14.6e %14.6e %14.6e %14.6e %14.6e\n", t, s[2 * k],
              s[2 * k + 1], lg(V[2 * k]), lg(V[2 * k + 1]), T[2 * k] / 1e6, T[2 * k + 1] / 1e6,
              lg(th[k]));
    }
    double vA = 0, mA = 0, mVW = 0, dA = dx * dx;
    for (int i : regA) { vA = std::max(vA, Vn[i]); mA += mu * Vn[i] * dA; }
    for (int i : regVW) mVW += mu * Vn[i] * dA;
    fprintf(f_glob, "%21.13e %14.6e %14.6e %14.6e\n", t, lg(vA), mA, mVW);
    fprintf(f_log, "%21.13e %d %14.6e %14.6e %llu\n", t, mode, solver.getLastTimeStep(),
            lg(solver.getMaxSlipRate()), solver.getNbSteps());
  };
  auto writeProfiles = [&]() {
    if (!is_root) return;
    const std::vector<double> & s = solver.getSlip();
    const std::vector<double> & T = solver.getShearStress();
    for (int p = 0; p < 8; ++p) {
      std::string pn = prof_names[p];
      bool depth = pn.find("depth") != std::string::npos;
      bool stress = pn.find("stress") != std::string::npos;
      int comp = (pn.find("_3_") != std::string::npos) ? 1 : 0;
      const std::vector<int> & idx = depth ? prof_depth : prof_strike;
      FILE * f = prof_files[p];
      fprintf(f, "%21.13e %14.6e", solver.getTime(), lg(solver.getMaxSlipRate()));
      for (int k : idx) fprintf(f, " %14.6e", stress ? T[2 * k + comp] / 1e6 : s[2 * k + comp]);
      fprintf(f, "\n");
    }
  };
  auto flushAll = [&]() {
    if (!is_root) return;
    for (auto & x : st) fflush(x.f);
    for (FILE * f : prof_files) fflush(f);
    fflush(f_glob); fflush(f_cat); fflush(f_log);
  };

  // ---------------------------------------------------------------------------
  // event catalog (Vmax over the fault >= 1e-3 m/s; end after 10 s below)
  const double V_ev = 1e-3, t_quiet = 10.0;
  bool in_event = false, ending = false;
  int n_events = 0;
  double ev_t0 = 0, ev_t1 = 0;
  std::vector<char> ruptured(nn, 0);
  std::vector<double> s_start, T_start, s_end, T_end;
  std::vector<double> t_rup(nn, 1e9), Vn_prev(nn, 0.0);
  double t_prev = 0.0;
  bool rupture_written = false;
  auto snapshot = [&](std::vector<double> & s_, std::vector<double> & T_) {
    s_ = solver.getSlip();
    T_ = solver.getShearStress();
  };
  auto writeRupture = [&]() {
    if (!is_root || rupture_written) return;
    FILE * f = fopen((out + "_rupture.dat").c_str(), "w");
    header(f);
    fprintf(f,
            "# Column #1 = x2 (m)\n# Column #2 = x3 (m)\n# Column #3 = time (s)\n"
            "# first event; rupture time = first time |V| > 1 mm/s (log-linear interpolation\n"
            "# between solver steps), 1e9 if never\n"
            "# The line below lists the names of the data fields\nx2 x3 t\n# Here are the data\n");
    for (int i : regR) fprintf(f, "%21.13e %21.13e %21.13e\n", X2[i], X3[i], t_rup[i]);
    fclose(f);
    rupture_written = true;
  };
  auto finishEvent = [&]() {
    if (!is_root) return;
    double area = 0, ss[2] = {0, 0}, t0s[2] = {0, 0}, t1s[2] = {0, 0}, dA = dx * dx;
    for (int i = 0; i < nn; ++i) {
      if (!ruptured[i]) continue;
      area += dA;
      for (int c2 = 0; c2 < 2; ++c2) {
        ss[c2] += (s_end[2 * i + c2] - s_start[2 * i + c2]) * dA;
        t0s[c2] += T_start[2 * i + c2] * dA;
        t1s[c2] += T_end[2 * i + c2] * dA;
      }
    }
    double r0 = area > 0 ? std::hypot(t0s[0], t0s[1]) / area : 0;
    double r1 = area > 0 ? std::hypot(t1s[0], t1s[1]) / area : 0;
    double sa = area > 0 ? std::hypot(ss[0], ss[1]) / area : 0;
    fprintf(f_cat, "%d %21.13e %21.13e %14.6e %14.6e %14.6e %14.6e\n", n_events, ev_t0, ev_t1,
            area, r0 / 1e6, r1 / 1e6, sa);
    fflush(f_cat);
  };
  auto trackEvent = [&]() {
    double t = solver.getTime();
    double vmax = solver.getMaxSlipRate();
    const std::vector<double> & Vn = solver.getSlipRateNorm();
    if (!in_event && vmax >= V_ev) {
      in_event = true;
      ending = false;
      ++n_events;
      ev_t0 = t;
      if (is_root) {
        std::fill(ruptured.begin(), ruptured.end(), 0);
        snapshot(s_start, T_start);
      }
      if (world_rank == 0) {
        printf(">>> event %d starts at t=%.6e s (%.6f yr)\n", n_events, t, t / YEAR);
        fflush(stdout);
      }
    }
    if (in_event) {
      if (is_root) {
        for (int i = 0; i < nn; ++i) {
          if (!frictional[i] || Vn[i] < V_ev) continue;
          ruptured[i] = 1;
          if (n_events == 1 && t_rup[i] >= 1e9) {
            double lv0 = std::log(std::max(Vn_prev[i], 1e-300)), lv1 = std::log(Vn[i]);
            double w = (lv1 > lv0) ? (std::log(V_ev) - lv0) / (lv1 - lv0) : 1.0;
            w = std::min(1.0, std::max(0.0, w));
            t_rup[i] = t_prev + w * (t - t_prev);
          }
        }
      }
      if (vmax < V_ev) {
        if (!ending) {
          ending = true;
          ev_t1 = t;
          if (is_root) snapshot(s_end, T_end);
        } else if (t - ev_t1 >= t_quiet) {
          in_event = false;
          ending = false;
          finishEvent();
          if (n_events == 1) writeRupture();
          if (world_rank == 0) {
            printf("<<< event %d ends at t=%.6e s (duration %.3f s)\n", n_events, ev_t1,
                   ev_t1 - ev_t0);
            fflush(stdout);
          }
        }
      } else {
        ending = false;
      }
    }
    if (is_root) Vn_prev = Vn;
    t_prev = t;
  };

  // ---------------------------------------------------------------------------
  // time integration
  auto wall0 = std::chrono::steady_clock::now();
  auto wall = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  };

  if (is_root) Vn_prev = solver.getSlipRateNorm();
  writeStations(0);
  writeProfiles();
  trackEvent();
  double t_st = 0.0, t_pr = 0.0, t_fd_start = 0.0, vpeak = 0.0;
  int n_fd_st = std::max(1, (int)std::round(fd_out / dt_fd));
  int n_fd_pr = std::max(1, (int)std::round(fd_prof / dt_fd));
  unsigned long long fd_count = 0;
  int n_fd = 0;

  while (solver.getTime() < tf) {
    bool was_fd = solver.getMode() == Mode::Dynamic;
    solver.advance(tf);
    double t = solver.getTime();
    double vmax = solver.getMaxSlipRate();
    bool switched = solver.hasSwitched();
    trackEvent();

    if (!was_fd) {
      // ---------------------------------------------- QD step taken
      double st_int = std::min(DAY, 0.5 * Drs / vmax);
      if (t - t_st >= st_int || switched || t >= tf) {
        writeStations(0);
        t_st = t;
      }
      if (t - t_pr >= 7.0 * DAY || switched || t >= tf) {
        writeProfiles();
        t_pr = t;
      }
      if (world_rank == 0 && solver.getNbSteps() % 1000 == 0) {
        printf("QD t=%12.6f yr h=%10.3e s Vmax=%9.3e steps=%llu rej=%llu fd=%llu wall=%.0fs\n",
               t / YEAR, solver.getLastTimeStep(), vmax, solver.getNbSteps(),
               solver.getNbRejectedSteps(), solver.getNbFDSteps(), wall());
        fflush(stdout);
        flushAll();
      }
      if (switched) {
        t_fd_start = t;
        vpeak = vmax;
        fd_count = 0;
        ++n_fd;
        if (world_rank == 0) {
          printf("=== FD window %d: QD->FD at t=%.6e s (%.6f yr), Vmax=%.3e, wall=%.0fs\n", n_fd, t,
                 t / YEAR, vmax, wall());
          fflush(stdout);
        }
      }
    } else {
      // ---------------------------------------------- FD step taken
      ++fd_count;
      if (!switched) vpeak = std::max(vpeak, vmax);
      if (fd_count % n_fd_st == 0 || switched || t >= tf) {
        writeStations(switched ? 0 : 1);
        t_st = t;
      }
      if (fd_count % n_fd_pr == 0 || switched || t >= tf) {
        writeProfiles();
        t_pr = t;
      }
      if (world_rank == 0 && fd_count % 2000 == 0) {
        printf("FD t=%.6e s (+%.3f s) Vmax=%9.3e wall=%.0fs\n", t, t - t_fd_start, vmax, wall());
        fflush(stdout);
      }
      if (switched) {
        if (world_rank == 0) {
          printf("=== FD window %d: FD->QD at t=%.6e s, duration %.3f s (%llu steps), peak "
                 "V=%.3e, wall=%.0fs\n",
                 n_fd, t, t - t_fd_start, fd_count, vpeak, wall());
          fflush(stdout);
        }
        flushAll();
      }
    }
  }
  if (in_event) {
    if (!ending) {
      ev_t1 = solver.getTime();
      if (is_root) snapshot(s_end, T_end);
    }
    finishEvent();
    if (n_events == 1) writeRupture();
  }

  if (is_root) {
    for (auto & x : st) fclose(x.f);
    for (FILE * f : prof_files) fclose(f);
    fclose(f_glob); fclose(f_cat); fclose(f_log);
  }
  if (world_rank == 0)
    printf("done: t=%.6f yr, steps=%llu (FD %llu), rejected=%llu, events=%d, wall=%.0fs\n",
           solver.getTime() / YEAR, solver.getNbSteps(), solver.getNbFDSteps(),
           solver.getNbRejectedSteps(), n_events, wall());

  StaticCommunicatorMPI::getInstance()->finalize();
  return 0;
}
