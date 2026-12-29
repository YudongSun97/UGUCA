/**
 * @file   BP1-FD-cycle.cc
 *
 * @brief  SEAS benchmark BP1-FD over full earthquake cycles (1500 yr) with the
 *         hybrid quasi-dynamic (FDRA RK23) / fully dynamic solver
 *         EarthquakeCycleSolver (src/interface/earthquake_cycle_solver.hh).
 *
 *  This driver only sets up the problem and writes SEAS-format output:
 *  - free surface by mirror symmetry: node i <-> N-1-i, the free surface lies
 *    between nodes N/2-1 and N/2, node depths are (j + 1/2) dx;
 *  - slip rate Vp imposed below Wf = 40 km.
 *
 * Copyright (C) 2021 ETH Zurich (David S. Kammer)
 * Modified by Yudong Sun: BP1-FD earthquake-cycle driver.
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
#include <string>
#include <vector>

#include "earthquake_cycle_solver.hh"
#include "material.hh"
#include "rate_and_state_law.hh"
#include "static_communicator_mpi.hh"
#include "uca_simple_mesh.hh"
#include "unimat_shear_interface.hh"

using namespace uguca;
using Mode = EarthquakeCycleSolver::Mode;

static const double YEAR = 3.1536e7; // 365 days, as in the SEAS reference

/* -------------------------------------------------------------------------- */
struct Sampler { // linear interpolation along the primary (fault) half
  std::vector<int> i0, i1;
  std::vector<double> w;
  void init(const std::vector<double> & z, int N, double dx) {
    for (double zs : z) {
      double jf = zs / dx - 0.5;
      int j0 = (jf < 0) ? 0 : (int)std::floor(jf);
      i0.push_back(N / 2 + j0);
      i1.push_back(N / 2 + std::min(j0 + 1, N / 2 - 1));
      w.push_back((jf < 0) ? 0.0 : jf - j0);
    }
  }
  double operator()(const std::vector<double> & f, int k) const {
    return (1 - w[k]) * f[i0[k]] + w[k] * f[i1[k]];
  }
};

/* -------------------------------------------------------------------------- */
int main(int argc, char * argv[]) {

  int world_rank = StaticCommunicatorMPI::getInstance()->whoAmI();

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
  double fd_out = 0.1;     // FD station output interval (s)
  std::string out = "BP1-FD-cycle";

  int c;
  while ((c = getopt(argc, argv, "hN:d:T:r:o:O:f:m:s:p:w:")) != -1) {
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
      case 'p': fd_out = atof(optarg); break;
      case 'w': out = optarg; break;
      default:
        if (world_rank == 0)
          fprintf(stderr,
                  "%s [-N nodes(%d)] [-d dx(%g)] [-T yr(%g)] [-r RelTol(%g)]\n"
                  "  [-o V_on(%g)] [-O V_off(%g)] [-f dt factor(%g)]\n"
                  "  [-m max QD step yr(%g)] [-s slip err scale m (Dc)]\n"
                  "  [-p FD station output interval s(%g)] [-w out prefix]\n",
                  argv[0], N, dx, tf_yr, rel_tol, V_on, V_off, tsf, hmax_yr, fd_out);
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

  double mu = Cs * Cs * rho;
  double lambda = Cp * Cp * rho - 2.0 * mu;
  double nu = 0.5 * (lambda / (lambda + mu));
  double E = mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);

  double length_x = N * dx;
  double tf = tf_yr * YEAR;

  // ---------------------------------------------------------------------------
  SimpleMesh mesh(length_x, N);
  bool is_root = (world_rank == mesh.getRoot());

  RateAndStateLaw law(mesh, a_max, b0, Dc, V0, f0, Dc / V_init,
                      RateAndStateLaw::EvolutionLaw::AgingLaw, false, 0.0, _z);
  Material mat(E, nu, rho);
  mat.readPrecomputedKernels();
  UnimatShearInterface interface(mesh, {_z}, mat, law, _adaptive);

  interface.getLoad().setAllValuesTo(tau0, _z);
  law.getConstantPressure().setAllValuesTo(sigma_n, _y);
  interface.getTop().getVelo().setAllValuesTo(V_init / 2.0, _z);

  // depth-dependent a (nodal data live on root only)
  int nn = mesh.getNbLocalNodes();
  const TwoDVector & coords = mesh.getLocalCoords();
  double x_s = 0.5 * (N - 1) * dx; // free surface (mirror plane)
  std::vector<double> z(nn);
  for (int i = 0; i < nn; ++i) {
    z[i] = std::abs(coords(i, _x) - x_s);
    if (z[i] < H)
      law.getA()(i) = a0;
    else if (z[i] < H + h_tr)
      law.getA()(i) = a0 + (a_max - a0) * (z[i] - H) / h_tr;
    else
      law.getA()(i) = a_max;
  }

  double dt_fd = tsf * interface.getStableTimeStep();
  interface.setTimeStep(dt_fd);
  interface.initPredictorCorrector(0);
  law.init();
  interface.init(true);

  // initial state, set after interface.init() (which advances theta by dt)
  for (int i = 0; i < nn; ++i) {
    double a = law.getA()(i);
    law.getTheta()(i) =
        Dc / V0 * std::exp(a / b0 * std::log(2.0 * V0 / V_init * std::sinh(tau0 / a / sigma_n)) - f0 / b0);
  }

  // ---------------------------------------------------------------------------
  // earthquake-cycle solver
  EarthquakeCycleSolver solver(mesh, interface, law);
  solver.setRelTol(rel_tol);
  solver.setSwitchThresholds(V_on, V_off);
  solver.setMaxQDTimeStep(hmax_yr * YEAR);
  if (slip_scale > 0) solver.setSlipErrorScale(slip_scale);
  solver.setMirrorSymmetry(true);
  for (int i = 0; i < nn; ++i)
    if (z[i] >= Wf) solver.imposeSlipRate(i, V_p);
  solver.init();

  if (world_rank == 0) {
    printf("BP1-FD-cycle: N=%d dx=%g m L=%g km (fault half %g km) tf=%g yr\n", N, dx,
           length_x / 1e3, length_x / 2e3, tf_yr);
    printf("  nu=%g tau0=%.6f MPa\n", nu, tau0 / 1e6);
    printf("  QD: RK23 (Bogacki-Shampine, FDRA control) RelTol=%g slip_scale=%g m hmax=%g yr\n",
           rel_tol, slip_scale > 0 ? slip_scale : Dc, hmax_yr);
    printf("  FD: dt=%g s; switch QD->FD at Vmax>=%g, FD->QD at Vmax<%g; FD output every %g s\n",
           dt_fd, V_on, V_off, fd_out);
    fflush(stdout);
  }

  // ---------------------------------------------------------------------------
  // output files (SEAS format)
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

  std::vector<double> logV(nn), tauMPa(nn), logth(nn);
  auto collect = [&]() {
    const std::vector<double> & Vf = solver.getSlipRate();
    const std::vector<double> & tf_ = solver.getShearStress();
    const std::vector<double> & thf = solver.getTheta();
    for (int i = 0; i < nn; ++i) {
      logV[i] = std::log10(std::max(std::abs(Vf[i]), 1e-300));
      tauMPa[i] = tf_[i] / 1e6;
      logth[i] = std::log10(std::max(thf[i], 1e-300));
    }
  };
  auto writeStations = [&](int mode) {
    if (!is_root) return;
    collect();
    const std::vector<double> & slip = solver.getSlip();
    double t = solver.getTime();
    for (size_t k = 0; k < st_files.size(); ++k)
      fprintf(st_files[k], "%21.13e %14.6e %14.6e %14.6e %14.6e\n", t, st(slip, k), st(logV, k),
              st(tauMPa, k), st(logth, k));
    fprintf(f_glob, "%21.13e %14.6e %d %14.6e %14.6e %llu\n", t, t / YEAR, mode,
            solver.getLastTimeStep(), std::log10(solver.getMaxSlipRate()), solver.getNbSteps());
  };
  auto writeSD = [&]() {
    if (!is_root) return;
    const std::vector<double> & slip = solver.getSlip();
    for (int s = 0; s < 2; ++s) {
      FILE * f = (s == 0) ? f_slip : f_stress;
      const std::vector<double> & fld = (s == 0) ? slip : tauMPa;
      fprintf(f, "%21.13e %14.6e", solver.getTime(), std::log10(solver.getMaxSlipRate()));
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

  writeStations(0);
  writeSD();
  double t_st = 0.0, t_sd = 0.0;
  double t_fd_start = 0, vpeak = 0;
  int n_fd_st = std::max(1, (int)std::round(fd_out / dt_fd));
  int n_fd_sd = std::max(1, (int)std::round(1.0 / dt_fd));
  unsigned long long fd_count = 0;
  int n_events = 0;

  while (solver.getTime() < tf) {
    bool was_fd = solver.getMode() == Mode::Dynamic;
    solver.advance(tf);
    double t = solver.getTime();
    double vmax = solver.getMaxSlipRate();
    bool switched = solver.hasSwitched();

    if (!was_fd) {
      // ---------------------------------------------- QD step taken
      bool to_fd = switched;
      double st_int = std::min(0.1 * YEAR, 0.5 * Dc / vmax);
      if (t - t_st >= st_int || to_fd || t >= tf) {
        writeStations(0);
        t_st = t;
        if (t - t_sd >= 5.0 * YEAR || to_fd || t >= tf) {
          writeSD();
          t_sd = t;
        }
      }
      if (world_rank == 0 && solver.getNbSteps() % 2000 == 0) {
        printf("QD t=%12.6f yr h=%10.3e s Vmax=%9.3e steps=%llu rej=%llu fd=%llu wall=%.0fs\n",
               t / YEAR, solver.getLastTimeStep(), vmax, solver.getNbSteps(),
               solver.getNbRejectedSteps(), solver.getNbFDSteps(), wall());
        fflush(stdout);
        flushAll();
      }
      if (to_fd) {
        t_fd_start = t;
        vpeak = vmax;
        fd_count = 0;
        ++n_events;
        if (world_rank == 0) {
          printf(">>> event %d: QD->FD at t=%.6f yr (%.6e s), Vmax=%.3e, wall=%.0fs\n", n_events,
                 t / YEAR, t, vmax, wall());
          fflush(stdout);
        }
      }
    } else {
      // ---------------------------------------------- FD step taken
      ++fd_count;
      bool to_qd = switched;
      if (!to_qd) vpeak = std::max(vpeak, vmax);
      if (fd_count % n_fd_st == 0 || to_qd || t >= tf) {
        writeStations(to_qd ? 0 : 1);
        t_st = t;
        if (fd_count % n_fd_sd == 0 || to_qd || t >= tf) {
          writeSD();
          t_sd = t;
        }
      }
      if (world_rank == 0 && fd_count % 20000 == 0) {
        printf("FD t=%.6f yr (+%.3f s) Vmax=%9.3e wall=%.0fs\n", t / YEAR, t - t_fd_start, vmax,
               wall());
        fflush(stdout);
      }
      if (to_qd) {
        if (is_root)
          fprintf(f_ev, "%21.13e %14.6e %21.13e %14.6e %14.6e\n", t_fd_start, t_fd_start / YEAR, t,
                  t - t_fd_start, vpeak);
        if (world_rank == 0) {
          printf("<<< event %d: FD->QD at t=%.6f yr, FD duration %.3f s (%llu steps), "
                 "peak V=%.3e, Vmax(QD)=%.3e, wall=%.0fs\n",
                 n_events, t / YEAR, t - t_fd_start, fd_count, vpeak, vmax, wall());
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
           solver.getTime() / YEAR, solver.getNbSteps(), solver.getNbFDSteps(),
           solver.getNbRejectedSteps(), n_events, wall());

  StaticCommunicatorMPI::getInstance()->finalize();
  return 0;
}
