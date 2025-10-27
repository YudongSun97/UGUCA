/**
 * @file   BP1-QD.cc
 *
 * @author Chun-Yu Ke <ck659@cornell.edu>
 * @author David S. Kammer <dkammer@ethz.ch>
 *
 * @date creation: Wed Mar 6 2024
 * @date last modification: Wed Mar 6 2024
 *
 * @brief  TODO
 *
 *
 * Copyright (C) 2021 ETH Zurich (David S. Kammer)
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

#include <cmath>
#include <sys/time.h>
#include <unistd.h>

#include <climits>

#include <cassert>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "material.hh"
#include "uca_simple_mesh.hh"
#include "rate_and_state_law.hh"
#include "static_communicator_mpi.hh"
#include "unimat_shear_interface.hh"

using namespace uguca;

int main(int argc, char *argv[]) {

  int world_rank = StaticCommunicatorMPI::getInstance()->whoAmI();

  // ---------------------------------------------------------------------------
  // default parameters

  double length_x_rpt = 50e3;

  double domain_factor = 2.0;

  double duration = 946080000; // 94608000000s = 3000 years, hence 946080000 = 30 years
  double dump_int = 1000;

  unsigned nb_nodes_x = 4000;  // 50e3 * 2 / 250 = 400
  double time_step_factor = 0.35;

  unsigned n_pc = 0;

  // ---------------------------------------------------------------------------
  // argument processing

  int c;
  extern char* optarg;
  while ((c = getopt(argc, argv, "hN:T:t:s:f:p:")) != -1) {
    switch (c) {
    case 'h':
      fprintf(stderr,
              "%s\n"
              "\t-h: print this message\n"
              "\t-N: number of elements power of 2 (%d)\n"
              "\t-T: duration (%f)\n"
              "\t-t: dump interval (seconds) (%f)\n"
              "\t-s: factor of domain size (%f)\n"
              "\t-f: time step factor (%f)\n"
              "\t-p: predictor-corrector iterations (%d)\n",
              argv[0], nb_nodes_x, duration, dump_int, domain_factor,
              time_step_factor, n_pc);
      return -1;
    case 'N': nb_nodes_x       = atoi(optarg); break;
    case 'T': duration         = atof(optarg); break;
    case 't': dump_int         = atof(optarg); break;
    case 's': domain_factor    = atof(optarg); break;
    case 'f': time_step_factor = atof(optarg); break;
    case 'p': n_pc             = atoi(optarg); break;

    default:
      fprintf(stderr, "Unknown option (-%c)\n", c);
      return -1;
    }
  }

  double length_x = length_x_rpt * domain_factor;

  // ---------------------------------------------------------------------------
  // problem parameters

  // material
  double Cp  = 6000.0;
  double Cs  = 3464.0;
  double rho = 2670.0;

  // rate and state
  double a0 = 0.010;
  double a_max = 0.025;
  double b0 = 0.015;
  double Dc = 0.008;
  double V0 = 1.0e-6;
  double f0 = 0.6;

  // Essential material parameters
  double mu = Cs * Cs * rho;
  double lambda = Cp * Cp * rho - 2.0 * mu;
  double nu = 0.5 * (lambda / (lambda + mu));
  double E = mu * (3.0 * lambda + 2.0 * mu) / (lambda + mu);
  double eta = mu / (2.0 * Cs);
  if (world_rank == 0)  printf("E=%g\nnu=%g\n", E, nu);

  // initial conditions
  double sigma_n = 50.0e6;
  double V_init = 1.0e-9;
  double V_p = 1.0e-9;
  double tau0 = ((sigma_n * a_max) * std::asinh((V_init / 2.0 / V0) * std::exp((f0+(b0*std::log(V0/V_init)))/a_max))) + (eta * V_init);
  double theta_init = (Dc / V0) * std::exp((a0 / b0) * std::log((2.0 * V0 / V_init) * std::sinh((tau0 - (eta * V_init)) / a0 / sigma_n) - (f0 / b0)));
  double H = 15e3;
  double h = 3e3;
  double Wf = 40e3;

  // ---------------------------------------------------------------------------
  // mesh
  SimpleMesh mesh(length_x, nb_nodes_x);

  // constitutive interface law
  RateAndStateLaw law(mesh, a_max, b0, Dc, V0, f0, theta_init,
                      RateAndStateLaw::EvolutionLaw::AgingLaw, n_pc > 0, 0.0, _z); // V-p does not work? no convergence.
  NodalField & theta = law.getTheta();
  NodalField & a = law.getA();
  NodalField & b = law.getB();

  Material mat = Material(E,nu,rho);
  mat.readPrecomputedKernels();
  // Material bot_mat = Material(E,nu,rho);
  if ((std::abs((mat.getCp()-Cp))>1e-15*Cp) ||
      (std::abs((mat.getCs()-Cs))>1e-15*Cs))
    return -1;

  // ---------------------------------------------------------------------------
  // weak interface

  UnimatShearInterface interface(mesh, {_z}, mat, law, SolverMethod::_quasi_dynamic);

  // ---------------------------------------------------------------------------
  // initial conditions

  // init external load

  NodalField & external = interface.getLoad();
  external.setAllValuesTo(tau0, _z);

  // impose a constant contact pressure
  NodalField & sigma = law.getConstantPressure();
  sigma.setAllValuesTo(sigma_n, _y);

  // init velocity
  HalfSpace& top = interface.getTop();
  NodalField& velo_top = top.getVelo();
  velo_top.setAllValuesTo(V_init/2.0, _z);

  const TwoDVector &  coords = mesh.getLocalCoords();

  for (int  i = 0; i < mesh.getNbLocalNodes(); ++i) {
    double x = std::abs(coords(i, _x) - length_x / domain_factor);
    // init a
    if (x < H) {
      a(i) = a0;
    } else if (x < H + h) {
      a(i) = a0 + (a_max - a0) * (x - H) / h;
    } else {
      a(i) = a_max;
    }
    // init theta
    theta(i) = (Dc / V0) * std::exp((a(i) / b(i)) * std::log((2.0 * V0 / V_init) * std::sinh((tau0 - (eta * V_init)) / a(i) / sigma_n)) - (f0 / b(i)));
  }

  // time step
  double time_step = time_step_factor * interface.getStableTimeStep();
  interface.setTimeStep(time_step);
  unsigned long long nb_time_steps = std::ceil(duration / time_step);
  // init interface
  interface.initPredictorCorrector(n_pc);
  law.init();
  interface.init(true);
  // ---------------------------------------------------------------------------
  // dumping
  if (world_rank == 0) {
    std::cout << "time step = " << time_step << std::endl;
    std::cout << "dump int = " << dump_int << std::endl;
    std::cout << "duration = " << duration << std::endl;
  }

  std::ostringstream bname_out;
  bname_out << std::fixed << std::setprecision(2)
            << "BP1-QD_N" << nb_nodes_x
            << "_s" << domain_factor
            << "_tf" << time_step_factor
            << "_npc" << n_pc;
  std::string bname = bname_out.str();

  if (world_rank == 0) std::cout << bname << std::endl;

  interface.initDump(bname, ".", Dumper::Format::Binary);

  interface.registerDumpField("cohesion");
  interface.registerDumpField("top_disp");
  interface.registerDumpField("top_velo");
  interface.registerDumpField("theta");

  interface.registerDumpField("iterations");
  interface.registerDumpField("rel_error");
  interface.registerDumpField("a");
  interface.registerDumpField("b");

  interface.dump(0, 0);
  unsigned long long s_dump = (unsigned long long)(dump_int / time_step) + 1ULL;
  NodalField xi(mesh, {(_x)}, "xi");
  double gamma = M_PI_4;
  double _h = length_x / nb_nodes_x;
  double k = gamma * mu / _h;
  double Li = Dc;
  for (int i = 0; i < mesh.getNbLocalNodes(); ++i) {
    double Ai = sigma_n * a(i);
    double Bi = sigma_n * b(i);
    double chi = 0.25 * std::pow((k * Li / Ai - (Bi - Ai) / Ai), 2) - k * Li / Ai;
    if (std::abs(Ai - Bi) < 1e-6) {
      xi(i) = 0.5;
    } else if (chi > 0) {
      xi(i) = std::min(Ai / (k * Li - (Bi - Ai)), 0.5);
    } else {
      xi(i) = std::min(1.0 - (Bi - Ai) / (k * Li), 0.5);
    }
  }

  NodalField &u_top = top.getDisp();

  if (world_rank == mesh.getRoot())
    std::cout << "simulation start..." << std::endl;

  // time stepping (adaptive integer ts_factor per iteration)
  unsigned long long s = 1ULL;
  double elapsed_time = 0.0;
  // smoothing state: current integer multiplier (start at 1)
  unsigned long long current_factor = 1ULL;
  // run until we reach the requested duration (this avoids precomputing nb_time_steps)
  while (elapsed_time < duration) {
    // if (world_rank == mesh.getRoot()) {
    //   std::cout << "s=" << s << " (t=" << elapsed_time << ")\r";
    //   std::cout.flush();
    // }

    if (world_rank == mesh.getRoot()) {
      // only works with SimpleMesh
      int nb_nodes_x = mesh.getNbGlobalNodes(0);
      for (int i = 1; i < nb_nodes_x / 2; ++i) {
        // plate rate
        double x = std::abs(coords(i, _x) - length_x / domain_factor);
        if (x > Wf) {
          velo_top(i, _z) = V_p/2.0;
        }
        // free surface
        u_top(nb_nodes_x - i, _z) = u_top(i, _z);
        velo_top(nb_nodes_x - i, _z) = velo_top(i, _z);
      }
    }

    // compute a slip-rate-based suggested dt (same heuristic as before)
    double current_time_step = std::numeric_limits<double>::max();
    double local_vmax = 0.0;
    for (int i = 0; i < mesh.getNbLocalNodes(); ++i) {
      double vi = std::abs(velo_top(i, 2));
      // track local maximum slip-rate for diagnostics
      if (vi > local_vmax) local_vmax = vi;
      // if velocity is extremely small, treat as a very large suggested dt
      double cts = (vi > 0.0) ? std::abs(xi(i) * Dc / (2.0 * vi)) : std::numeric_limits<double>::max();
      current_time_step = std::min(current_time_step, cts);
    }
    double current_time_step_pp = time_step;
    StaticCommunicatorMPI::getInstance()->allReduce(&current_time_step,
                                                    &current_time_step_pp,
                                                    1,
                                                    MPI_MIN);
    // gather global vmax for reporting
    double global_vmax = 0.0;
    StaticCommunicatorMPI::getInstance()->allReduce(&local_vmax, &global_vmax, 1, MPI_MAX);

    // choose integer multiplier (larger when velocities are small)
    unsigned long long goal_factor_ull = (unsigned long long) std::max(std::floor(current_time_step_pp / time_step), 1.0);

    // smooth changes: allow at most 2x increase or 2x decrease per iteration
    unsigned long long next_factor = current_factor;
    if (goal_factor_ull > current_factor) {
      // increase but cap at 2x
      unsigned long long doubled = current_factor * 2ULL;
      next_factor = (goal_factor_ull > doubled) ? doubled : goal_factor_ull;
    } else if (goal_factor_ull < current_factor) {
      // decrease but cap at half
      unsigned long long halved = current_factor / 2ULL;
      next_factor = (goal_factor_ull < halved) ? halved : goal_factor_ull;
    }

    // ensure at least 1 and not exceeding UINT_MAX for the uint interface
    if (next_factor < 1ULL) next_factor = 1ULL;
    unsigned ts_factor = (unsigned) std::min(next_factor, (unsigned long long)UINT_MAX);
    // update smoothing state
    current_factor = next_factor;

    // time integration: advance by ts_factor base-steps
    interface.advanceTimeStep(SolverMethod::_quasi_dynamic, ts_factor);

    // advance counters
    elapsed_time += (double)ts_factor * time_step;
    // use s as a global step counter consistent with original code (s increments by the number of base steps taken)
    s += ts_factor;

    // print a concise progress line including velocity & dt info
    if (world_rank == mesh.getRoot()) {
      double dt_this_step = (double)ts_factor * time_step;
      std::cout << "t=" << std::setw(10) << std::fixed << std::setprecision(4) << elapsed_time
        << " / " << std::setw(10) << duration
        << "  dt_base=" << std::setw(8) << time_step
        << "  ts_factor=" << std::setw(4) << ts_factor
        << "(goal=" << std::setw(6) << goal_factor_ull << ",cur=" << std::setw(6) << current_factor << ")"
        << "  dt_step=" << std::setw(10) << dt_this_step
        << "  vmax=" << std::scientific << std::setprecision(2) << global_vmax
        << "      \r" << std::flush;

      interface.dump(s, elapsed_time);
    }
  }

  // final summary
  if (world_rank == mesh.getRoot()) {
    std::cout << std::endl;
    std::cout << "Run complete: elapsed_time=" << elapsed_time << " s, duration=" << duration << " s" << std::endl;
    std::cout << "Base dt=" << time_step << ", final s=" << s << std::endl;
  }

  StaticCommunicatorMPI::getInstance()->finalize();

  if (world_rank == mesh.getRoot())
    std::cout << "uguca simulation completed." << std::endl;

  return 0;
}
