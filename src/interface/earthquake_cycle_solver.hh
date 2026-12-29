/**
 * @file   earthquake_cycle_solver.hh
 *
 * @author Yudong Sun
 *
 * @date creation: Mon Dec 28 2026
 *
 * @brief  Earthquake-cycle time integration with automatic switching between
 *         a quasi-dynamic (QD) solver with adaptive time stepping and UGUCA's
 *         fully dynamic (FD) solver.
 *
 *  QD phases: the state y = (u_top, theta) is integrated with the explicit
 *  Runge-Kutta 2(3) pair of Bogacki & Shampine and the step-size control of
 *  FDRA (Segall/Bradley, private/ode.m Pair23):
 *     err = h |F E|_inf / scale,   accept if err <= RelTol,
 *     first rejection:  h *= max(0.5, 0.8 (RelTol/err)^(1/3)), later: h *= 0.5
 *     accepted step without rejection: h *= min(5, 0.8 (RelTol/err)^(1/3)).
 *  Scales: theta relative (max(|theta|,|theta_new|)), slip absolute (default
 *  Dc). At every stage the slip rate is solved node by node (safeguarded
 *  Newton) from the quasi-dynamic balance
 *     load + tau_static(u) - eta V = sigma a asinh(V/(2V0) exp(psi/a)),
 *  with tau_static from HalfSpace::computeInternal(_quasi_dynamic) and
 *  eta = mu / (2 cs).
 *
 *  FD phases: Interface::advanceTimeStep(_dynamic) with the interface time
 *  step. When entering FD, HalfSpaceAdaptive fills the displacement history
 *  with the current value (steady state).
 *
 *  Switching: QD -> FD when max V >= V_on, FD -> QD when max V < V_off
 *  (max over frictional nodes).
 *
 *  Scope: UnimatShearInterface built with SolverMethod::_adaptive,
 *  RateAndStateLaw (regularized, aging or slip law, zero plate velocity) with
 *  constant contact pressure, slip along _x or _z. Nodal data live on the
 *  mesh root; all ranks must call the same methods (collective).
 *
 * Copyright (C) 2021 ETH Zurich (David S. Kammer)
 * Modified by Yudong Sun: new file.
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
#ifndef __EARTHQUAKE_CYCLE_SOLVER_H__
#define __EARTHQUAKE_CYCLE_SOLVER_H__

#include <limits>
#include <vector>

#include "rate_and_state_law.hh"
#include "uca_common.hh"
#include "uca_fftable_mesh.hh"
#include "unimat_shear_interface.hh"

__BEGIN_UGUCA__

class EarthquakeCycleSolver {
public:
  enum class Mode { QuasiDynamic = 0, Dynamic = 1 };

  /// interface must use SolverMethod::_adaptive; call after law.init() and
  /// interface.init(true) (interface time step = FD time step)
  EarthquakeCycleSolver(FFTableMesh & mesh, UnimatShearInterface & interface,
                        RateAndStateLaw & law);
  virtual ~EarthquakeCycleSolver() = default;

  /* ------------------------------------------------------------------------ */
  /* Configuration (before init)                                              */
  /* ------------------------------------------------------------------------ */
  void setRelTol(double rel_tol) { this->rel_tol = rel_tol; }
  void setSwitchThresholds(double V_on, double V_off);
  void setMaxQDTimeStep(double h) { this->h_max = h; }
  void setInitialQDTimeStep(double h) { this->h_init = h; }
  /// slip error scale (absolute slip tolerance = RelTol * scale); default Dc
  void setSlipErrorScale(double s) { this->slip_scale = s; }
  /// enforce symmetry node i <-> N-1-i (free surface between N/2-1 and N/2)
  void setMirrorSymmetry(bool mirror) { this->mirror = mirror; }
  /// impose a constant slip rate at a node (no friction there); root only
  void imposeSlipRate(int node, double V);

  /* ------------------------------------------------------------------------ */
  /* Methods                                                                  */
  /* ------------------------------------------------------------------------ */
  /// read u_top, v_top (initial guess) and theta and start in QD mode at t0.
  /// Note: Interface::init() advances the law's theta by one time step, so
  /// set the initial theta after interface.init() and before this call.
  void init(double t0 = 0.0);
  /// advance by one accepted step (QD) or one FD step; a QD step does not
  /// go past t_end. Switches mode afterwards if a threshold is crossed.
  void advance(double t_end = std::numeric_limits<double>::infinity());

  /* ------------------------------------------------------------------------ */
  /* Accessors                                                                */
  /* ------------------------------------------------------------------------ */
  double getTime() const { return this->t; }
  Mode getMode() const { return this->mode; }
  /// true if the last advance() switched the mode
  bool hasSwitched() const { return this->switched; }
  double getLastTimeStep() const { return this->h_last; }
  double getNextQDTimeStep() const { return this->h; }
  double getMaxSlipRate() const { return this->vmax; }
  double getFDTimeStep() const { return this->interface.getTimeStep(); }
  unsigned long long getNbSteps() const { return this->nb_steps; }
  unsigned long long getNbFDSteps() const { return this->nb_fd_steps; }
  unsigned long long getNbRejectedSteps() const { return this->nb_rejected; }
  bool isFrictional(int i) const { return this->fric[i]; }

  /// current nodal fields (root): slip (= 2 u_top), slip rate, shear stress,
  /// state variable theta
  const std::vector<double> & getSlip() const { return this->slip; }
  const std::vector<double> & getSlipRate() const { return this->V; }
  const std::vector<double> & getShearStress() const { return this->tau; }
  const std::vector<double> & getTheta() const { return this->th; }

protected:
  bool evalQD(const std::vector<double> & uu, const std::vector<double> & tt,
              std::vector<double> & du, std::vector<double> & dth,
              std::vector<double> & VV, std::vector<double> & TT);
  double stateRate(int i, double v, double theta) const;
  double fdSlipRate(int i) const;
  void stepQD(double t_end);
  void stepFD();
  void enterFD();
  void leaveFD();
  void mirrorField(std::vector<double> & f);
  double globalMax(const std::vector<double> & f);
  void broadcast(double & value);

  static double solveSlipRate(double S, double eta, double A, double Z, double guess);

protected:
  FFTableMesh & mesh;
  UnimatShearInterface & interface;
  RateAndStateLaw & law;
  HalfSpace & top;
  int root;
  bool is_root;
  int nn;                 // local nodes (all on root, 0 elsewhere)
  SpatialDirection dir;   // slip direction
  double eta, V0, f0;
  RateAndStateLaw::EvolutionLaw evol;

  // parameters
  double rel_tol = 1e-6;
  double V_on = 1e-3, V_off = 5e-4;
  double h_init = 1.0;
  double h_max = std::numeric_limits<double>::infinity();
  double slip_scale = -1.0;
  bool mirror = false;

  // state
  Mode mode = Mode::QuasiDynamic;
  bool switched = false;
  double t = 0.0, h = 1.0, h_last = 0.0, vmax = 0.0;
  unsigned long long nb_steps = 0, nb_fd_steps = 0, nb_rejected = 0;

  std::vector<char> fric;
  std::vector<double> V_imposed;
  std::vector<double> u, th, V, tau, slip;
  std::vector<double> k1u, k1t, k2u, k2t, k3u, k3t, k4u, k4t;
  std::vector<double> yu, yt, unew, tnew, Vs, taus, Vnew, taunew;
};

__END_UGUCA__

#endif /* __EARTHQUAKE_CYCLE_SOLVER_H__ */
