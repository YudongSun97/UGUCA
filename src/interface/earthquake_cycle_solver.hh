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
 *  FD phases: fixed interface time step dt. When entering FD,
 *  HalfSpaceAdaptive fills the displacement history with the current value
 *  (steady state). Schemes (setFDScheme):
 *    0  Interface::advanceTimeStep (forward-Euler displacement update, plus
 *       uguca's own predictor-corrector if initPredictorCorrector(n > 0));
 *       first order.
 *    1  predictor-corrector without stress update: u* = u + v dt, friction
 *       with the stress of step n and theta(V^n) -> v*, v = (v + v*)/2,
 *       u^{n+1} = u + v dt; one convolution per step, first order.
 *    2  predictor-corrector with predicted stress (Heun / trapezoidal):
 *       u* = u + v dt, f* = f(u*), theta*(V^n), friction -> v*;
 *       v = (v + v*)/2, u^{n+1} = u + v dt, f^{n+1} (corrected history),
 *       theta^{n+1}(v); two convolutions per step, second order.
 *       Requires PreintKernel::setLinearHistory(true) before
 *       interface.init(): uguca's default convolution takes u constant over
 *       each interval (first order), which would cap the accuracy.
 *    Schemes 1 and 2 keep imposed slip rates at imposed nodes in the
 *    predictor and need interface.initPredictorCorrector(1) and a
 *    RateAndStateLaw constructed with predictor_corrector = true.
 *
 *  Switching: QD -> FD when max |V| >= V_on, FD -> QD when max |V| < V_off
 *  (max over frictional nodes).
 *
 *  Slip: either one component (law slip direction _x or _z) or, if the law
 *  uses vectorial shear (RateAndStateLaw::setVectorialShear, 3D), the two
 *  in-plane components (_x, _z). In the vectorial case the slip rate is
 *  parallel to load + tau_static and its magnitude solves the scalar balance
 *  above. If the half space carries the normal component _y (needed for
 *  in-plane slip), the QD normal displacement of the (symmetric) half space
 *  is set so that the static normal traction change vanishes:
 *     U_y(q) = -i r (k U_x + m U_z) / |q|,  r = (1 - 2 nu) / (2 (1 - nu)),
 *  which gives the whole-space static stiffness for in-plane slip.
 *
 *  Time-dependent loads: setLoadFunction(f) registers f(t), called (on all
 *  ranks) before every evaluation at time t to update interface.getLoad().
 *
 *  Scope: UnimatShearInterface built with SolverMethod::_adaptive,
 *  RateAndStateLaw (regularized, aging or slip law, zero plate velocity) with
 *  constant contact pressure. Nodal data live on the mesh root; all ranks
 *  must call the same methods (collective).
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

#include <functional>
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
  /// impose a constant slip rate at a node (no friction there); root only.
  /// For two-component slip: V along _x, V2 along _z.
  void imposeSlipRate(int node, double V, double V2 = 0.0);
  /// time-dependent load: f(t) updates interface.getLoad() (called on all
  /// ranks before each evaluation at time t, and with t + dt before an FD step)
  void setLoadFunction(std::function<void(double)> f) { this->load_fn = f; }
  /// FD time stepping scheme 0, 1 or 2 (see above); default 0
  void setFDScheme(int scheme);
  int getFDScheme() const { return this->fd_scheme; }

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
  /// number of slip components (1, or 2 for vectorial shear: _x, _z)
  int getNbComponents() const { return this->nc; }

  /// current nodal fields (root): slip (= 2 u_top), slip rate, shear stress
  /// (vector fields stored node-major: value of component c at node i is
  /// [i * getNbComponents() + c]), slip-rate magnitude, state variable theta
  const std::vector<double> & getSlip() const { return this->slip; }
  const std::vector<double> & getSlipRateNorm() const { return this->Vn; }
  const std::vector<double> & getSlipRate() const { return this->V; }
  const std::vector<double> & getShearStress() const { return this->tau; }
  const std::vector<double> & getTheta() const { return this->th; }

protected:
  bool evalQD(double time, const std::vector<double> & uu, const std::vector<double> & tt,
              std::vector<double> & du, std::vector<double> & dth,
              std::vector<double> & VV, std::vector<double> & TT);
  void setTopDisp(const std::vector<double> & uu);
  void quasiStaticNormalDisp();
  void updateNorm();
  double stateRate(int i, double v, double theta) const;
  void fdSlipRate(int i, double * v) const;
  void stepQD(double t_end);
  void stepFD();
  void stepFDPredictorCorrector(bool update_stress);
  void setImposedTopVelo(NodalField & v_top);
  void enterFD();
  void leaveFD();
  void mirrorField(std::vector<double> & f);
  double globalMax();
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
  int nc;                 // number of slip components (1 or 2)
  SpatialDirection dirs[2]; // slip directions
  bool normal_qs;         // set normal displacement quasi-statically in QD
  double r_normal;        // (1 - 2 nu) / (2 (1 - nu))
  double eta, V0, f0;
  std::function<void(double)> load_fn;
  RateAndStateLaw::EvolutionLaw evol;

  // parameters
  double rel_tol = 1e-6;
  double V_on = 1e-3, V_off = 5e-4;
  double h_init = 1.0;
  double h_max = std::numeric_limits<double>::infinity();
  double slip_scale = -1.0;
  bool mirror = false;
  int fd_scheme = 0;

  // state
  Mode mode = Mode::QuasiDynamic;
  bool switched = false;
  double t = 0.0, h = 1.0, h_last = 0.0, vmax = 0.0;
  unsigned long long nb_steps = 0, nb_fd_steps = 0, nb_rejected = 0;

  std::vector<char> fric;
  std::vector<double> V_imposed;
  // vector fields: size nn * nc (node-major); th, k*t, yt, tnew, Vn: size nn
  std::vector<double> u, th, V, tau, slip, Vn;
  std::vector<double> k1u, k1t, k2u, k2t, k3u, k3t, k4u, k4t;
  std::vector<double> yu, yt, unew, tnew, Vs, taus, Vnew, taunew;
};

__END_UGUCA__

#endif /* __EARTHQUAKE_CYCLE_SOLVER_H__ */
