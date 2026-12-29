/**
 * @file   earthquake_cycle_solver.cc
 *
 * @author Yudong Sun
 *
 * @date creation: Mon Dec 28 2026
 *
 * @brief  see earthquake_cycle_solver.hh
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
#include "earthquake_cycle_solver.hh"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "static_communicator_mpi.hh"

__BEGIN_UGUCA__

/* -------------------------------------------------------------------------- */
EarthquakeCycleSolver::EarthquakeCycleSolver(FFTableMesh & mesh,
                                             UnimatShearInterface & interface,
                                             RateAndStateLaw & law) :
    mesh(mesh), interface(interface), law(law), top(interface.getTop()) {

  this->root = mesh.getRoot();
  this->is_root = (int)StaticCommunicatorMPI::getInstance()->whoAmI() == this->root;
  this->nn = mesh.getNbLocalNodes();
  this->dir = law.getSlipDirection();
  if (this->dir != _x && this->dir != _z)
    throw std::runtime_error("EarthquakeCycleSolver: slip direction must be _x or _z");
  if (law.getPlateVelocity() != 0.0)
    throw std::runtime_error("EarthquakeCycleSolver: RateAndStateLaw plate velocity must be 0");
  this->evol = law.getEvolutionLaw();
  if (this->evol == RateAndStateLaw::EvolutionLaw::SlipLawWithStrongRateWeakening)
    throw std::runtime_error("EarthquakeCycleSolver: SlipLawWithStrongRateWeakening not supported");

  const Material & mat = this->top.getMaterial();
  this->eta = mat.getShearModulus() / (2.0 * mat.getCs());
  this->V0 = law.getV0();
  this->f0 = law.getF0();

  int n = this->nn;
  this->fric.assign(n, 1);
  this->V_imposed.assign(n, 0.0);
  for (auto * f : {&u, &th, &V, &tau, &slip, &k1u, &k1t, &k2u, &k2t, &k3u, &k3t, &k4u,
                   &k4t, &yu, &yt, &unew, &tnew, &Vs, &taus, &Vnew, &taunew})
    f->assign(n, 0.0);
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::setSwitchThresholds(double V_on, double V_off) {
  if (V_off > V_on)
    throw std::runtime_error("EarthquakeCycleSolver: need V_off <= V_on");
  this->V_on = V_on;
  this->V_off = V_off;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::imposeSlipRate(int node, double Vimp) {
  this->fric[node] = 0;
  this->V_imposed[node] = Vimp;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::init(double t0) {
  if (this->mirror && this->mesh.getDim() != 2)
    throw std::runtime_error("EarthquakeCycleSolver: mirror symmetry only for 2D meshes");
  this->t = t0;
  this->h = this->h_init;
  this->mode = Mode::QuasiDynamic;
  NodalField & u_top = this->top.getDisp();
  NodalField & v_top = this->top.getVelo();
  NodalField & theta_law = this->law.getTheta();
  for (int i = 0; i < this->nn; ++i) {
    this->u[i] = u_top(i, this->dir);
    this->th[i] = theta_law(i);
    this->V[i] = this->fric[i] ? 2.0 * v_top(i, this->dir) : this->V_imposed[i];
  }
  this->evalQD(this->u, this->th, this->k1u, this->k1t, this->V, this->tau);
  for (int i = 0; i < this->nn; ++i) this->slip[i] = 2.0 * this->u[i];
  this->vmax = this->globalMax(this->V);
}

/* -------------------------------------------------------------------------- */
// solve g(V) = S - eta V - A asinh(Z V) = 0 (g strictly decreasing),
// Newton safeguarded by the bracket [0, S/eta] (or [S/eta, 0])
double EarthquakeCycleSolver::solveSlipRate(double S, double eta, double A, double Z,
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
  double v = guess;
  if (!(v > lo && v < hi)) v = (S >= 0) ? std::min(1e-9, 0.5 * hi) : std::max(-1e-9, 0.5 * lo);
  for (int it = 0; it < 300; ++it) {
    double zv = Z * v;
    double g = S - eta * v - A * std::asinh(zv);
    double gp = -eta - A * Z / std::sqrt(1.0 + zv * zv);
    if (g > 0)
      lo = v;
    else
      hi = v;
    double vn = v - g / gp;
    if (!(vn > lo)) vn = (lo == 0.0) ? 0.1 * v : 0.5 * (lo + v);
    if (!(vn < hi)) vn = (hi == 0.0) ? 0.1 * v : 0.5 * (v + hi);
    if (std::abs(vn - v) <= 1e-13 * std::abs(vn) || g == 0.0) return vn;
    v = vn;
  }
  throw std::runtime_error("EarthquakeCycleSolver::solveSlipRate: not converged");
}

/* -------------------------------------------------------------------------- */
double EarthquakeCycleSolver::stateRate(int i, double v, double theta) const {
  double x = std::abs(v) * theta / this->law.getDc()(i);
  if (this->evol == RateAndStateLaw::EvolutionLaw::AgingLaw) return 1.0 - x;
  return (x > 0.0) ? -x * std::log(x) : 0.0; // slip law
}

/* -------------------------------------------------------------------------- */
// QD right-hand side: (uu, tt) -> (du, dth), slip rate VV, shear stress TT.
// VV is also the initial guess for the slip-rate solve. Collective.
bool EarthquakeCycleSolver::evalQD(const std::vector<double> & uu,
                                   const std::vector<double> & tt,
                                   std::vector<double> & du, std::vector<double> & dth,
                                   std::vector<double> & VV, std::vector<double> & TT) {
  NodalField & u_top = this->top.getDisp();
  for (int i = 0; i < this->nn; ++i) u_top(i, this->dir) = uu[i];
  this->top.computeInternal(false, false, _quasi_dynamic);

  const NodalField & internal = this->top.getInternal();
  const NodalField & load = this->interface.getLoad();
  const NodalField & sigma = this->law.getConstantPressure();
  NodalField & a = this->law.getA();
  NodalField & b = this->law.getB();
  NodalField & Dc = this->law.getDc();
  bool ok = true;
  for (int i = 0; i < this->nn; ++i) {
    double S = load(i, this->dir) + internal(i, this->dir);
    if (!this->fric[i]) {
      VV[i] = this->V_imposed[i];
      du[i] = 0.5 * VV[i];
      dth[i] = 0.0;
      TT[i] = S - this->eta * VV[i];
      continue;
    }
    if (!(tt[i] > 0) || !std::isfinite(tt[i]) || !std::isfinite(S)) {
      ok = false;
      du[i] = dth[i] = 0.0;
      TT[i] = S;
      continue;
    }
    double Z = std::exp((this->f0 + b(i) * std::log(this->V0 * tt[i] / Dc(i))) / a(i)) /
               (2.0 * this->V0);
    double v = solveSlipRate(S, this->eta, std::abs(sigma(i, _y)) * a(i), Z, VV[i]);
    VV[i] = v;
    du[i] = 0.5 * v;
    dth[i] = this->stateRate(i, v, tt[i]);
    TT[i] = S - this->eta * v;
  }
  return ok;
}

/* -------------------------------------------------------------------------- */
// FD slip rate from the friction law, V = sinh(tau/(a sigma)) / Z(theta).
// The half-space velocity cs/mu (load + internal - tau) is dominated by
// round-off for locked nodes (|V| << 1e-12 m/s); inverting the friction law
// with the cohesion computed by RateAndStateLaw is well conditioned.
double EarthquakeCycleSolver::fdSlipRate(int i) const {
  if (!this->fric[i]) return this->V_imposed[i];
  RateAndStateLaw & lw = this->law;
  double x = this->interface.getCohesion()(i, this->dir) /
             (lw.getA()(i) * std::abs(lw.getConstantPressure()(i, _y)));
  double lnZ = (this->f0 + lw.getB()(i) * std::log(this->V0 * lw.getTheta()(i) / lw.getDc()(i))) /
                   lw.getA()(i) -
               std::log(2.0 * this->V0);
  double ax = std::abs(x);
  double v = (ax > 20.0) ? std::exp(ax - std::log(2.0) - lnZ) : std::sinh(ax) / std::exp(lnZ);
  return std::copysign(v, x);
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::mirrorField(std::vector<double> & f) {
  if (!this->mirror) return;
  for (int i = this->nn / 2; i < this->nn; ++i) f[this->nn - 1 - i] = f[i];
}

/* -------------------------------------------------------------------------- */
double EarthquakeCycleSolver::globalMax(const std::vector<double> & f) {
  double vm = 0.0;
  for (int i = 0; i < this->nn; ++i)
    if (this->fric[i]) vm = std::max(vm, std::abs(f[i]));
  this->broadcast(vm);
  return vm;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::broadcast(double & value) {
  StaticCommunicatorMPI::getInstance()->broadcast(&value, 1, this->root);
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::advance(double t_end) {
  this->switched = false;
  if (this->mode == Mode::QuasiDynamic) {
    this->stepQD(t_end);
    if (this->vmax >= this->V_on) this->enterFD();
  } else {
    this->stepFD();
    if (this->vmax < this->V_off) this->leaveFD();
  }
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::stepQD(double t_end) {
  const double pw = 1.0 / 3.0;
  NodalField & Dc = this->law.getDc();
  int n = this->nn;
  bool nofailed = true;
  double err = 0.0;
  for (;;) {
    double hmin = 16.0 * std::numeric_limits<double>::epsilon() * std::max(this->t, 1.0);
    if (this->t + this->h > t_end) this->h = t_end - this->t;
    double hh = this->h;
    bool ok = true;
    for (int i = 0; i < n; ++i) {
      yu[i] = u[i] + 0.5 * hh * k1u[i];
      yt[i] = th[i] + 0.5 * hh * k1t[i];
      Vs[i] = V[i];
    }
    ok &= this->evalQD(yu, yt, k2u, k2t, Vs, taus);
    for (int i = 0; i < n; ++i) {
      yu[i] = u[i] + 0.75 * hh * k2u[i];
      yt[i] = th[i] + 0.75 * hh * k2t[i];
      Vs[i] = V[i];
    }
    ok &= this->evalQD(yu, yt, k3u, k3t, Vs, taus);
    for (int i = 0; i < n; ++i) {
      unew[i] = u[i] + hh * (2.0 / 9.0 * k1u[i] + 1.0 / 3.0 * k2u[i] + 4.0 / 9.0 * k3u[i]);
      tnew[i] = th[i] + hh * (2.0 / 9.0 * k1t[i] + 1.0 / 3.0 * k2t[i] + 4.0 / 9.0 * k3t[i]);
      Vnew[i] = V[i];
    }
    ok &= this->evalQD(unew, tnew, k4u, k4t, Vnew, taunew);
    // error estimate h |F E|, E = [-5/72 1/12 1/9 -1/8]
    err = 0.0;
    for (int i = 0; i < n; ++i) {
      if (!this->fric[i]) continue;
      double eu = hh * (-5.0 / 72.0 * k1u[i] + 1.0 / 12.0 * k2u[i] + 1.0 / 9.0 * k3u[i] -
                        1.0 / 8.0 * k4u[i]);
      double et = hh * (-5.0 / 72.0 * k1t[i] + 1.0 / 12.0 * k2t[i] + 1.0 / 9.0 * k3t[i] -
                        1.0 / 8.0 * k4t[i]);
      double su = (this->slip_scale > 0) ? this->slip_scale : Dc(i);
      double e = std::max(std::abs(eu) / su,
                          std::abs(et) / std::max(std::abs(th[i]), std::abs(tnew[i])));
      if (!std::isfinite(e)) ok = false;
      err = std::max(err, e);
    }
    if (!ok) err = std::numeric_limits<double>::infinity();
    this->broadcast(err);
    if (err > this->rel_tol) {
      ++this->nb_rejected;
      if (this->h <= hmin)
        throw std::runtime_error("EarthquakeCycleSolver: QD step size underflow");
      if (nofailed) {
        nofailed = false;
        this->h = std::max(hmin, this->h * std::max(0.5, 0.8 * std::pow(this->rel_tol / err, pw)));
      } else {
        this->h = std::max(hmin, 0.5 * this->h);
      }
      continue;
    }
    break;
  }
  // accept
  this->h_last = this->h;
  this->t += this->h;
  ++this->nb_steps;
  std::swap(u, unew);
  std::swap(th, tnew);
  std::swap(k1u, k4u);
  std::swap(k1t, k4t);
  std::swap(V, Vnew);
  std::swap(tau, taunew);
  if (this->is_root) {
    for (auto * f : {&u, &th, &k1u, &k1t, &V, &tau}) this->mirrorField(*f);
  }
  if (nofailed) {
    double fac = (err > 0) ? 0.8 * std::pow(this->rel_tol / err, pw) : 5.0;
    this->h = std::min(5.0, fac) * this->h;
  }
  this->h = std::min(this->h, this->h_max);
  for (int i = 0; i < n; ++i) this->slip[i] = 2.0 * u[i];
  this->vmax = this->globalMax(V);
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::enterFD() {
  NodalField & u_top = this->top.getDisp();
  NodalField & v_top = this->top.getVelo();
  NodalField & theta_law = this->law.getTheta();
  for (int i = 0; i < this->nn; ++i) {
    u_top(i, this->dir) = u[i];
    v_top(i, this->dir) = 0.5 * V[i];
    theta_law(i) = th[i];
  }
  this->mode = Mode::Dynamic;
  this->switched = true;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::stepFD() {
  NodalField & u_top = this->top.getDisp();
  NodalField & v_top = this->top.getVelo();
  int n = this->nn;
  if (this->is_root) {
    for (int i = 0; i < n; ++i)
      if (!this->fric[i]) v_top(i, this->dir) = 0.5 * this->V_imposed[i];
    if (this->mirror) {
      for (int i = n / 2; i < n; ++i) {
        u_top(n - 1 - i, this->dir) = u_top(i, this->dir);
        v_top(n - 1 - i, this->dir) = v_top(i, this->dir);
      }
    }
  }
  this->interface.advanceTimeStep(_dynamic);
  double dt = this->interface.getTimeStep();
  this->h_last = dt;
  this->t += dt;
  ++this->nb_steps;
  ++this->nb_fd_steps;

  const NodalField & internal = this->top.getInternal();
  const NodalField & load = this->interface.getLoad();
  const NodalField & coh = this->interface.getCohesion();
  NodalField & theta_law = this->law.getTheta();
  for (int i = 0; i < n; ++i) {
    u[i] = u_top(i, this->dir);
    slip[i] = 2.0 * u[i];
    V[i] = this->fdSlipRate(i);
    th[i] = theta_law(i);
    tau[i] = this->fric[i] ? coh(i, this->dir)
                           : load(i, this->dir) + internal(i, this->dir) - this->eta * V[i];
  }
  this->vmax = this->globalMax(V);
  if (!std::isfinite(this->vmax))
    throw std::runtime_error("EarthquakeCycleSolver: non-finite slip rate in FD");
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::leaveFD() {
  // u, th, V (guess) already hold the FD state
  this->evalQD(u, th, k1u, k1t, V, tau);
  for (int i = 0; i < this->nn; ++i) slip[i] = 2.0 * u[i];
  this->vmax = this->globalMax(V);
  this->mode = Mode::QuasiDynamic;
  this->h = this->interface.getTimeStep();
  this->switched = true;
}

__END_UGUCA__
