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
#include "preint_kernel.hh"

#include <algorithm>
#include <cmath>
#include <complex>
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
  if (law.isVectorialShear()) {
    this->nc = 2;
    this->dirs[0] = _x;
    this->dirs[1] = _z;
  } else {
    this->nc = 1;
    this->dirs[0] = law.getSlipDirection();
    this->dirs[1] = this->dirs[0];
    if (this->dirs[0] != _x && this->dirs[0] != _z)
      throw std::runtime_error("EarthquakeCycleSolver: slip direction must be _x or _z");
  }
  for (int c = 0; c < this->nc; ++c)
    if (!this->top.getDisp().getComponents().count(this->dirs[c]))
      throw std::runtime_error("EarthquakeCycleSolver: interface lacks a slip component");
  if (law.getPlateVelocity() != 0.0)
    throw std::runtime_error("EarthquakeCycleSolver: RateAndStateLaw plate velocity must be 0");
  this->evol = law.getEvolutionLaw();
  if (this->evol == RateAndStateLaw::EvolutionLaw::SlipLawWithStrongRateWeakening)
    throw std::runtime_error("EarthquakeCycleSolver: SlipLawWithStrongRateWeakening not supported");

  const Material & mat = this->top.getMaterial();
  this->eta = mat.getShearModulus() / (2.0 * mat.getCs());
  this->V0 = law.getV0();
  this->f0 = law.getF0();
  this->normal_qs = this->top.getDisp().getComponents().count(_y) > 0;
  double nu = mat.getPoissonRatio();
  this->r_normal = (1.0 - 2.0 * nu) / (2.0 * (1.0 - nu));

  int n = this->nn, nv = this->nn * this->nc;
  this->fric.assign(n, 1);
  this->V_imposed.assign(nv, 0.0);
  for (auto * f : {&u, &V, &tau, &slip, &k1u, &k2u, &k3u, &k4u, &yu, &unew, &Vs, &taus, &Vnew,
                   &taunew})
    f->assign(nv, 0.0);
  for (auto * f : {&th, &Vn, &k1t, &k2t, &k3t, &k4t, &yt, &tnew}) f->assign(n, 0.0);
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::setSwitchThresholds(double V_on, double V_off) {
  if (V_off > V_on)
    throw std::runtime_error("EarthquakeCycleSolver: need V_off <= V_on");
  this->V_on = V_on;
  this->V_off = V_off;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::imposeSlipRate(int node, double Vimp, double Vimp2) {
  this->fric[node] = 0;
  this->V_imposed[node * this->nc] = Vimp;
  if (this->nc == 2) this->V_imposed[node * 2 + 1] = Vimp2;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::init(double t0) {
  if (this->mirror && (this->mesh.getDim() != 2 || this->nc != 1))
    throw std::runtime_error("EarthquakeCycleSolver: mirror symmetry only for 2D, one component");
  this->t = t0;
  this->h = this->h_init;
  this->mode = Mode::QuasiDynamic;
  NodalField & u_top = this->top.getDisp();
  NodalField & v_top = this->top.getVelo();
  NodalField & theta_law = this->law.getTheta();
  int nc = this->nc;
  for (int i = 0; i < this->nn; ++i) {
    this->th[i] = theta_law(i);
    for (int c = 0; c < nc; ++c) {
      this->u[i * nc + c] = u_top(i, this->dirs[c]);
      this->V[i * nc + c] =
          this->fric[i] ? 2.0 * v_top(i, this->dirs[c]) : this->V_imposed[i * nc + c];
    }
  }
  this->evalQD(this->t, this->u, this->th, this->k1u, this->k1t, this->V, this->tau);
  for (size_t k = 0; k < this->u.size(); ++k) this->slip[k] = 2.0 * this->u[k];
  this->updateNorm();
  this->vmax = this->globalMax();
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
// normal displacement of the half space with zero static normal traction
// change (symmetric whole space), from the in-plane slip components. Collective.
void EarthquakeCycleSolver::quasiStaticNormalDisp() {
  FFTableNodalField & U = this->top.getDisp();
  U.forwardFFT();
  const TwoDVector & wn = this->mesh.getLocalWaveNumbers();
  int prank = StaticCommunicatorMPI::getInstance()->whoAmI();
  bool dim3 = this->mesh.getDim() == 3;
  const std::complex<double> imag(0.0, 1.0);
  for (int j = 0; j < U.getNbFFT(); ++j) {
    std::complex<double> U1(0.0, 0.0);
    if (!(prank == this->mesh.getMode0Rank() && j == this->mesh.getMode0Index())) {
      double k = wn(j, 0);
      double m = dim3 ? wn(j, 2) : 0.0;
      double q = std::sqrt(k * k + m * m);
      if (q > 0.0)
        U1 = -imag * this->r_normal * (k * U.fd_or_zero(j, 0) + m * U.fd_or_zero(j, 2)) / q;
    }
    U.fd(j, 1)[0] = std::real(U1);
    U.fd(j, 1)[1] = std::imag(U1);
  }
  U.backwardFFT();
}

/* -------------------------------------------------------------------------- */
// write slip-direction displacements to the half space (and the normal
// displacement if needed). Collective.
void EarthquakeCycleSolver::setTopDisp(const std::vector<double> & uu) {
  NodalField & u_top = this->top.getDisp();
  int nc = this->nc;
  for (int i = 0; i < this->nn; ++i)
    for (int c = 0; c < nc; ++c) u_top(i, this->dirs[c]) = uu[i * nc + c];
  if (this->normal_qs) {
    this->quasiStaticNormalDisp();
    // restore exact in-plane values (FFT round trip)
    for (int i = 0; i < this->nn; ++i)
      for (int c = 0; c < nc; ++c) u_top(i, this->dirs[c]) = uu[i * nc + c];
  }
}

/* -------------------------------------------------------------------------- */
// QD right-hand side at time `time`: (uu, tt) -> (du, dth), slip rate VV, shear
// stress TT. VV is also the initial guess for the slip-rate solve. Collective.
bool EarthquakeCycleSolver::evalQD(double time, const std::vector<double> & uu,
                                   const std::vector<double> & tt,
                                   std::vector<double> & du, std::vector<double> & dth,
                                   std::vector<double> & VV, std::vector<double> & TT) {
  if (this->load_fn) this->load_fn(time);
  this->setTopDisp(uu);
  this->top.computeInternal(false, false, _quasi_dynamic);

  const NodalField & internal = this->top.getInternal();
  const NodalField & load = this->interface.getLoad();
  const NodalField & sigma = this->law.getConstantPressure();
  NodalField & a = this->law.getA();
  NodalField & b = this->law.getB();
  NodalField & Dc = this->law.getDc();
  int nc = this->nc;
  bool ok = true;
  for (int i = 0; i < this->nn; ++i) {
    double S[2];
    for (int c = 0; c < nc; ++c) S[c] = load(i, this->dirs[c]) + internal(i, this->dirs[c]);
    if (!this->fric[i]) {
      for (int c = 0; c < nc; ++c) {
        int k = i * nc + c;
        VV[k] = this->V_imposed[k];
        du[k] = 0.5 * VV[k];
        TT[k] = S[c] - this->eta * VV[k];
      }
      dth[i] = 0.0;
      continue;
    }
    bool finite = std::isfinite(S[0]) && std::isfinite(S[nc - 1]);
    if (!(tt[i] > 0) || !std::isfinite(tt[i]) || !finite) {
      ok = false;
      for (int c = 0; c < nc; ++c) {
        du[i * nc + c] = 0.0;
        TT[i * nc + c] = S[c];
      }
      dth[i] = 0.0;
      continue;
    }
    double Z = std::exp((this->f0 + b(i) * std::log(this->V0 * tt[i] / Dc(i))) / a(i)) /
               (2.0 * this->V0);
    double A = std::abs(sigma(i, _y)) * a(i);
    if (nc == 1) {
      double v = solveSlipRate(S[0], this->eta, A, Z, VV[i]);
      VV[i] = v;
      du[i] = 0.5 * v;
      dth[i] = this->stateRate(i, v, tt[i]);
      TT[i] = S[0] - this->eta * v;
    } else {
      double Sm = std::sqrt(S[0] * S[0] + S[1] * S[1]);
      double guess = std::sqrt(VV[2 * i] * VV[2 * i] + VV[2 * i + 1] * VV[2 * i + 1]);
      double v = solveSlipRate(Sm, this->eta, A, Z, guess);
      for (int c = 0; c < 2; ++c) {
        int k = 2 * i + c;
        VV[k] = (Sm > 0.0) ? v * S[c] / Sm : 0.0;
        du[k] = 0.5 * VV[k];
        TT[k] = S[c] - this->eta * VV[k];
      }
      dth[i] = this->stateRate(i, v, tt[i]);
    }
  }
  return ok;
}

/* -------------------------------------------------------------------------- */
// FD slip rate from the friction law, |V| = sinh(|tau|/(a sigma)) / Z(theta),
// parallel to the cohesion. The half-space velocity cs/mu (load + internal -
// tau) is dominated by round-off for locked nodes (|V| << 1e-12 m/s);
// inverting the friction law with the cohesion computed by RateAndStateLaw is
// well conditioned.
void EarthquakeCycleSolver::fdSlipRate(int i, double * v) const {
  int nc = this->nc;
  if (!this->fric[i]) {
    for (int c = 0; c < nc; ++c) v[c] = this->V_imposed[i * nc + c];
    return;
  }
  RateAndStateLaw & lw = this->law;
  const NodalField & coh = this->interface.getCohesion();
  double cc[2];
  double cm = 0.0;
  for (int c = 0; c < nc; ++c) {
    cc[c] = coh(i, this->dirs[c]);
    cm += cc[c] * cc[c];
  }
  cm = std::sqrt(cm);
  double x = cm / (lw.getA()(i) * std::abs(lw.getConstantPressure()(i, _y)));
  double lnZ = (this->f0 + lw.getB()(i) * std::log(this->V0 * lw.getTheta()(i) / lw.getDc()(i))) /
                   lw.getA()(i) -
               std::log(2.0 * this->V0);
  double vm = (x > 20.0) ? std::exp(x - std::log(2.0) - lnZ) : std::sinh(x) / std::exp(lnZ);
  for (int c = 0; c < nc; ++c) v[c] = (cm > 0.0) ? vm * cc[c] / cm : 0.0;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::mirrorField(std::vector<double> & f) {
  if (!this->mirror) return;
  for (int i = this->nn / 2; i < this->nn; ++i) f[this->nn - 1 - i] = f[i];
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::updateNorm() {
  int nc = this->nc;
  for (int i = 0; i < this->nn; ++i) {
    if (nc == 1)
      this->Vn[i] = std::abs(this->V[i]);
    else
      this->Vn[i] = std::sqrt(this->V[2 * i] * this->V[2 * i] + this->V[2 * i + 1] * this->V[2 * i + 1]);
  }
}

/* -------------------------------------------------------------------------- */
double EarthquakeCycleSolver::globalMax() {
  double vm = 0.0;
  for (int i = 0; i < this->nn; ++i)
    if (this->fric[i]) vm = std::max(vm, this->Vn[i]);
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
  int n = this->nn, nc = this->nc, nv = n * nc;
  bool nofailed = true;
  double err = 0.0;
  for (;;) {
    double hmin = 16.0 * std::numeric_limits<double>::epsilon() * std::max(this->t, 1.0);
    if (this->t + this->h > t_end) this->h = t_end - this->t;
    double hh = this->h;
    bool ok = true;
    for (int k = 0; k < nv; ++k) {
      yu[k] = u[k] + 0.5 * hh * k1u[k];
      Vs[k] = V[k];
    }
    for (int i = 0; i < n; ++i) yt[i] = th[i] + 0.5 * hh * k1t[i];
    ok &= this->evalQD(this->t + 0.5 * hh, yu, yt, k2u, k2t, Vs, taus);
    for (int k = 0; k < nv; ++k) {
      yu[k] = u[k] + 0.75 * hh * k2u[k];
      Vs[k] = V[k];
    }
    for (int i = 0; i < n; ++i) yt[i] = th[i] + 0.75 * hh * k2t[i];
    ok &= this->evalQD(this->t + 0.75 * hh, yu, yt, k3u, k3t, Vs, taus);
    for (int k = 0; k < nv; ++k) {
      unew[k] = u[k] + hh * (2.0 / 9.0 * k1u[k] + 1.0 / 3.0 * k2u[k] + 4.0 / 9.0 * k3u[k]);
      Vnew[k] = V[k];
    }
    for (int i = 0; i < n; ++i)
      tnew[i] = th[i] + hh * (2.0 / 9.0 * k1t[i] + 1.0 / 3.0 * k2t[i] + 4.0 / 9.0 * k3t[i]);
    ok &= this->evalQD(this->t + hh, unew, tnew, k4u, k4t, Vnew, taunew);
    // error estimate h |F E|, E = [-5/72 1/12 1/9 -1/8]
    err = 0.0;
    for (int i = 0; i < n; ++i) {
      if (!this->fric[i]) continue;
      double su = (this->slip_scale > 0) ? this->slip_scale : Dc(i);
      double et = hh * (-5.0 / 72.0 * k1t[i] + 1.0 / 12.0 * k2t[i] + 1.0 / 9.0 * k3t[i] -
                        1.0 / 8.0 * k4t[i]);
      double e = std::abs(et) / std::max(std::abs(th[i]), std::abs(tnew[i]));
      for (int c = 0; c < nc; ++c) {
        int k = i * nc + c;
        double eu = hh * (-5.0 / 72.0 * k1u[k] + 1.0 / 12.0 * k2u[k] + 1.0 / 9.0 * k3u[k] -
                          1.0 / 8.0 * k4u[k]);
        e = std::max(e, std::abs(eu) / su);
      }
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
  for (int k = 0; k < nv; ++k) this->slip[k] = 2.0 * u[k];
  this->updateNorm();
  this->vmax = this->globalMax();
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::enterFD() {
  this->setTopDisp(u);
  NodalField & v_top = this->top.getVelo();
  NodalField & theta_law = this->law.getTheta();
  int nc = this->nc;
  bool vy = v_top.getComponents().count(_y) > 0;
  for (int i = 0; i < this->nn; ++i) {
    for (int c = 0; c < nc; ++c) v_top(i, this->dirs[c]) = 0.5 * V[i * nc + c];
    if (vy && this->normal_qs) v_top(i, _y) = 0.0;
    theta_law(i) = th[i];
  }
  this->mode = Mode::Dynamic;
  this->switched = true;
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::setFDScheme(int scheme) {
  if (scheme < 0 || scheme > 2)
    throw std::runtime_error("EarthquakeCycleSolver: FD scheme must be 0, 1 or 2");
  if (scheme == 2 && !PreintKernel::isLinearHistory())
    throw std::runtime_error("EarthquakeCycleSolver: FD scheme 2 needs "
                             "PreintKernel::setLinearHistory(true) before interface.init()");
  this->fd_scheme = scheme;
}

/* -------------------------------------------------------------------------- */
// imposed slip rates (and mirror symmetry) on a top velocity field; root only
void EarthquakeCycleSolver::setImposedTopVelo(NodalField & v_top) {
  if (!this->is_root) return;
  int n = this->nn, nc = this->nc;
  for (int i = 0; i < n; ++i)
    if (!this->fric[i])
      for (int c = 0; c < nc; ++c) v_top(i, this->dirs[c]) = 0.5 * this->V_imposed[i * nc + c];
  if (this->mirror) {
    SpatialDirection d = this->dirs[0];
    for (int i = n / 2; i < n; ++i) v_top(n - 1 - i, d) = v_top(i, d);
  }
}

/* -------------------------------------------------------------------------- */
// one FD step with a predictor-corrector (schemes 1 and 2, see header).
// update_stress = true: the predictor uses the stress of the predicted
// displacement (history gets u*, replaced by the corrected u^{n+1}).
void EarthquakeCycleSolver::stepFDPredictorCorrector(bool update_stress) {
  UnimatShearInterface & itf = this->interface;
  // predictor
  itf.updateVelocity();                // v* <- v^n
  itf.computeDisplacement(true);       // u* = u^n + v^n dt
  if (update_stress)
    itf.computeInternal(true, false, _dynamic); // f(u*)
  itf.computeCohesion(true);           // theta*(V^n), friction -> tau*
  itf.computeResidual();
  itf.computeVelocity(true);           // v*
  this->setImposedTopVelo(this->top.getVelo(true));
  // corrector
  itf.correctVelocity(true);           // v = (v^n + v*) / 2
  itf.computeDisplacement(false);      // u^{n+1} = u^n + v dt
  itf.computeInternal(false, update_stress, _dynamic);
  itf.computeCohesion(false);          // theta^{n+1}(v), friction
  itf.computeResidual();
  itf.computeVelocity();
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::stepFD() {
  NodalField & u_top = this->top.getDisp();
  NodalField & v_top = this->top.getVelo();
  int n = this->nn, nc = this->nc;
  if (this->is_root && this->mirror) {
    SpatialDirection d = this->dirs[0];
    for (int i = n / 2; i < n; ++i) u_top(n - 1 - i, d) = u_top(i, d);
  }
  this->setImposedTopVelo(v_top);
  double dt = this->interface.getTimeStep();
  if (this->load_fn) this->load_fn(this->t + dt);
  if (this->fd_scheme == 0)
    this->interface.advanceTimeStep(_dynamic);
  else
    this->stepFDPredictorCorrector(this->fd_scheme == 2);
  this->h_last = dt;
  this->t += dt;
  ++this->nb_steps;
  ++this->nb_fd_steps;

  const NodalField & internal = this->top.getInternal();
  const NodalField & load = this->interface.getLoad();
  const NodalField & coh = this->interface.getCohesion();
  NodalField & theta_law = this->law.getTheta();
  for (int i = 0; i < n; ++i) {
    double v[2];
    this->fdSlipRate(i, v);
    th[i] = theta_law(i);
    for (int c = 0; c < nc; ++c) {
      int k = i * nc + c;
      SpatialDirection d = this->dirs[c];
      u[k] = u_top(i, d);
      slip[k] = 2.0 * u[k];
      V[k] = v[c];
      tau[k] = this->fric[i] ? coh(i, d) : load(i, d) + internal(i, d) - this->eta * V[k];
    }
  }
  this->updateNorm();
  this->vmax = this->globalMax();
  if (!std::isfinite(this->vmax))
    throw std::runtime_error("EarthquakeCycleSolver: non-finite slip rate in FD");
}

/* -------------------------------------------------------------------------- */
void EarthquakeCycleSolver::leaveFD() {
  // u, th, V (guess) already hold the FD state
  this->evalQD(this->t, u, th, k1u, k1t, V, tau);
  for (size_t k = 0; k < u.size(); ++k) slip[k] = 2.0 * u[k];
  this->updateNorm();
  this->vmax = this->globalMax();
  this->mode = Mode::QuasiDynamic;
  this->h = this->interface.getTimeStep();
  this->switched = true;
}

__END_UGUCA__
