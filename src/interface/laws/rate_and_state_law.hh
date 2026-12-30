/**
 * @file   rate_and_state_law.hh
 *
 
 * @author David S. Kammer <dkammer@ethz.ch>
 * @author Chun-Yu Ke <ck659@cornell.edu>
 *
 * @date creation: Fri Feb 5 2021
 * @date last modification: Thu Mar 7 2024
 *
 * @brief  TODO
 *
 *
 * Copyright (C) 2021 ETH Zurich (David S. Kammer)
 * Modified by Yudong Sun: read-only accessors (Dc, V0, f0, plate velocity,
 *   evolution law, slip direction) used by EarthquakeCycleSolver;
 *   optional vectorial shear friction in the fault plane (setVectorialShear).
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

#ifndef __RATE_AND_STATE_LAW_H__
#define __RATE_AND_STATE_LAW_H__
/* -------------------------------------------------------------------------- */

#include "interface_law.hh"

/*
  Rate and state slip law in shear direction only.
  No interpenetration allowed
  but also no opening allowed.
  Thus: should only be used for pure mode II fracture
  Note: Only computes cohesion in 0 direction.
        Slip rate MUST NOT be zero.
*/

__BEGIN_UGUCA__

class RateAndStateLaw : public InterfaceLaw {
public:
  enum class EvolutionLaw { AgingLaw,
                            SlipLaw,
                            SlipLawWithStrongRateWeakening };
  /* ------------------------------------------------------------------------ */
  /* Constructors/Destructors                                                 */
  /* ------------------------------------------------------------------------ */
  RateAndStateLaw(
      BaseMesh & mesh,
      double a_default,
      double b_default,
      double Dc_default,
      double V0,
      double f0,
      double theta_default,
      EvolutionLaw evolution_law = EvolutionLaw::AgingLaw,
      bool predictor_corrector = true,
      double plate_velocity = 0.0,
      SpatialDirection slip_direction = _x,
      const std::string & name = "rslaw");
  virtual ~RateAndStateLaw();

  /* ------------------------------------------------------------------------ */
  /* Methods                                                                  */
  /* ------------------------------------------------------------------------ */
public:
  void computeCohesiveForces(NodalField & cohesion,
                             bool predicting = false,
                             unsigned int ts_factor = 1.);

  // dumper function
  virtual void registerDumpField(const std::string & field_name);
  virtual void init();

  // restart
  virtual void registerToRestart(Restart & restart);

protected:
  void computeVectorialCohesion(NodalField & cohesion, const NodalField & th,
                                const double * cp, double fact_top, double fact_bot,
                                const NodalField & inttop, const NodalField & intbot,
                                const NodalField & ext);
  virtual void computeTheta(NodalField & target,
                            NodalField & delta_dot,
                            unsigned int ts_factor = 1);

  /* ------------------------------------------------------------------------ */
  /* Accessors                                                                */
  /* ------------------------------------------------------------------------ */
public:
  NodalField & getTheta() { return this->theta; };
  NodalField & getA() { return this->a; };
  NodalField & getB() { return this->b; };
  NodalField & getDc() { return this->Dc; };
  double getV0() const { return this->V0; };
  double getF0() const { return this->f0; };
  double getPlateVelocity() const { return this->Vplate; };
  EvolutionLaw getEvolutionLaw() const { return this->evolution_law; };
  SpatialDirection getSlipDirection() const { return this->slip_direction; };
  /// vectorial shear: friction acts on the slip-rate vector in the fault
  /// plane (_x and _z, 3D only, zero plate velocity); the shear traction is
  /// parallel to the slip rate. Default false (friction along slip_direction).
  void setVectorialShear(bool vectorial) { this->vectorial = vectorial; }
  bool isVectorialShear() const { return this->vectorial; }
  NodalField & getVw();  // for slip law with strong rate weakening
  void setFw(double fw); // for slip law with strong rate weakening

  // access to constant contact pressure
  // if this is called once, then it will be used as contact pressure
  // (instead of computed cohesion(i,1)
  NodalField & getConstantPressure() {
    if (!this->constant_pressure.isInitialized()) {
      this->constant_pressure.resizeTo(this->theta, {_y});
    }
    return this->constant_pressure;
  }

  /* ------------------------------------------------------------------------ */
  /* Class Members                                                            */
  /* ------------------------------------------------------------------------ */
protected:
  NodalField theta;    // state variable
  NodalField theta_pc; // state variable for predictor
  //NodalField sigma;          // normal stress (compression is positive)
  NodalField V;          // slip rate
  NodalField iterations; // iterations took in Newton-Raphson algorithm
  NodalField rel_error;  // for Newton-Raphson algorithm debugging
  // NodalField * abs_error;          // for Newton-Raphson algorithm debugging
  double V0;                  // reference slip rate
  double f0;                  // reference parameter
  NodalField a;               // friction parameter
  NodalField b;               // friction parameter
  NodalField Dc;              // friction parameter
  bool predictor_corrector;   // indicates whether predictor-corrector is activated
  EvolutionLaw evolution_law; // indicates which state evolution law to use
  double Vguard = 1.0e-20;    // minimum absolute velocity
  double Vplate;              // plate velocity
  SpatialDirection slip_direction;
  bool vectorial = false; // vectorial shear friction (_x and _z)
  NodalField Vw;    // for slip law with strong rate weakening
  double fw = -1.0; // for slip law with strong rate weakening

  // mostly for anti-plane case
  NodalField constant_pressure; // normal stress (imposed by user)
};

__END_UGUCA__

#endif /* __RATE_AND_STATE_LAW_H__ */
