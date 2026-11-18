#include <pybind11/pybind11.h>

#include "cast.hh"
#include "interface.hh"

#include "barras_law.hh"
#include "bimat_interface.hh"
#include "defrig_interface.hh"
#include "interface_law.hh"
#include "linear_coulomb_friction_law.hh"
#include "linear_shear_cohesive_law.hh"
#include "material.hh"
#include "nodal_field.hh"
#include "rate_and_state_law.hh"
#include "uca_base_mesh.hh"
#include "uca_dumper.hh"
#include "uca_fftable_mesh.hh"
#include "unimat_shear_interface.hh"

namespace py = pybind11;

namespace uguca {

namespace uguca_wrappers {

using namespace py::literals;

class PyInterfaceLaw : public InterfaceLaw {
public:
  using InterfaceLaw::InterfaceLaw;

  void computeCohesiveForces(bool predicting = false,
                             unsigned int ts_factor = 1) override {
    // NOLINTNEXTLINE
    PYBIND11_OVERRIDE_PURE(void, InterfaceLaw, computeCohesiveForces,
                           predicting, ts_factor);
  }
};

void wrapInterface(py::module &mod) {
  py::class_<Interface, std::shared_ptr<Interface>, Dumper>(mod, "Interface")
      .def("getLoad", &Interface::getLoad, py::return_value_policy::reference_internal)
      .def("getCohesion", &Interface::getCohesion,
           py::return_value_policy::reference_internal)
      .def("init", &Interface::init,
           py::arg("velocity_initial_conditions") = false)
      .def("setTimeStep", &Interface::setTimeStep)
      .def("registerToRestart", &Interface::registerToRestart,
           py::arg("restart"), py::keep_alive<2, 1>())
      .def("initPredictorCorrector", &Interface::initPredictorCorrector,
           py::arg("iterations") = 1)
      .def("getStableTimeStep", &Interface::getStableTimeStep)
      .def("advanceTimeStep", &Interface::advanceTimeStep,
           py::arg("solver_method") = _dynamic, py::arg("ts_factor") = 1)
      .def("getTop", &Interface::getTop, py::return_value_policy::reference_internal)
      .def("getBot", &Interface::getBot, py::return_value_policy::reference_internal)
      .def("computeGap",
           [](Interface &self, NodalField &gap, bool predicting) {
             self.computeGap(gap, predicting);
           }, py::arg("gap"), py::arg("predicting") = false)
      .def("closingNormalGapForce", &Interface::closingNormalGapForce,
           py::arg("close_force"), py::arg("predicting") = false,
           py::arg("ts_factor") = 1)
      .def("maintainShearGapForce", &Interface::maintainShearGapForce);

  py::class_<InterfaceLaw, std::shared_ptr<InterfaceLaw>, PyInterfaceLaw>(
      mod, "InterfaceLaw")
      .def(py::init<BaseMesh &>(), py::arg("mesh"),
           py::keep_alive<1, 2>())
      .def("getCohesion", &InterfaceLaw::getCohesion,
           py::return_value_policy::reference)
      .def("getInterface", &InterfaceLaw::getInterface,
           py::return_value_policy::reference)
      .def("getMesh", &InterfaceLaw::getMesh,
           py::return_value_policy::reference)
      .def("computeCohesiveForces",
           [](InterfaceLaw &self, bool predicting = false,
              unsigned int ts_factor = 1) {
             self.computeCohesiveForces(predicting, ts_factor);
           }, py::arg("predicting") = false, py::arg("ts_factor") = 1);

  py::class_<BimatInterface, std::shared_ptr<BimatInterface>, Interface>(
      mod, "BimatInterface")
      .def(py::init<FFTableMesh &, SpatialDirectionSet, Material &, Material &,
                    InterfaceLaw &, const SolverMethod &>(),
           py::arg("mesh"), py::arg("components"), py::arg("top_material"),
           py::arg("bot_material"), py::arg("law"),
           py::arg("method") = _adaptive,
           py::keep_alive<1, 2>(), py::keep_alive<1, 4>(),
           py::keep_alive<1, 5>(), py::keep_alive<1, 6>());

  py::class_<UnimatShearInterface, std::shared_ptr<UnimatShearInterface>,
             Interface>(mod, "UnimatShearInterface")
      .def(py::init<FFTableMesh &, SpatialDirectionSet, Material &,
                    InterfaceLaw &, const SolverMethod &>(),
           py::arg("mesh"), py::arg("components"), py::arg("top_material"),
           py::arg("law"), py::arg("method") = _adaptive,
           py::keep_alive<1, 2>(), py::keep_alive<1, 4>(),
           py::keep_alive<1, 5>());

  py::class_<DefRigInterface, std::shared_ptr<DefRigInterface>,
             Interface>(mod, "DefRigInterface")
      .def(py::init<FFTableMesh &, SpatialDirectionSet, Material &,
                    InterfaceLaw &, const SolverMethod &>(),
           py::arg("mesh"), py::arg("components"), py::arg("top_material"),
           py::arg("law"), py::arg("method") = _adaptive,
           py::keep_alive<1, 2>(), py::keep_alive<1, 4>(),
           py::keep_alive<1, 5>());

  py::class_<BarrasLaw, InterfaceLaw, std::shared_ptr<BarrasLaw>>(mod,
                                                                  "BarrasLaw")
      .def(py::init<BaseMesh &, double, double, std::string &>(),
           py::arg("mesh"), py::arg("tau_max_default"),
           py::arg("delta_c_default"), py::arg("name") = "blaw",
           py::keep_alive<1, 2>())
      .def("getTauMax", &BarrasLaw::getTauMax,
           py::return_value_policy::reference_internal)
      .def("getDc", &BarrasLaw::getDc, py::return_value_policy::reference_internal);

  py::class_<LinearCoulombFrictionLaw, InterfaceLaw,
             std::shared_ptr<LinearCoulombFrictionLaw>>(
      mod, "LinearCoulombFrictionLaw")
      .def(
          py::init<BaseMesh &, double, double, double, double, std::string &>(),
          py::arg("mesh"), py::arg("mu_s_default"), py::arg("mu_k_default"),
          py::arg("d_c_default"), py::arg("char_reg_time") = 0.,
          py::arg("name") = "lcflaw",
           py::keep_alive<1, 2>())
      .def("getMuS", &LinearCoulombFrictionLaw::getMuS,
           py::return_value_policy::reference_internal)
      .def("getMuK", &LinearCoulombFrictionLaw::getMuK,
           py::return_value_policy::reference_internal)
      .def("getDc", &LinearCoulombFrictionLaw::getDc,
           py::return_value_policy::reference_internal)
      .def("getCharacteristicTime",
           &LinearCoulombFrictionLaw::getCharacteristicTime,
           py::return_value_policy::reference_internal);

  // ----------------------
  // LinearShearCohesiveLaw
  // ----------------------
  py::class_<LinearShearCohesiveLaw, InterfaceLaw,
             std::shared_ptr<LinearShearCohesiveLaw>>(mod,
                                                      "LinearShearCohesiveLaw")
      .def(py::init<BaseMesh &, double, double, double, std::string &>(),
           py::arg("mesh"), py::arg("Gc_default"), py::arg("tau_c_default"),
           py::arg("tau_r_default") = 0., py::arg("name") = "lsclaw",
           py::keep_alive<1, 2>(),
           R"pbdoc(
           Linear shear cohesive law.

           Args:
               mesh (BaseMesh): Mesh object.
               Gc_default (float): Cohesive energy.
               tau_c_default (float): Cohesive strength.
               tau_r_default (float): Residual strength.
               name (str): Name of the law.
            )pbdoc")
      .def("getGc", &LinearShearCohesiveLaw::getGc,
           py::return_value_policy::reference_internal)
      .def("getTauc", &LinearShearCohesiveLaw::getTauc,
           py::return_value_policy::reference_internal)
      .def("getTaur", &LinearShearCohesiveLaw::getTaur,
           py::return_value_policy::reference_internal);

  // ---------------
  // RateAndStateLaw
  // ---------------
  py::class_<RateAndStateLaw, InterfaceLaw, std::shared_ptr<RateAndStateLaw>>
      rate_and_state_law(mod, "RateAndStateLaw");

  // nested in the class, as RateAndStateLaw::EvolutionLaw in C++
  py::enum_<RateAndStateLaw::EvolutionLaw>(rate_and_state_law, "EvolutionLaw")
      .value("AgingLaw", RateAndStateLaw::EvolutionLaw::AgingLaw)
      .value("SlipLaw", RateAndStateLaw::EvolutionLaw::SlipLaw)
      .value("SlipLawWithStrongRateWeakening",
             RateAndStateLaw::EvolutionLaw::SlipLawWithStrongRateWeakening);

  rate_and_state_law
      .def(py::init<BaseMesh &, double, double, double, double, double, double,
                    RateAndStateLaw::EvolutionLaw, bool, double,
                    SpatialDirection, const std::string &>(),
           py::arg("mesh"), py::arg("a_default"), py::arg("b_default"),
           py::arg("Dc_default"), py::arg("V0"), py::arg("f0"),
           py::arg("theta_default"),
           py::arg("evolution_law") = RateAndStateLaw::EvolutionLaw::AgingLaw,
           py::arg("predictor_corrector") = true,
           py::arg("plate_velocity") = 0.0,
           py::arg("slip_direction") = _x,
           py::arg("name") = "rslaw",
           py::keep_alive<1, 2>())
      .def("init", &RateAndStateLaw::init)
      .def("getTheta", &RateAndStateLaw::getTheta,
           py::return_value_policy::reference_internal)
      .def("getA", &RateAndStateLaw::getA,
           py::return_value_policy::reference_internal)
      .def("getB", &RateAndStateLaw::getB,
           py::return_value_policy::reference_internal)
      .def("getVw", &RateAndStateLaw::getVw,
           py::return_value_policy::reference_internal)
      .def("setFw", &RateAndStateLaw::setFw, py::arg("fw"));
}

} // namespace uguca_wrappers

} // namespace uguca
