#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>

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

namespace nb = nanobind;

namespace uguca {

namespace uguca_wrappers {

using namespace nb::literals;

// lets Python classes derive from InterfaceLaw and implement its pure virtual method
class PyInterfaceLaw : public InterfaceLaw {
public:
  NB_TRAMPOLINE(InterfaceLaw, 1); // 1 = number of virtual methods overridable from Python

  void computeCohesiveForces(bool predicting = false,
                             unsigned int ts_factor = 1) override {
    NB_OVERRIDE_PURE(computeCohesiveForces, predicting, ts_factor);
  }
};

// ---------------------------------------------------------------------------
// Garbage collection of interfaces
//
// An interface keeps its law alive (keep_alive in the constructors below), but
// that reference is stored inside nanobind, where Python's garbage collector
// cannot see it. With a law written in Python, this creates a cycle the
// collector cannot break:
//   interface -> law (keep_alive) -> its Python class -> computeCohesiveForces
//   -> the script's globals -> interface
// tp_traverse tells the collector about the interface -> law reference, so the
// cycle can be collected (the other objects in it know how to clear themselves).

// Interface::law is protected; a pointer to it can be taken from a derived class
struct InterfaceLawAccess : Interface {
  static InterfaceLaw * get(Interface & interface) {
    return interface.*(&InterfaceLawAccess::law);
  }
};

static int interface_tp_traverse(PyObject * self, visitproc visit, void * arg) {
  Py_VISIT(Py_TYPE(self)); // heap types must visit their type
  if (!nb::inst_ready(self))
    return 0;
  Interface * interface = nb::inst_ptr<Interface>(self);
  // Python object of the law, or nothing if the law has none
  nb::object law = nb::find(InterfaceLawAccess::get(*interface));
  Py_VISIT(law.ptr());
  return 0;
}

static PyType_Slot interface_slots[] = {
    {Py_tp_traverse, (void *)interface_tp_traverse},
    {0, nullptr}};

void wrapInterface(nb::module_ & mod) {
  nb::class_<Interface, Dumper>(mod, "Interface", nb::type_slots(interface_slots))
      .def("getLoad", &Interface::getLoad, nb::rv_policy::reference_internal)
      .def("getCohesion", &Interface::getCohesion,
           nb::rv_policy::reference_internal)
      .def("init", &Interface::init,
           nb::arg("velocity_initial_conditions") = false)
      .def("setTimeStep", &Interface::setTimeStep)
      .def("registerToRestart", &Interface::registerToRestart,
           nb::arg("restart"), nb::keep_alive<2, 1>())
      .def("initPredictorCorrector", &Interface::initPredictorCorrector,
           nb::arg("iterations") = 1)
      .def("getStableTimeStep", &Interface::getStableTimeStep)
      .def("advanceTimeStep", &Interface::advanceTimeStep,
           nb::arg("solver_method") = _dynamic, nb::arg("ts_factor") = 1)
      .def("getTop", &Interface::getTop, nb::rv_policy::reference_internal)
      .def("getBot", &Interface::getBot, nb::rv_policy::reference_internal)
      .def("computeGap", [](Interface & self, NodalField & gap, bool predicting) { self.computeGap(gap, predicting); }, nb::arg("gap"), nb::arg("predicting") = false)
      .def("closingNormalGapForce", &Interface::closingNormalGapForce, nb::arg("close_force"), nb::arg("predicting") = false, nb::arg("ts_factor") = 1)
      .def("maintainShearGapForce", &Interface::maintainShearGapForce);

  nb::class_<InterfaceLaw, PyInterfaceLaw>(
      mod, "InterfaceLaw")
      .def(nb::init<BaseMesh &>(), nb::arg("mesh"),
           nb::keep_alive<1, 2>())
      .def("getCohesion", &InterfaceLaw::getCohesion,
           nb::rv_policy::reference)
      .def("getInterface", &InterfaceLaw::getInterface,
           nb::rv_policy::reference)
      .def("getMesh", &InterfaceLaw::getMesh,
           nb::rv_policy::reference)
      .def("computeCohesiveForces", [](InterfaceLaw & self, bool predicting = false, unsigned int ts_factor = 1) { self.computeCohesiveForces(predicting, ts_factor); }, nb::arg("predicting") = false, nb::arg("ts_factor") = 1);

  nb::class_<BimatInterface, Interface>(
      mod, "BimatInterface", nb::type_slots(interface_slots))
      .def(nb::init<FFTableMesh &, SpatialDirectionSet, Material &, Material &,
                    InterfaceLaw &, const SolverMethod &>(),
           nb::arg("mesh"), nb::arg("components"), nb::arg("top_material"),
           nb::arg("bot_material"), nb::arg("law"),
           nb::arg("method") = _adaptive,
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 4>(),
           nb::keep_alive<1, 5>(), nb::keep_alive<1, 6>());

  nb::class_<UnimatShearInterface, Interface>(
      mod, "UnimatShearInterface", nb::type_slots(interface_slots))
      .def(nb::init<FFTableMesh &, SpatialDirectionSet, Material &,
                    InterfaceLaw &, const SolverMethod &>(),
           nb::arg("mesh"), nb::arg("components"), nb::arg("top_material"),
           nb::arg("law"), nb::arg("method") = _adaptive,
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 4>(),
           nb::keep_alive<1, 5>());

  nb::class_<DefRigInterface, Interface>(
      mod, "DefRigInterface", nb::type_slots(interface_slots))
      .def(nb::init<FFTableMesh &, SpatialDirectionSet, Material &,
                    InterfaceLaw &, const SolverMethod &>(),
           nb::arg("mesh"), nb::arg("components"), nb::arg("top_material"),
           nb::arg("law"), nb::arg("method") = _adaptive,
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 4>(),
           nb::keep_alive<1, 5>());

  nb::class_<BarrasLaw, InterfaceLaw>(mod,
                                      "BarrasLaw")
      .def(nb::init<BaseMesh &, double, double, const std::string &>(),
           nb::arg("mesh"), nb::arg("tau_max_default"),
           nb::arg("delta_c_default"), nb::arg("name") = "blaw",
           nb::keep_alive<1, 2>())
      .def("getTauMax", &BarrasLaw::getTauMax,
           nb::rv_policy::reference_internal)
      .def("getDc", &BarrasLaw::getDc, nb::rv_policy::reference_internal);

  nb::class_<LinearCoulombFrictionLaw, InterfaceLaw>(
      mod, "LinearCoulombFrictionLaw")
      .def(
          nb::init<BaseMesh &, double, double, double, double, const std::string &>(),
          nb::arg("mesh"), nb::arg("mu_s_default"), nb::arg("mu_k_default"),
          nb::arg("d_c_default"), nb::arg("char_reg_time") = 0.,
          nb::arg("name") = "lcflaw",
          nb::keep_alive<1, 2>())
      .def("getMuS", &LinearCoulombFrictionLaw::getMuS,
           nb::rv_policy::reference_internal)
      .def("getMuK", &LinearCoulombFrictionLaw::getMuK,
           nb::rv_policy::reference_internal)
      .def("getDc", &LinearCoulombFrictionLaw::getDc,
           nb::rv_policy::reference_internal)
      .def("getCharacteristicTime",
           &LinearCoulombFrictionLaw::getCharacteristicTime,
           nb::rv_policy::reference_internal);

  // ----------------------
  // LinearShearCohesiveLaw
  // ----------------------
  nb::class_<LinearShearCohesiveLaw, InterfaceLaw>(mod,
                                                   "LinearShearCohesiveLaw")
      .def(nb::init<BaseMesh &, double, double, double, const std::string &>(),
           nb::arg("mesh"), nb::arg("Gc_default"), nb::arg("tau_c_default"),
           nb::arg("tau_r_default") = 0., nb::arg("name") = "lsclaw",
           nb::keep_alive<1, 2>(),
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
           nb::rv_policy::reference_internal)
      .def("getTauc", &LinearShearCohesiveLaw::getTauc,
           nb::rv_policy::reference_internal)
      .def("getTaur", &LinearShearCohesiveLaw::getTaur,
           nb::rv_policy::reference_internal);

  // ---------------
  // RateAndStateLaw
  // ---------------
  nb::class_<RateAndStateLaw, InterfaceLaw>
      rate_and_state_law(mod, "RateAndStateLaw");

  // nested in the class, as RateAndStateLaw::EvolutionLaw in C++
  nb::enum_<RateAndStateLaw::EvolutionLaw>(rate_and_state_law, "EvolutionLaw")
      .value("AgingLaw", RateAndStateLaw::EvolutionLaw::AgingLaw)
      .value("SlipLaw", RateAndStateLaw::EvolutionLaw::SlipLaw)
      .value("SlipLawWithStrongRateWeakening",
             RateAndStateLaw::EvolutionLaw::SlipLawWithStrongRateWeakening);

  rate_and_state_law
      .def(nb::init<BaseMesh &, double, double, double, double, double, double,
                    RateAndStateLaw::EvolutionLaw, bool, double,
                    SpatialDirection, const std::string &>(),
           nb::arg("mesh"), nb::arg("a_default"), nb::arg("b_default"),
           nb::arg("Dc_default"), nb::arg("V0"), nb::arg("f0"),
           nb::arg("theta_default"),
           nb::arg("evolution_law").sig("RateAndStateLaw.EvolutionLaw.AgingLaw") =
               RateAndStateLaw::EvolutionLaw::AgingLaw,
           nb::arg("predictor_corrector") = true,
           nb::arg("plate_velocity") = 0.0,
           nb::arg("slip_direction").sig("uguca.puguca.SpatialDirection.x") = _x,
           nb::arg("name") = "rslaw",
           nb::keep_alive<1, 2>())
      .def("init", &RateAndStateLaw::init)
      .def("getTheta", &RateAndStateLaw::getTheta,
           nb::rv_policy::reference_internal)
      .def("getA", &RateAndStateLaw::getA,
           nb::rv_policy::reference_internal)
      .def("getB", &RateAndStateLaw::getB,
           nb::rv_policy::reference_internal)
      .def("getVw", &RateAndStateLaw::getVw,
           nb::rv_policy::reference_internal)
      .def("setFw", &RateAndStateLaw::setFw, nb::arg("fw"));
}

} // namespace uguca_wrappers

} // namespace uguca
