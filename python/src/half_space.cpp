#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>

#include "half_space.hh"
#include "material.hh"
#include "uca_fftable_mesh.hh"

namespace nb = nanobind;

namespace uguca {

namespace uguca_wrappers {

using namespace nb::literals;

// lets Python classes derive from HalfSpace and implement its pure virtual method
class PyHalfSpace : public HalfSpace {
public:
  NB_TRAMPOLINE(HalfSpace, 1); // 1 = number of virtual methods overridable from Python

  void computeStressFourierCoeff(bool predicting = false,
                                 bool correcting = false,
                                 SolverMethod sm = _dynamic,
                                 unsigned int ts_factor = 1) override {
    NB_OVERRIDE_PURE(computeStressFourierCoeff, predicting, correcting, sm,
                     ts_factor);
  }
};

void wrapHalfSpace(nb::module_ & mod) {

  nb::class_<Material>(mod, "Material")
      .def(nb::init<double, double, double, bool>(), "E"_a, "nu"_a, "rho"_a,
           "pstress"_a = false)
      .def("getCp", &Material::getCp)
      .def("getCs", &Material::getCs)
      .def("getCr", &Material::getCr)
      .def("readPrecomputedKernels", &Material::readPrecomputedKernels,
           nb::arg("path").sig("...") = global_kernel_path);

  nb::class_<HalfSpace, PyHalfSpace>(mod, "HalfSpace")
      .def(nb::init<Material &, FFTableMesh &, int, SpatialDirectionSet,
                    const std::string &>(),
           nb::arg("material"), nb::arg("mesh"), nb::arg("side_factor"),
           nb::arg("components"), nb::arg("name") = "half_space",
           nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def("getDisp", nb::overload_cast<bool>(&HalfSpace::getDisp, nb::const_),
           nb::arg("predicting") = false, nb::rv_policy::reference_internal)
      .def("getVelo", nb::overload_cast<bool>(&HalfSpace::getVelo, nb::const_),
           nb::arg("predicting") = false, nb::rv_policy::reference_internal);
}

} // namespace uguca_wrappers

} // namespace uguca