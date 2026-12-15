#include <nanobind/nanobind.h>
#include <nanobind/trampoline.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>

#include <fstream>
#include <optional>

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

// default folder of the precomputed kernels: the kernels installed with the Python package, next
// to this module (pip install, uv add), or else the source folder (manual CMake build), found
// when the kernels are read and not when the module is compiled
static std::string defaultKernelPath() {
  std::string module_file =
      nb::cast<std::string>(nb::module_::import_("uguca.puguca").attr("__file__"));
  std::string package_kernels = module_file.substr(0, module_file.find_last_of('/') + 1) + "kernels/";
  if (std::ifstream(package_kernels + "h22.txt").good())
    return package_kernels;
  return global_kernel_path;
}

void wrapHalfSpace(nb::module_ & mod) {

  nb::class_<Material>(mod, "Material")
      .def(nb::init<double, double, double, bool>(), "E"_a, "nu"_a, "rho"_a,
           "pstress"_a = false)
      .def("getCp", &Material::getCp)
      .def("getCs", &Material::getCs)
      .def("getCr", &Material::getCr)
      .def(
          "readPrecomputedKernels",
          [](Material & self, std::optional<std::string> path) {
            self.readPrecomputedKernels(path ? *path : defaultKernelPath());
          },
          nb::arg("path") = nb::none());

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