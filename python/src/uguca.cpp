#include "uca_common.hh"
#include "static_communicator_mpi.hh"

#include <nanobind/nanobind.h>

namespace nb = nanobind;

namespace uguca {

namespace uguca_wrappers {

void wrapMesh(nb::module_ & mod);
void wrapIo(nb::module_ & mod);
void wrapHalfSpace(nb::module_ & mod);
void wrapInterface(nb::module_ & mod);

} // namespace uguca_wrappers

// MPI_Op is an opaque MPI type, so Python gets this enum instead and
// it is converted to the corresponding MPI_Op when calling allReduce
enum class ReduceOperation { max, min };

static MPI_Op toMPIOp(ReduceOperation op) {
  return op == ReduceOperation::max ? MPI_MAX : MPI_MIN;
}

NB_MODULE(puguca, mod) {
  mod.doc() = "python module of uguca";

  nb::enum_<SolverMethod>(mod, "SolverMethod")
      .value("static", SolverMethod::_static)
      .value("quasi_dynamic", SolverMethod::_quasi_dynamic)
      .value("dynamic", SolverMethod::_dynamic)
      .value("adaptive", SolverMethod::_adaptive)
      .export_values();

  // is_arithmetic: the values behave as integers (IntEnum), so that sets such
  // as {x, y} convert to SpatialDirectionSet (std::set<int>)
  nb::enum_<SpatialDirection>(mod, "SpatialDirection", nb::is_arithmetic())
      .value("x", SpatialDirection::_x)
      .value("y", SpatialDirection::_y)
      .value("z", SpatialDirection::_z)
      .value("spatial_dir_count", SpatialDirection::_spatial_dir_count)
      .export_values();

  nb::enum_<ReduceOperation>(mod, "ReduceOperation")
      .value("MPI_MAX", ReduceOperation::max)
      .value("MPI_MIN", ReduceOperation::min)
      .export_values();

  // singleton: Python only gets references to it and never deletes it
  nb::class_<StaticCommunicatorMPI>(mod, "StaticCommunicatorMPI")
      .def_static("getInstance", &StaticCommunicatorMPI::getInstance,
                  nb::rv_policy::reference)
      .def("whoAmI", &StaticCommunicatorMPI::whoAmI)
      .def("getNbProc", &StaticCommunicatorMPI::getNbProc)
      .def("getRoot", &StaticCommunicatorMPI::getRoot)
      .def("barrier", &StaticCommunicatorMPI::barrier)
      .def("finalize", &StaticCommunicatorMPI::finalize)
      .def("allReduce", [](StaticCommunicatorMPI & self, double value, ReduceOperation op) {
             double result = 0.;
             self.allReduce(&value, &result, 1, toMPIOp(op));
             return result; }, nb::arg("value"), nb::arg("op"));

  // Add submodules
  auto mesh_mod = mod.def_submodule("mesh", "mesh submodule");
  uguca_wrappers::wrapMesh(mesh_mod);

  auto module_io = mod.def_submodule("io", "io submodule");
  uguca_wrappers::wrapIo(module_io);

  auto module_half_space =
      mod.def_submodule("half_space", "half_space submodule");
  uguca_wrappers::wrapHalfSpace(module_half_space);

  auto module_interface = mod.def_submodule("interface", "interface submodule");
  uguca_wrappers::wrapInterface(module_interface);
}

} // namespace uguca
