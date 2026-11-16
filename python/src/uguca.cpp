#include "uca_common.hh"
#include "static_communicator_mpi.hh"

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace uguca {

namespace uguca_wrappers {

void wrapMesh(py::module &mod);
void wrapIo(py::module &mod);
void wrapHalfSpace(py::module &mod);
void wrapInterface(py::module &mod);

} // namespace uguca_wrappers

// MPI_Op is an opaque MPI type, so Python gets this enum instead and
// it is converted to the corresponding MPI_Op when calling allReduce
enum class ReduceOperation { max, min };

static MPI_Op toMPIOp(ReduceOperation op) {
  return op == ReduceOperation::max ? MPI_MAX : MPI_MIN;
}

PYBIND11_MODULE(puguca, mod) {
  mod.doc() = "python module of uguca";

  py::enum_<SolverMethod>(mod, "SolverMethod")
      .value("static", SolverMethod::_static)
      .value("quasi_dynamic", SolverMethod::_quasi_dynamic)
      .value("dynamic", SolverMethod::_dynamic)
      .value("adaptive", SolverMethod::_adaptive)
      .export_values();

  py::enum_<SpatialDirection>(mod, "SpatialDirection")
      .value("x", SpatialDirection::_x)
      .value("y", SpatialDirection::_y)
      .value("z", SpatialDirection::_z)
      .value("spatial_dir_count", SpatialDirection::_spatial_dir_count)
      .export_values();

  py::enum_<ReduceOperation>(mod, "ReduceOperation")
      .value("MPI_MAX", ReduceOperation::max)
      .value("MPI_MIN", ReduceOperation::min)
      .export_values();

  py::class_<StaticCommunicatorMPI,
             std::unique_ptr<StaticCommunicatorMPI, py::nodelete>>(
      mod, "StaticCommunicatorMPI")
      .def_static("getInstance", &StaticCommunicatorMPI::getInstance,
                  py::return_value_policy::reference)
      .def("whoAmI", &StaticCommunicatorMPI::whoAmI)
      .def("getNbProc", &StaticCommunicatorMPI::getNbProc)
      .def("getRoot", &StaticCommunicatorMPI::getRoot)
      .def("barrier", &StaticCommunicatorMPI::barrier)
      .def("finalize", &StaticCommunicatorMPI::finalize)
      .def("allReduce",
           [](StaticCommunicatorMPI &self, double value, ReduceOperation op) {
             double result = 0.;
             self.allReduce(&value, &result, 1, toMPIOp(op));
             return result;
           }, py::arg("value"), py::arg("op"));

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
