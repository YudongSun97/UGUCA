#include <iostream>
#include <pybind11/functional.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl_bind.h>

#include "cast.hh"

#include "fftable_nodal_field.hh"
#include "nodal_field.hh"
#include "uca_base_mesh.hh"
#include "uca_common.hh"
#include "uca_distributed_fftable_mesh.hh"
#include "uca_fftable_mesh.hh"
#include "uca_simple_mesh.hh"

namespace py = pybind11;

namespace uguca {

namespace uguca_wrappers {

using namespace py::literals;

void wrapMesh(py::module &mod) {
  py::class_<BaseMesh, std::shared_ptr<BaseMesh>>(mod, "BaseMesh")
      .def("getLocalCoords", [](BaseMesh &self) {
        py::array ret = py::cast(self.getLocalCoords().getStorage());
        return ret;
      })
      .def("getNbLocalNodes", &BaseMesh::getNbLocalNodes)
      .def("getNbGlobalNodes", &BaseMesh::getNbGlobalNodes)
      .def("getNbLocalNodesAlloc", &BaseMesh::getNbLocalNodesAlloc)
      .def("getRoot", &BaseMesh::getRoot);

  py::class_<FFTableMesh, BaseMesh, std::shared_ptr<FFTableMesh>>(
      mod, "FFTableMesh")
      .def("getNbGlobalNodes",
           py::overload_cast<>(&FFTableMesh::getNbGlobalNodes, py::const_))
      .def("getNbGlobalNodes",
           py::overload_cast<int>(&FFTableMesh::getNbGlobalNodes, py::const_),
           py::arg("d"));

  py::class_<DistributedFFTableMesh, FFTableMesh,
             std::shared_ptr<DistributedFFTableMesh>>(mod,
                                                      "DistributedFFTableMesh");

  py::class_<SimpleMesh, DistributedFFTableMesh, std::shared_ptr<SimpleMesh>>(
      mod, "SimpleMesh")
      .def(py::init<double, int>(), py::arg("Lx"), py::arg("Nx"))
      .def(py::init<double, int, double, int>(), py::arg("Lx"), py::arg("Nx"),
           py::arg("Lz"), py::arg("Nz"));

  py::class_<NodalField, std::shared_ptr<NodalField>>(mod, "NodalField")
      .def(py::init<BaseMesh &, std::set<int>, const std::string &>(),
           py::arg("mesh"), py::arg("components") = std::set<int>{_x}, py::arg("name") = "unnamed",
           py::keep_alive<1, 2>())
      .def("setAllValuesTo", &NodalField::setAllValuesTo, py::arg("value"), py::arg("d") = -1)
      .def(
          "array",
          [](NodalField &self) {
            auto sizes = self.getDataSize();
            auto nb_comp = sizes.size();

            std::vector<size_t> shapes;
            std::vector<size_t> strides;

            if (nb_comp == 1) {
              shapes = {sizes[0]};
              strides = {sizeof(double)};
            } else if (nb_comp > 1) {
              shapes  = {nb_comp, sizes[0]};
              strides = {sizes[0] * sizeof(double), sizeof(double)};
            }

            py::array a(std::move(shapes), std::move(strides),
                        self.getInternalData(), 
                        py::cast(self, py::return_value_policy::reference));

            return a;
          });

  py::class_<FFTableNodalField, NodalField, std::shared_ptr<FFTableNodalField>>(
      mod, "FFTableNodalField")
      .def(py::init<const std::string &>(), py::arg("name") = "unnamed");
}

} // namespace uguca_wrappers

} // namespace uguca
