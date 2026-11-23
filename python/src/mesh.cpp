#include <algorithm>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/set.h>
#include <nanobind/stl/string.h>

#include "fftable_nodal_field.hh"
#include "nodal_field.hh"
#include "uca_base_mesh.hh"
#include "uca_common.hh"
#include "uca_distributed_fftable_mesh.hh"
#include "uca_fftable_mesh.hh"
#include "uca_simple_mesh.hh"

namespace nb = nanobind;

namespace uguca {

namespace uguca_wrappers {

using namespace nb::literals;

using NumpyArray = nb::ndarray<nb::numpy, double>;

void wrapMesh(nb::module_ & mod) {
  nb::class_<BaseMesh>(mod, "BaseMesh")
      // returns a copy of the coordinates, shape (dim, nb_local_nodes)
      .def("getLocalCoords", [](BaseMesh & self) {
        auto & storage = self.getLocalCoords().getStorage();
        size_t dim = storage.size();
        size_t nb_nodes = dim > 0 ? storage[0].size() : 0;

        double * data = new double[dim * nb_nodes];
        for (size_t d = 0; d < dim; ++d)
          std::copy(storage[d].begin(), storage[d].end(), data + d * nb_nodes);

        // the capsule frees the copy when the NumPy array is deleted
        nb::capsule owner(data, [](void * p) noexcept { delete[] (double *)p; });
        return NumpyArray(data, {dim, nb_nodes}, owner);
      })
      .def("getNbLocalNodes", &BaseMesh::getNbLocalNodes)
      .def("getNbGlobalNodes", &BaseMesh::getNbGlobalNodes)
      .def("getNbLocalNodesAlloc", &BaseMesh::getNbLocalNodesAlloc)
      .def("getRoot", &BaseMesh::getRoot);

  nb::class_<FFTableMesh, BaseMesh>(mod, "FFTableMesh")
      .def("getNbGlobalNodes",
           nb::overload_cast<>(&FFTableMesh::getNbGlobalNodes, nb::const_))
      .def("getNbGlobalNodes",
           nb::overload_cast<int>(&FFTableMesh::getNbGlobalNodes, nb::const_),
           nb::arg("d"));

  nb::class_<DistributedFFTableMesh, FFTableMesh>(mod, "DistributedFFTableMesh");

  nb::class_<SimpleMesh, DistributedFFTableMesh>(mod, "SimpleMesh")
      .def(nb::init<double, int>(), nb::arg("Lx"), nb::arg("Nx"))
      .def(nb::init<double, int, double, int>(), nb::arg("Lx"), nb::arg("Nx"),
           nb::arg("Lz"), nb::arg("Nz"));

  nb::class_<NodalField>(mod, "NodalField")
      .def(nb::init<BaseMesh &, std::set<int>, const std::string &>(),
           nb::arg("mesh"), nb::arg("components") = std::set<int>{_x}, nb::arg("name") = "unnamed",
           nb::keep_alive<1, 2>())
      .def("setAllValuesTo", &NodalField::setAllValuesTo, nb::arg("value"), nb::arg("d") = -1)
      // returns a NumPy view (no copy) of the values: shape (nb_nodes,) for one
      // component, (nb_components, nb_nodes) otherwise; it keeps the field alive
      .def(
          "array",
          [](NodalField & self) {
            auto sizes = self.getDataSize();
            size_t nb_comp = sizes.size();
            size_t nb_nodes = nb_comp > 0 ? sizes[0] : 0;
            nb::handle owner = nb::find(&self);

            if (nb_comp == 1)
              return NumpyArray(self.getStorage().data(), {nb_nodes}, owner);

            return NumpyArray(self.getStorage().data(), {nb_comp, nb_nodes},
                              owner);
          });

  nb::class_<FFTableNodalField, NodalField>(mod, "FFTableNodalField")
      .def(nb::init<const std::string &>(), nb::arg("name") = "unnamed");
}

} // namespace uguca_wrappers

} // namespace uguca
