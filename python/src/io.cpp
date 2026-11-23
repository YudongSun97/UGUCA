#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "uca_base_io.hh"
#include "uca_common.hh"
#include "uca_dumper.hh"
#include "uca_restart.hh"

namespace nb = nanobind;

namespace uguca {

namespace uguca_wrappers {

using namespace nb::literals;

void wrapIo(nb::module_ & mod) {

  nb::enum_<BaseIO::Format>(mod, "Format")
      .value("ASCII", BaseIO::Format::ASCII)
      .value("CSV", BaseIO::Format::CSV)
      .value("Binary", BaseIO::Format::Binary);

  nb::class_<BaseIO>(mod, "BaseIO")
      .def("initIO", &BaseIO::initIO, nb::arg("bname"), nb::arg("path"),
           nb::arg("format") = BaseIO::Format::ASCII)
      .def("load", &BaseIO::load, nb::arg("step"))
      .def("dump", &BaseIO::dump, nb::arg("step"), nb::arg("time") = 0.);

  nb::class_<Dumper, BaseIO>(mod, "Dumper")
      .def("initDump", &Dumper::initDump, nb::arg("bname"), nb::arg("path"),
           nb::arg("format") = BaseIO::Format::ASCII)
      .def("registerDumpField", &Dumper::registerDumpField,
           nb::arg("field_name"))
      .def("registerDumpFields", &Dumper::registerDumpFields,
           nb::arg("field_names"), nb::arg("delim") = ',')
      .def("dump", &Dumper::dump, nb::arg("step"), nb::arg("time"));

  nb::class_<Restart, BaseIO>(mod, "Restart")
      .def(nb::init<const std::string &, const std::string &,
                    const BaseIO::Format>(),
           nb::arg("bname"), nb::arg("path"),
           nb::arg("format") = BaseIO::Format::ASCII)
      .def(nb::init<const Restart &>(), nb::arg("other"), nb::keep_alive<1, 2>());
}

} // namespace uguca_wrappers

} // namespace uguca
