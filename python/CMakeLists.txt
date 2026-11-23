set(PUGUCA_SRCS
  src/uguca.cpp
  src/half_space.cpp
  src/interface.cpp
  src/io.cpp
  src/mesh.cpp
)

# STABLE_ABI: the module works with every Python >= 3.12, not only the one used to build it
nanobind_add_module(puguca STABLE_ABI ${PUGUCA_SRCS})

target_link_libraries(puguca PUBLIC uguca)

set_target_properties(puguca PROPERTIES
  DEBUG_POSTFIX ""
  LIBRARY_OUTPUT_DIRECTORY uguca)

file(COPY uguca DESTINATION ${CMAKE_CURRENT_BINARY_DIR})
file(COPY pyproject.toml DESTINATION ${CMAKE_CURRENT_BINARY_DIR})

# type hints (.pyi stubs) for editors, generated from the compiled module after each build
nanobind_add_stub(puguca_stub
  MODULE uguca.puguca
  RECURSIVE
  PYTHON_PATH ${CMAKE_CURRENT_BINARY_DIR}
  OUTPUT_PATH ${CMAKE_CURRENT_BINARY_DIR}/uguca
  OUTPUT puguca/__init__.pyi
         puguca/mesh.pyi
         puguca/io.pyi
         puguca/half_space.pyi
         puguca/interface.pyi
  DEPENDS puguca)
