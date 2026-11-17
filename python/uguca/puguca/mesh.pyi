"""
mesh submodule
"""

from __future__ import annotations
import numpy
import typing

__all__: list[str] = [
    "BaseMesh",
    "DistributedFFTableMesh",
    "FFTableMesh",
    "FFTableNodalField",
    "NodalField",
    "SimpleMesh",
]

class BaseMesh:
    def getLocalCoords(self) -> numpy.ndarray: ...
    def getNbGlobalNodes(self) -> int: ...
    def getNbLocalNodes(self) -> int: ...
    def getNbLocalNodesAlloc(self) -> int: ...
    def getRoot(self) -> int: ...

class FFTableMesh(BaseMesh):
    @typing.overload
    def getNbGlobalNodes(self) -> int: ...
    @typing.overload
    def getNbGlobalNodes(self, d: int) -> int: ...

class DistributedFFTableMesh(FFTableMesh):
    pass

class SimpleMesh(DistributedFFTableMesh):
    @typing.overload
    def __init__(self, Lx: float, Nx: int) -> None: ...
    @typing.overload
    def __init__(self, Lx: float, Nx: int, Lz: float, Nz: int) -> None: ...

class NodalField:
    def __init__(
        self, mesh: BaseMesh, components: set[int] = {0}, name: str = "unnamed"
    ) -> None: ...
    def array(self) -> numpy.ndarray: ...
    def setAllValuesTo(self, value: float, d: int = -1) -> None: ...

class FFTableNodalField(NodalField):
    def __init__(self, name: str = "unnamed") -> None: ...
