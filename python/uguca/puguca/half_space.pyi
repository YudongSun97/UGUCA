"""
half_space submodule
"""

from __future__ import annotations
import uguca.puguca.mesh

__all__: list[str] = ["HalfSpace", "Material"]

class Material:
    def __init__(
        self, E: float, nu: float, rho: float, pstress: bool = False
    ) -> None: ...
    def getCp(self) -> float: ...
    def getCr(self) -> float: ...
    def getCs(self) -> float: ...
    def readPrecomputedKernels(
        self,
        path: str = "/home/arenjifo/Nextcloud/Earthquake_project/Repos/uguca/kernels/",
    ) -> None: ...

class HalfSpace:
    def __init__(
        self,
        material: Material,
        mesh: uguca.puguca.mesh.FFTableMesh,
        side_factor: int,
        components: set[int],
        name: str = "half_space",
    ) -> None: ...
    def getDisp(
        self, predicting: bool = False
    ) -> uguca.puguca.mesh.FFTableNodalField: ...
    def getVelo(self, predicting: bool = False) -> uguca.puguca.mesh.NodalField: ...
