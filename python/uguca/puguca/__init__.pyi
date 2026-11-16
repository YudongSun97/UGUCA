"""
python module of uguca
"""

from __future__ import annotations
import typing
from . import mesh
from . import io
from . import half_space
from . import interface

__all__: list[str] = [
    "MPI_MAX",
    "MPI_MIN",
    "ReduceOperation",
    "SolverMethod",
    "SpatialDirection",
    "StaticCommunicatorMPI",
    "adaptive",
    "dynamic",
    "half_space",
    "interface",
    "io",
    "mesh",
    "quasi_dynamic",
    "spatial_dir_count",
    "static",
    "x",
    "y",
    "z",
]

class SolverMethod:
    """
    Members:

      static

      quasi_dynamic

      dynamic

      adaptive
    """

    __members__: typing.ClassVar[dict[str, SolverMethod]]
    adaptive: typing.ClassVar[SolverMethod]
    dynamic: typing.ClassVar[SolverMethod]
    quasi_dynamic: typing.ClassVar[SolverMethod]
    static: typing.ClassVar[SolverMethod]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: int) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: int) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class SpatialDirection:
    """
    Members:

      x

      y

      z

      spatial_dir_count
    """

    __members__: typing.ClassVar[dict[str, SpatialDirection]]
    spatial_dir_count: typing.ClassVar[SpatialDirection]
    x: typing.ClassVar[SpatialDirection]
    y: typing.ClassVar[SpatialDirection]
    z: typing.ClassVar[SpatialDirection]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: int) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: int) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class ReduceOperation:
    """
    Members:

      MPI_MAX

      MPI_MIN
    """

    MPI_MAX: typing.ClassVar[ReduceOperation]
    MPI_MIN: typing.ClassVar[ReduceOperation]
    __members__: typing.ClassVar[dict[str, ReduceOperation]]
    def __eq__(self, other: typing.Any) -> bool: ...
    def __getstate__(self) -> int: ...
    def __hash__(self) -> int: ...
    def __index__(self) -> int: ...
    def __init__(self, value: int) -> None: ...
    def __int__(self) -> int: ...
    def __ne__(self, other: typing.Any) -> bool: ...
    def __repr__(self) -> str: ...
    def __setstate__(self, state: int) -> None: ...
    def __str__(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def value(self) -> int: ...

class StaticCommunicatorMPI:
    @staticmethod
    def getInstance() -> StaticCommunicatorMPI: ...
    def allReduce(self, value: float, op: ReduceOperation) -> float: ...
    def barrier(self) -> None: ...
    def finalize(self) -> None: ...
    def getNbProc(self) -> int: ...
    def getRoot(self) -> int: ...
    def whoAmI(self) -> int: ...

MPI_MAX: ReduceOperation
MPI_MIN: ReduceOperation
adaptive: SolverMethod
dynamic: SolverMethod
quasi_dynamic: SolverMethod
spatial_dir_count: SpatialDirection
static: SolverMethod
x: SpatialDirection
y: SpatialDirection
z: SpatialDirection
