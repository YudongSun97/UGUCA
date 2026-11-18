"""
interface submodule
"""

from __future__ import annotations
import typing
import uguca.puguca
import uguca.puguca.half_space
import uguca.puguca.io
import uguca.puguca.mesh

__all__: list[str] = [
    "BarrasLaw",
    "BimatInterface",
    "DefRigInterface",
    "Interface",
    "InterfaceLaw",
    "LinearCoulombFrictionLaw",
    "LinearShearCohesiveLaw",
    "RateAndStateLaw",
    "UnimatShearInterface",
]

class Interface(uguca.puguca.io.Dumper):
    def advanceTimeStep(
        self,
        solver_method: uguca.puguca.SolverMethod = uguca.puguca.SolverMethod.dynamic,
        ts_factor: int = 1,
    ) -> None: ...
    def closingNormalGapForce(
        self,
        close_force: uguca.puguca.mesh.NodalField,
        predicting: bool = False,
        ts_factor: int = 1,
    ) -> None: ...
    def computeGap(
        self, gap: uguca.puguca.mesh.NodalField, predicting: bool = False
    ) -> None: ...
    def getBot(self) -> uguca.puguca.half_space.HalfSpace: ...
    def getCohesion(self) -> uguca.puguca.mesh.NodalField: ...
    def getLoad(self) -> uguca.puguca.mesh.NodalField: ...
    def getStableTimeStep(self) -> float: ...
    def getTop(self) -> uguca.puguca.half_space.HalfSpace: ...
    def init(self, velocity_initial_conditions: bool = False) -> None: ...
    def initPredictorCorrector(self, iterations: int = 1) -> None: ...
    def maintainShearGapForce(self, arg0: uguca.puguca.mesh.NodalField) -> None: ...
    def registerToRestart(self, restart: uguca.puguca.io.Restart) -> None: ...
    def setTimeStep(self, arg0: float) -> None: ...

class InterfaceLaw:
    def __init__(self, mesh: uguca.puguca.mesh.BaseMesh) -> None: ...
    def computeCohesiveForces(
        self, predicting: bool = False, ts_factor: int = 1
    ) -> None: ...
    def getCohesion(self) -> uguca.puguca.mesh.NodalField: ...
    def getInterface(self) -> Interface: ...
    def getMesh(self) -> uguca.puguca.mesh.BaseMesh: ...

class BimatInterface(Interface):
    def __init__(
        self,
        mesh: uguca.puguca.mesh.FFTableMesh,
        components: set[int],
        top_material: uguca.puguca.half_space.Material,
        bot_material: uguca.puguca.half_space.Material,
        law: InterfaceLaw,
        method: uguca.puguca.SolverMethod = uguca.puguca.SolverMethod.adaptive,
    ) -> None: ...

class UnimatShearInterface(Interface):
    def __init__(
        self,
        mesh: uguca.puguca.mesh.FFTableMesh,
        components: set[int],
        top_material: uguca.puguca.half_space.Material,
        law: InterfaceLaw,
        method: uguca.puguca.SolverMethod = uguca.puguca.SolverMethod.adaptive,
    ) -> None: ...

class DefRigInterface(Interface):
    def __init__(
        self,
        mesh: uguca.puguca.mesh.FFTableMesh,
        components: set[int],
        top_material: uguca.puguca.half_space.Material,
        law: InterfaceLaw,
        method: uguca.puguca.SolverMethod = uguca.puguca.SolverMethod.adaptive,
    ) -> None: ...

class BarrasLaw(InterfaceLaw):
    def __init__(
        self,
        mesh: uguca.puguca.mesh.BaseMesh,
        tau_max_default: float,
        delta_c_default: float,
        name: str = "blaw",
    ) -> None: ...
    def getDc(self) -> uguca.puguca.mesh.NodalField: ...
    def getTauMax(self) -> uguca.puguca.mesh.NodalField: ...

class LinearCoulombFrictionLaw(InterfaceLaw):
    def __init__(
        self,
        mesh: uguca.puguca.mesh.BaseMesh,
        mu_s_default: float,
        mu_k_default: float,
        d_c_default: float,
        char_reg_time: float = 0.0,
        name: str = "lcflaw",
    ) -> None: ...
    def getCharacteristicTime(self) -> uguca.puguca.mesh.NodalField: ...
    def getDc(self) -> uguca.puguca.mesh.NodalField: ...
    def getMuK(self) -> uguca.puguca.mesh.NodalField: ...
    def getMuS(self) -> uguca.puguca.mesh.NodalField: ...

class LinearShearCohesiveLaw(InterfaceLaw):
    def __init__(
        self,
        mesh: uguca.puguca.mesh.BaseMesh,
        Gc_default: float,
        tau_c_default: float,
        tau_r_default: float = 0.0,
        name: str = "lsclaw",
    ) -> None:
        """
        Linear shear cohesive law.

        Args:
            mesh (BaseMesh): Mesh object.
            Gc_default (float): Cohesive energy.
            tau_c_default (float): Cohesive strength.
            tau_r_default (float): Residual strength.
            name (str): Name of the law.
        """

    def getGc(self) -> uguca.puguca.mesh.NodalField: ...
    def getTauc(self) -> uguca.puguca.mesh.NodalField: ...
    def getTaur(self) -> uguca.puguca.mesh.NodalField: ...

class RateAndStateLaw(InterfaceLaw):
    class EvolutionLaw:
        """
        Members:

          AgingLaw

          SlipLaw

          SlipLawWithStrongRateWeakening
        """

        AgingLaw: typing.ClassVar[RateAndStateLaw.EvolutionLaw]
        SlipLaw: typing.ClassVar[RateAndStateLaw.EvolutionLaw]
        SlipLawWithStrongRateWeakening: typing.ClassVar[RateAndStateLaw.EvolutionLaw]
        __members__: typing.ClassVar[dict[str, RateAndStateLaw.EvolutionLaw]]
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

    def __init__(
        self,
        mesh: uguca.puguca.mesh.BaseMesh,
        a_default: float,
        b_default: float,
        Dc_default: float,
        V0: float,
        f0: float,
        theta_default: float,
        evolution_law: RateAndStateLaw.EvolutionLaw = RateAndStateLaw.EvolutionLaw.AgingLaw,
        predictor_corrector: bool = True,
        plate_velocity: float = 0.0,
        slip_direction: uguca.puguca.SpatialDirection = uguca.puguca.SpatialDirection.x,
        name: str = "rslaw",
    ) -> None: ...
    def getA(self) -> uguca.puguca.mesh.NodalField: ...
    def getB(self) -> uguca.puguca.mesh.NodalField: ...
    def getTheta(self) -> uguca.puguca.mesh.NodalField: ...
    def getVw(self) -> uguca.puguca.mesh.NodalField: ...
    def init(self) -> None: ...
    def setFw(self, fw: float) -> None: ...
