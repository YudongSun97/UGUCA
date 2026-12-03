import sys

sys.path.append('../../build/python/')

import uguca as ug
import numpy as np


class CustomLaw(ug.interface.InterfaceLaw):
    """Linear slip-weakening cohesive law written in Python.

    Same behaviour as the C++ BarrasLaw.
    """

    def __init__(self, mesh, tau_max, delta_c):
        super().__init__(mesh)
        self.tau_max = np.full(mesh.getNbLocalNodesAlloc(), tau_max)
        self.delta_c = np.full(mesh.getNbLocalNodesAlloc(), delta_c)
        self.gap = ug.mesh.NodalField(mesh, {ug.x, ug.y})

    def computeCohesiveForces(self, predicting, ts_factor):
        cohesion = self.getCohesion().array()
        interface = self.getInterface()

        # find current gap
        interface.computeGap(self.gap, predicting)
        gap_norm = np.linalg.norm(self.gap.array(), axis=0)

        # find forces needed to close normal gap
        interface.closingNormalGapForce(self.getCohesion(), predicting, ts_factor)

        # find force needed to maintain shear gap
        interface.maintainShearGapForce(self.getCohesion())

        # get norm of shear cohesion
        shear_trac_norm = np.abs(cohesion[0, :])

        # cohesion[1] > 0 is an adhesive force, < 0 is a contact pressure
        strength = self.tau_max * np.maximum(0.0, 1.0 - gap_norm / self.delta_c)
        cohesion[1, :] = np.minimum(cohesion[1, :], strength)

        # maximal shear cohesive force given by strength,
        # keep orientation of shear force
        alpha = np.minimum(1.0, np.abs(strength / shear_trac_norm))
        cohesion[0, :] *= alpha


# communicator for parallel simulation
comm = ug.StaticCommunicatorMPI.getInstance()
world_rank = comm.whoAmI()

# parameters (same as fracture_2d_example.in, but with a law written in Python)
sim_name = 'custom_law_example'
length = 1.0
nb_elements = 1024
shear_load = 2e6
normal_load = 1e6
tau_max = 3.5e6
delta_c = 2e-5
a0 = 0.05
duration = 2.6e-4
tsf = 0.2
dump_fields = 'cohesion,top_disp,bot_disp'
nb_dumps = 200

# mesh
mesh = ug.mesh.SimpleMesh(Lx=length, Nx=nb_elements)

# constitutive interface law, written in Python
law = CustomLaw(mesh, tau_max=tau_max, delta_c=delta_c)

# materials
top_mat = ug.half_space.Material(7e9, 0.33, 2000)
top_mat.readPrecomputedKernels()
bot_mat = ug.half_space.Material(5e9, 0.25, 1200)
bot_mat.readPrecomputedKernels()

# interface
interface = ug.interface.BimatInterface(mesh, {ug.x, ug.y}, top_mat, bot_mat, law)

# external loading
interface.getLoad().setAllValuesTo(shear_load, 0)
interface.getLoad().setAllValuesTo(normal_load, 1)

# time step
time_step = tsf * interface.getStableTimeStep()
nb_time_steps = int(duration / time_step)
interface.setTimeStep(time_step)

# initialization
interface.init()

# heterogeneity for nucleation: decreased strength
coords = mesh.getLocalCoords()
law.tau_max[np.abs(coords[0, :] - length / 2.0) < a0 / 2.0] = 0.0

# dumping
interface.initDump(sim_name, '.')
interface.registerDumpFields(dump_fields)
interface.dump(0, 0)
dump_int = max(1, nb_time_steps // nb_dumps)

# time stepping
for s in range(1, nb_time_steps + 1):
    if world_rank == 0:
        print(f"s={s}/{nb_time_steps}", end='\r', flush=True)

    # time integration (calls CustomLaw.computeCohesiveForces)
    interface.advanceTimeStep()

    # dump
    if s % dump_int == 0:
        interface.dump(s, s * time_step)

comm.finalize()
