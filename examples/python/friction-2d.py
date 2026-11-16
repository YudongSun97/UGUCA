import sys
sys.path.append('../../build/python/')

import uguca as ug
import numpy as np

# communicator for parallel simulation
comm = ug.StaticCommunicatorMPI.getInstance()
world_rank = comm.whoAmI()

# parameters (from friction_2d_example.in)
sim_name = 'friction_2d_example'
length = 1.
nb_elements = 1024
shear_load_rate = 1e10  # way too fast, just illustration
normal_load = -5e6
mus_default = 0.8
muk_default = 0.2
dc = 1e-5
mus_ampl = 0.15
duration = 2.3e-4
tsf = 0.4
dyn_velo_threshold = 1  # quasi-dynamic: no real gain here, just for demonstration
dump_fields = 'cohesion,top_disp,top_velo,mu_s'
nb_dumps = 200

# mesh
mesh = ug.mesh.SimpleMesh(Lx=length, Nx=nb_elements)

# constitutive interface law
law = ug.interface.LinearCoulombFrictionLaw(mesh, mus_default, muk_default, dc)

# materials
top_mat = ug.half_space.Material(7e9, 0.33, 2000)
top_mat.readPrecomputedKernels()

# interface
interface = ug.interface.UnimatShearInterface(mesh, {ug.x, ug.y},top_mat, law)

# time step
time_step = tsf * interface.getStableTimeStep()
nb_time_steps = int(duration / time_step)
interface.setTimeStep(time_step)

# heterogeneity in system: "random" strength
coords = mesh.getLocalCoords()
x = coords[0, :]
mus = law.getMuS().array()
mus[:] = mus_default + mus_ampl * (1.0 * np.sin(2 * x * np.pi)
                                   + 0.5 * np.cos(12 * x * np.pi)
                                   + 0.7 * np.sin(18 * x * np.pi))
mus_min = mus.min(initial=np.inf)
if world_rank == 0:
    print(f"min mu_s: {mus_min}")

# external loading
load = interface.getLoad().array()
load[0, :] = mus_min * abs(normal_load)
load[1, :] = normal_load

# initialization
interface.init()

# dumping
interface.initDump(sim_name, '.')
interface.registerDumpFields(dump_fields)
interface.dump(0, 0)
dump_int = max(1, nb_time_steps // nb_dumps)

# quasi-dynamic
dynamic_step = False
velo = interface.getTop().getVelo().array()

# time stepping
for s in range(1, nb_time_steps + 1):
    if world_rank == 0:
        print(f"s={s}/{nb_time_steps}", end='\r', flush=True)

    load[0, :] = mus_min * abs(normal_load) + s * time_step * shear_load_rate

    # switch between quasi-dynamic and dynamic
    # all ranks must take the same decision: use the maximum over all ranks
    max_velo = comm.allReduce(velo[0, :].max(initial=0.), ug.MPI_MAX)
    if max_velo > dyn_velo_threshold:
        if not dynamic_step and world_rank == 0:
            print(f"quasi-dynamic -> dynamic (s={s})")
        dynamic_step = True
        interface.advanceTimeStep(ug.dynamic)
    else:
        if dynamic_step and world_rank == 0:
            print(f"dynamic -> quasi-dynamic (s={s})")
        dynamic_step = False
        interface.advanceTimeStep(ug.quasi_dynamic)

    # dump
    if s % dump_int == 0:
        interface.dump(s, s * time_step)

comm.finalize()