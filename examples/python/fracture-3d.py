import sys
sys.path.append('../../build/python/')
import uguca as ug
import numpy as np

# communicator for parallel simulation
comm = ug.StaticCommunicatorMPI.getInstance()
world_rank = comm.whoAmI()

# parameters (from fracture_3d_example.in)
sim_name = 'fracture_3d_example'
x_length = 0.25
z_length = 0.25
nb_x_elements = 128
nb_z_elements = 128
normal_load = 1e6
a0 = 0.05
duration = 4.5e-4
tsf = 0.3
dump_fields = 'cohesion,top_disp'
nb_dumps = 60

# mesh
mesh = ug.mesh.SimpleMesh(Lx=x_length, Nx=nb_x_elements,
                         Lz=z_length, Nz=nb_z_elements)

# interface law
law = ug.interface.BarrasLaw(mesh, 1.2e6, 2e-5)

# materials
top_mat = ug.half_space.Material(3e9, 0.25, 1500)
top_mat.readPrecomputedKernels()

# interface
interface = ug.interface.DefRigInterface(mesh, {ug.x, ug.y, ug.z}, top_mat, law)

# external loading
loads = interface.getLoad().array()
loads[1, :] = normal_load

# time step
time_step = tsf * interface.getStableTimeStep()
nb_time_steps = int(duration / time_step)
interface.setTimeStep(time_step)

# initialization
interface.init()

# decreased strength for nucleation
coords = mesh.getLocalCoords()
tau_max = law.getTauMax().array()
tau_max[(np.abs(coords[0, :] - x_length / 2.) < a0 / 2.) &
        (np.abs(coords[2, :] - z_length / 2.) < a0 / 2.)] = 0.

# dumping
interface.initDump(sim_name, '.')
interface.registerDumpFields(dump_fields)
interface.dump(0, 0)
dump_int = max(1, nb_time_steps // nb_dumps)

# time stepping
for s in range(1, nb_time_steps + 1):
    if world_rank == 0:
        print(f"s={s}/{nb_time_steps}", end='\r', flush=True)

    # time integration
    interface.advanceTimeStep()

    # dump
    if s % dump_int == 0:
        interface.dump(s, s * time_step)

comm.finalize()