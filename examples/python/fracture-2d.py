import sys

sys.path.append('../../build/python/')
import uguca as ug
import numpy as np

# communicator for parallel simulation
comm = ug.StaticCommunicatorMPI.getInstance()
world_rank = comm.whoAmI()

# paramenters similar to fracture_2d_example.in
sim_name = 'fracture_2d_example'
length = 1.0
nb_elements = 1024
shear_load = 2e6
normal_load = 1e6
a0 = 0.05
duration = 2.6e-4
tsf = 0.2
dump_fields = 'cohesion,top_disp,bot_disp,tau_max'
nb_dumps = 200

# restart (as in fracture_2d_example.restart.in: to restart, set sim_name to
# 'fracture_2d_example_restarted' and restart_step to a step where a restart was dumped (e.g. 429))
restart_name = 'fracture_2d_example'
nb_restarts = 4
restart_step = None

# mesh
mesh = ug.mesh.SimpleMesh(Lx=length, Nx=nb_elements)

# interface law
law = ug.interface.BarrasLaw(mesh, 3.5e6, 2e-5)

# materials
top_mat = ug.half_space.Material(7e9, 0.33, 2000)
top_mat.readPrecomputedKernels()
bot_mat = ug.half_space.Material(5e9, 0.25, 1200)
bot_mat.readPrecomputedKernels()

# interface
interface = ug.interface.BimatInterface(mesh, {ug.x, ug.y}, top_mat, bot_mat, law)

# external loads
loads = interface.getLoad().array()

loads[0, :] = shear_load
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
indexes = np.abs(coords[0, :] - length / 2.0) < a0 / 2.0
tau_max[indexes] = 0.0

# dumping
interface.initDump(sim_name, '.')
interface.registerDumpFields(dump_fields)
dump_int = max(1, nb_time_steps // nb_dumps)
# setup of restart to dump
restart = ug.io.Restart(sim_name, '.')
interface.registerToRestart(restart)
restart_int = max(1, nb_time_steps // nb_restarts)

# time stepping
s_start = 1

# check if restart from file is required
if restart_step is not None:
    s_start = restart_step
    # different from dumper not to overwrite it
    restart_load = ug.io.Restart(restart)
    restart_load.initIO(restart_name, '.')
    restart_load.load(s_start)
    s_start += 1  # the checkpoint holds the state after step s_start
else:  # only dump when not restarted
    interface.dump(0, 0)

for s in range(s_start, nb_time_steps + 1):
    if world_rank == 0:  # only one process prints
        print(f"s={s}/{nb_time_steps}", end='\r', flush=True)

    interface.advanceTimeStep()

    if s % dump_int == 0:
        interface.dump(s, s * time_step)

    # dump restart
    if s % restart_int == 0:
        restart.dump(s)

# dump restart
restart.dump(nb_time_steps)

if world_rank == 0:
    print()

comm.finalize()
