import numpy as np
import uguca as ug

# material
top_mat = ug.half_space.Material(3e9, 0.25, 2000)  # args: E, nu, rho
top_mat.readPrecomputedKernels()

# mesh
length = 1.0
nb_elements = 512
mesh = ug.mesh.SimpleMesh(Lx=length, Nx=nb_elements)

# interface law
law = ug.interface.LinearShearCohesiveLaw(mesh, 10.0, 1e6)  # args: mesh, Gc, tau_c

# interface
interface = ug.interface.UnimatShearInterface(mesh, {ug.x, ug.y}, top_mat, law)

# external loading
interface.getLoad().setAllValuesTo(-5e6, 1)  # args: value, direction

coords = mesh.getLocalCoords()
load = interface.getLoad().array()
Xnuc = length / 2.0
load[0, :] = 1.1e6 - 0.7e6 * np.tanh(80 * np.abs(coords[0, :] - Xnuc) - 2.0)

# time step
duration = 5e-4
time_step = 0.3 * interface.getStableTimeStep()
nb_time_steps = int(duration / time_step)
interface.setTimeStep(time_step)

# initialization
interface.init()

# dumping
interface.initDump("basic_example", ".")  # args: name, path
interface.registerDumpField("cohesion")
interface.dump(0, 0)  # args: time-step, time
dump_int = max(1, nb_time_steps // 300)

# restart
restart = ug.io.Restart("basic_example", ".")  # args: name, path
interface.registerToRestart(restart)

# time stepping
for s in range(1, nb_time_steps + 1):
    interface.advanceTimeStep()

    if s % dump_int == 0:
        interface.dump(s, s * time_step)  # args: time-step, time

restart.dump(nb_time_steps)  # args: step

ug.StaticCommunicatorMPI.getInstance().finalize()
