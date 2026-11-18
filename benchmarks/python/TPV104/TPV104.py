import argparse
import math
import sys

import numpy as np
import uguca as ug

world_rank = ug.StaticCommunicatorMPI.getInstance().whoAmI()

# -----------------------------------------------------------------------------
# default parameters

length_x_rpt = 36e3
length_z_rpt = 36e3

# -----------------------------------------------------------------------------
# argument processing (same flags as TPV104.cc)
parser = argparse.ArgumentParser()
parser.add_argument('-N', dest='nb_nodes_x', type=int, default=720,
                    help='number of elements power of 2')
parser.add_argument('-T', dest='duration', type=float, default=12.0,
                    help='duration')
parser.add_argument('-t', dest='dump_int', type=float, default=0.1,
                    help='dump interval (seconds)')
parser.add_argument('-s', dest='domain_factor', type=float, default=2.0,
                    help='factor of domain size')
parser.add_argument('-f', dest='time_step_factor', type=float, default=0.35,
                    help='time step factor')
parser.add_argument('-p', dest='n_pc', type=int, default=1,
                    help='predictor-corrector iterations')
args = parser.parse_args()

nb_nodes_x = args.nb_nodes_x
duration = args.duration
dump_int = args.dump_int
domain_factor = args.domain_factor
time_step_factor = args.time_step_factor
n_pc = args.n_pc

length_x = domain_factor * length_x_rpt
length_z = domain_factor * length_z_rpt

nb_nodes_z = int(nb_nodes_x / length_x * length_z)

# -----------------------------------------------------------------------------
# problem parameters

# material
Cp = 6000.0
Cs = 3464.0
rho = 2670.0

# rate and state
a_default = 0.010
b_default = 0.014
Dc = 0.4
V0 = 1.0e-6
Vw_default = 0.1
f0 = 0.6
fw = 0.2
delta_a_0 = 0.01
delta_Vw_0 = 0.9
W = 15e3
w = 3e3

# initial conditions
normal_load = -120.0e6
shear_load = 40.0e6
V_init = 1.0e-16
theta_init = 0.563591842632738

# nucleation
delta_tau_0 = 45.0e6
R = 3.0e3
T = 1.0

# -----------------------------------------------------------------------------
# mesh
mesh = ug.mesh.SimpleMesh(Lx=length_x, Nx=nb_nodes_x, Lz=length_z, Nz=nb_nodes_z)  # need to use SimpleMesh because free surface (see below)

# constitutive interface law
law = ug.interface.RateAndStateLaw(mesh, a_default, b_default, Dc, V0, f0, theta_init,
                                   ug.interface.RateAndStateLaw.EvolutionLaw.SlipLawWithStrongRateWeakening,
                                   n_pc > 0)
law.setFw(fw)

theta = law.getTheta().array()
a = law.getA().array()
Vw = law.getVw().array()

mu = Cs * Cs * rho
lam = Cp * Cp * rho - 2.0 * mu
nu = 0.5 * (lam / (lam + mu))
E = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
if world_rank == 0:
    print(f"E={E:g}\nnu={nu:g}")

mat = ug.half_space.Material(E, nu, rho)
mat.readPrecomputedKernels()
if (abs(mat.getCp() - Cp) > 1e-15 * Cp or
        abs(mat.getCs() - Cs) > 1e-15 * Cs):
    sys.exit(-1)

# -----------------------------------------------------------------------------
# weak interface
interface = ug.interface.UnimatShearInterface(mesh, {ug.x, ug.y, ug.z}, mat, law)

# -----------------------------------------------------------------------------
# initial conditions

# init external load
external = interface.getLoad()
external.setAllValuesTo(shear_load, 0)
external.setAllValuesTo(normal_load, 1)
external = external.array()

# init velocity
top = interface.getTop()
velo_top = top.getVelo()
velo_top.setAllValuesTo(V_init / 2, 0)

coords = mesh.getLocalCoords()
x = np.abs(coords[0, :] - length_x / 2)
z = np.abs(coords[2, :] - length_z / 2 + 7.5e3)


def boxcar(r, half_width):
    """1 inside half_width, smooth tanh transition of width w, 0 outside."""
    B = np.zeros_like(r)
    B[r <= half_width] = 1.0
    ramp = (r > half_width) & (r < half_width + w)
    rr = r[ramp]
    B[ramp] = 0.5 * (1.0 + np.tanh(w / (rr - half_width - w) + w / (rr - half_width)))
    return B


# init a
a[:] = 0.01 + delta_a_0 * (1.0 - boxcar(x, W) * boxcar(z, W / 2.0))
Vw[:] = Vw_default + delta_Vw_0 * (1.0 - boxcar(x, W) * boxcar(z, W / 2.0))

# init theta
theta[:] = a * np.log(2.0 * V0 / V_init * np.sinh(shear_load / abs(normal_load) / a))

# time step
time_step = time_step_factor * interface.getStableTimeStep()
interface.setTimeStep(time_step)
nb_time_steps = math.ceil(duration / time_step)

# init interface
interface.initPredictorCorrector(n_pc)
law.init()
interface.init(True)

# -----------------------------------------------------------------------------
# dumping
if world_rank == 0:
    print(f"dump int = {dump_int:g}")

bname = (f"TPV104_Nx{nb_nodes_x}_Nz{nb_nodes_z}_s{domain_factor:.2f}"
         f"_tf{time_step_factor:.2f}_npc{n_pc}")

if world_rank == 0:
    print(bname)

interface.initDump(bname, ".", ug.io.Format.Binary)

interface.registerDumpField("cohesion")
interface.registerDumpField("top_disp")
interface.registerDumpField("top_velo")
interface.registerDumpField("theta")

interface.dump(0, 0)
s_dump = int(dump_int / time_step + 1)

# free surface: (nb_nodes_x, nb_nodes_z) views of the global fields,
# node ij = i*nb_nodes_z + j
u_top = top.getDisp()
if world_rank == mesh.getRoot():  # only works with SimpleMesh
    nx = mesh.getNbGlobalNodes(0)
    nz = mesh.getNbGlobalNodes(2)
    u_top_ij = u_top.array().reshape(3, nx, nz)
    velo_top_ij = velo_top.array().reshape(3, nx, nz)
    j = np.arange(1, nz // 2)
    jsym = nz - j

if world_rank == 0:
    print("simulation start...")

# nucleation: spatial part F does not change in time
r = np.sqrt(x * x + z * z)
F = np.zeros_like(r)
F[r < R] = np.exp(r[r < R] ** 2 / (r[r < R] ** 2 - R * R))

# time stepping
for s in range(1, nb_time_steps + 1):
    if world_rank == 0:
        print(f"s={s}/{nb_time_steps}", end='\r', flush=True)
    # nucleation
    t = time_step * s
    G = 1.0
    if t < T:
        G = math.exp((t - T) * (t - T) / t / (t - 2.0 * T))
    external[0, :] = shear_load + delta_tau_0 * F * G

    # free surface
    if world_rank == mesh.getRoot():  # only works with SimpleMesh
        u_top_ij[0][:, jsym] = u_top_ij[0][:, j]
        velo_top_ij[0][:, jsym] = velo_top_ij[0][:, j]
        u_top_ij[2][:, jsym] = -u_top_ij[2][:, j]
        velo_top_ij[2][:, jsym] = -velo_top_ij[2][:, j]

    # time integration
    interface.advanceTimeStep()

    # dump
    if world_rank == 0 and s % s_dump == 0:
        interface.dump(s, s * time_step)

ug.StaticCommunicatorMPI.getInstance().finalize()

if world_rank == 0:
    print("weak-interface simulation completed.")
