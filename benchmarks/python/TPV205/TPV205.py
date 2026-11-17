import argparse
import math
import sys
import time

import numpy as np
import uguca as ug

world_rank = ug.StaticCommunicatorMPI.getInstance().whoAmI()

length_x_rpt = 30e3
length_z_rpt = 30e3

a0 = 3e3  # nucleation domain
duration = 12.

s_dump = 0

# argument processing (same flags as TPV205.cc)
parser = argparse.ArgumentParser()
parser.add_argument('-N', dest='nb_nodes_x', type=int, default=None,
                    help='number of elements power of 2')
parser.add_argument('-T', dest='nb_time_steps', type=float, default=0,
                    help='number of timesteps')
parser.add_argument('-t', dest='dump_int', type=float, default=0.01,
                    help='time between dumps')
parser.add_argument('-s', dest='domain_factor', type=float, default=2.0,
                    help='factor of domain size')
parser.add_argument('-f', dest='time_step_factor', type=float, default=0.35,
                    help='time step factor')
parser.add_argument('-p', dest='nb_pc', type=int, default=1,
                    help='number of predictor corrector steps >=0')
parser.add_argument('-u', dest='is_unimat_interface', action='store_true',
                    help='use unimaterial interface (default bimaterial interface with same materials)')
parser.add_argument('-r', dest='no_residual', action='store_true',
                    help='remove residual friction')
args = parser.parse_args()

domain_factor = args.domain_factor
# default resolution: 100 m elements (computed with the default domain_factor, as in C++)
nb_nodes_x = args.nb_nodes_x if args.nb_nodes_x is not None else int(length_x_rpt * 2.0 / 100)
nb_time_steps = int(args.nb_time_steps)
dump_int = args.dump_int
time_step_factor = args.time_step_factor
nb_pc = args.nb_pc
is_unimat_interface = args.is_unimat_interface

length_x = domain_factor * length_x_rpt
length_z = domain_factor * length_z_rpt

nb_nodes_z = int(nb_nodes_x / length_x * length_z)

# loading and properties outside nucleation
normal_load = -120e6

f_c = 0.677
f_r = 0.525
dc = 0.4

tau_c = -f_c * normal_load
tau_r = -f_r * normal_load

shear_load = 70e6

# loading and properties nucleation
nuc_shear_load = 81.6e6

weak_patch_shear_load = 78.0e6

strong_patch_shear_load = 62.0e6

strength_barrier_center = 7.5e3

# take away tau_r for simplicity
if args.no_residual:
    shear_load -= tau_r
    nuc_shear_load -= tau_r
    weak_patch_shear_load -= tau_r
    strong_patch_shear_load -= tau_r

    tau_c -= tau_r
    tau_r = 0.0
Gc = 0.5 * (tau_c - tau_r) * dc

# mesh
mesh = ug.mesh.SimpleMesh(Lx=length_x, Nx=nb_nodes_x,
                          Lz=length_z, Nz=nb_nodes_z)  # need to use SimpleMesh because free surface (see below)

# constitutive interface law
law = ug.interface.LinearShearCohesiveLaw(mesh, Gc, tau_c, tau_r)

# materials
Cp = 6000.0
Cs = 3464.0
rho = 2670.0
mu = Cs * Cs * rho
lam = Cp * Cp * rho - 2.0 * mu
nu = 0.5 * (lam / (lam + mu))
E = mu * (3.0 * lam + 2.0 * mu) / (lam + mu)
print(f"E={E:g}\nnu={nu:g}")

top_mat = ug.half_space.Material(E, nu, rho)
top_mat.readPrecomputedKernels()
bot_mat = ug.half_space.Material(E, nu, rho)
bot_mat.readPrecomputedKernels()
if (abs(top_mat.getCp() - Cp) > 1e-15 * Cp or
        abs(top_mat.getCs() - Cs) > 1e-15 * Cs):
    sys.exit(-1)

# weak interface
if is_unimat_interface:
    interface = ug.interface.UnimatShearInterface(mesh, {ug.x, ug.y, ug.z}, top_mat, law)
else:
    interface = ug.interface.BimatInterface(mesh, {ug.x, ug.y, ug.z}, top_mat, bot_mat, law)

interface.initPredictorCorrector(nb_pc)

# time step
time_step = time_step_factor * interface.getStableTimeStep()
interface.setTimeStep(time_step)

# external loading
interface.getLoad().setAllValuesTo(shear_load, 0)
interface.getLoad().setAllValuesTo(0., 1)
interface.getLoad().setAllValuesTo(0., 2)

interface.init()

if not nb_time_steps:
    nb_time_steps = int(duration / time_step)

# nucleation
load = interface.getLoad().array()
tauc = law.getTauc().array()
Gamma_c = law.getGc().array()
tol = 0.1 * length_x / nb_nodes_x / 2.0

coords = mesh.getLocalCoords()
x = coords[0, :]
z = coords[2, :]
dist_z = np.abs(z - length_z / 2.0 + length_z_rpt / 4.0)  # all patches are at the same depth


def patch(center_x, half_width):
    return (np.abs(x - center_x) < half_width) & (dist_z < half_width)


load[0, patch(length_x / 2.0, a0 / 2.0 + tol)] = 0.5 * (nuc_shear_load + shear_load)
load[0, patch(length_x / 2.0, a0 / 2.0 - tol)] = nuc_shear_load

# infinite strength zone
outside = ((np.abs(x - length_x / 2.0) > length_x_rpt / 2.0 - tol) |
           (np.abs(z - length_z / 2.0) > length_z_rpt / 2.0 - tol))
Gamma_c[outside] = 1e24 * Gc
tauc[outside] = 1e24 * tau_c

# strength barrier higher
center = length_x / 2.0 + strength_barrier_center
load[0, patch(center, a0 / 2.0 + tol)] = 0.5 * (strong_patch_shear_load + shear_load)
load[0, patch(center, a0 / 2.0 - tol)] = strong_patch_shear_load

# strength barrier lower
center = length_x / 2.0 - strength_barrier_center
load[0, patch(center, a0 / 2.0 + tol)] = 0.5 * (weak_patch_shear_load + shear_load)
load[0, patch(center, a0 / 2.0 - tol)] = weak_patch_shear_load

# dumping
bname = (f"TPV205_N{nb_nodes_x}"
         f"_s{int(domain_factor)}.{int(math.fmod(domain_factor, 1) * 100)}"
         f"_tf0.{int(time_step_factor * 100) // 10}{int(time_step_factor * 100) % 10}"
         f"_pc{nb_pc}")
if is_unimat_interface:
    bname += "_unimat"
if args.no_residual:
    bname += "_nores"

print(bname)

interface.initDump(bname, ".", ug.io.Format.Binary)

interface.registerDumpField("cohesion")
interface.registerDumpField("top_disp")
interface.registerDumpField("bot_disp")
interface.registerDumpField("top_velo")
interface.registerDumpField("bot_velo")
interface.registerDumpField("tau_c")

interface.dump(0, 0)
if not s_dump:
    s_dump = int(dump_int / time_step + 1)

if world_rank == 0:
    print(f"time step     = {time_step}")
    print(f"nb time steps = {nb_time_steps}")
    print(f"s_dump = {s_dump}")

if world_rank == 0:
    print("dumping...")

# free surface
top = interface.getTop()
bot = interface.getBot()

if world_rank == mesh.getRoot():  # only works with SimpleMesh
    # (nb_nodes_x, nb_nodes_z) views of the global fields: node ij = i*nb_nodes_z + j
    nx = mesh.getNbGlobalNodes(0)
    nz = mesh.getNbGlobalNodes(2)
    u_top = top.getDisp().array().reshape(3, nx, nz)
    v_top = top.getVelo().array().reshape(3, nx, nz)
    if not is_unimat_interface:
        u_bot = bot.getDisp().array().reshape(3, nx, nz)
        v_bot = bot.getVelo().array().reshape(3, nx, nz)
    j = np.arange(1, nz // 2)
    jsym = nz - j

ww = int(math.log(nb_time_steps) / math.log(10))
if world_rank == 0:
    print("profiling:")
    print(f"{'s':>{ww}}/{'smax':>{ww}}{'free surf':>10}{'time step':>10}{'dumping':>10}")

# time stepping
for s in range(1, nb_time_steps + 1):
    t0 = time.perf_counter()

    # free surface: mirror the upper half of the fault onto the lower half
    if world_rank == mesh.getRoot():  # only works with SimpleMesh
        for u, v in ([(u_top, v_top)] if is_unimat_interface
                     else [(u_top, v_top), (u_bot, v_bot)]):
            u[0][:, jsym] = u[0][:, j]
            v[0][:, jsym] = v[0][:, j]
            u[2][:, jsym] = -u[2][:, j]
            v[2][:, jsym] = -v[2][:, j]
    t1 = time.perf_counter()

    # time integration
    interface.advanceTimeStep()

    t2 = time.perf_counter()

    if world_rank == 0:  # dump
        if s % s_dump == 0:
            interface.dump(s, s * time_step)

    t3 = time.perf_counter()

    if world_rank == 0 and s % s_dump == 0:
        print(f"{s:>{ww}}/{nb_time_steps:>{ww}}"
              f"{round(t1 - t0, 6):>10g}{round(t2 - t1, 6):>10g}{round(t3 - t2, 6):>10g}", flush=True)

if world_rank == 0:
    print("Cleaning up...")

del interface

ug.StaticCommunicatorMPI.getInstance().finalize()
