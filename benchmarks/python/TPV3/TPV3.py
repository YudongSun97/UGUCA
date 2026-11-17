import argparse
import math
import sys

import numpy as np
import uguca as ug

world_rank = ug.StaticCommunicatorMPI.getInstance().whoAmI()

length_x_rpt = 30e3
length_z_rpt = 15e3

a0 = 3e3  # nucleation domain
dump_int = 1e-2

# argument processing (same flags as TPV3.cc)
parser = argparse.ArgumentParser()
parser.add_argument('-N', dest='nb_nodes_x', type=int, default=1024,
                    help='number of elements power of 2')
parser.add_argument('-D', dest='duration', type=float, default=12.,
                    help='duration')
parser.add_argument('-T', dest='nb_time_steps', type=float, default=0,
                    help='number of timesteps')
parser.add_argument('-t', dest='s_dump', type=int, default=0,
                    help='number of timesteps between dump')
parser.add_argument('-x', dest='domain_factor_x', type=float, default=2.0,
                    help='factor of arrest region')
parser.add_argument('-z', dest='domain_factor_z', type=float, default=3.0,
                    help='factor of arrest region')
parser.add_argument('-f', dest='time_step_factor', type=float, default=0.35,
                    help='time step factor')
parser.add_argument('-p', dest='nb_pc', type=int, default=1,
                    help='number of predictor corrector steps >=0')
parser.add_argument('-u', dest='is_unimat_interface', action='store_true',
                    help='use unimaterial interface (default bimaterial interface with same materials)')
parser.add_argument('-r', dest='no_residual', action='store_true',
                    help='remove residual friction')
args = parser.parse_args()

nb_nodes_x = args.nb_nodes_x
duration = args.duration
nb_time_steps = int(args.nb_time_steps)
s_dump = args.s_dump
domain_factor_x = args.domain_factor_x
domain_factor_z = args.domain_factor_z
time_step_factor = args.time_step_factor
nb_pc = args.nb_pc

length_x = domain_factor_x * length_x_rpt
length_z = domain_factor_z * length_z_rpt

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

# take away tau_r for simplicity
if args.no_residual:
    shear_load -= tau_r
    nuc_shear_load -= tau_r
    tau_c -= tau_r
    tau_r = 0.0
Gc = 0.5 * (tau_c - tau_r) * dc

# mesh
mesh = ug.mesh.SimpleMesh(Lx=length_x, Nx=nb_nodes_x,
                          Lz=length_z, Nz=nb_nodes_z)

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
if args.is_unimat_interface:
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

if world_rank == 0:
    print(f"time step     = {time_step}")
    print(f"nb time steps = {nb_time_steps}")
    print(f"s_dump = {s_dump}")

# nucleation
load = interface.getLoad().array()
tauc = law.getTauc().array()
Gamma_c = law.getGc().array()

coords = mesh.getLocalCoords()
dist_x = np.abs(coords[0, :] - length_x / 2.0)
dist_z = np.abs(coords[2, :] - length_z / 2.0)
tol = 0.1 * length_x / nb_nodes_x / 2.0

load[0, (dist_x < a0 / 2.0 + tol) & (dist_z < a0 / 2.0 + tol)] = 0.5 * (nuc_shear_load + shear_load)
load[0, (dist_x < a0 / 2.0 - tol) & (dist_z < a0 / 2.0 - tol)] = nuc_shear_load

# infinite strength zone
outside = (dist_x > length_x_rpt / 2.0 - tol) | (dist_z > length_z_rpt / 2.0 - tol)
Gamma_c[outside] = 1e24 * Gc
tauc[outside] = 1e24 * tau_c

# dumping
bname = (f"TPV3_N{nb_nodes_x}"
         f"_fx{int(domain_factor_x)}.{int(math.fmod(domain_factor_x, 1) * 100)}"
         f"_fz{int(domain_factor_z)}.{int(math.fmod(domain_factor_z, 1) * 100)}"
         f"_tf0.{int(time_step_factor * 100) // 10}{int(time_step_factor * 100) % 10}"
         f"_pc{nb_pc}")
if args.is_unimat_interface:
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
    print("dumping...")

# time stepping
for s in range(1, nb_time_steps + 1):
    if world_rank == 0 and s % 10 == 0:
        print(f"s={s}/{nb_time_steps}", end='\r', flush=True)

    # time integration
    interface.advanceTimeStep()

    if world_rank == 0:  # dump
        if s % s_dump == 0:
            interface.dump(s, s * time_step)

if world_rank == 0:
    print("Cleaning up...")

del interface

ug.StaticCommunicatorMPI.getInstance().finalize()
