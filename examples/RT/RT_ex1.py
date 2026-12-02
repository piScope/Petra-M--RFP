#
# EBW trajectory in slab geometry
# 
import numpy as np

from examples.RT.ray import RayRK45
from examples.RT.bg_plasma import SlabPlasma

from petram.phys.phys_const import massu, Da, c as spdl

segs = 100
omega = 28e9 * 2 * np.pi
x = np.linspace(0.45, 1.0, segs)
x0 = 0.7
rho = np.abs(x-x0)/x0
ne = 4e19 * (1 - rho**2) + 1.1e19
ni = np.atleast_2d([ne,])
te = np.ones(segs)*100
ti = np.atleast_2d([np.ones(segs)*100])
B0R0 = 0.73
Bz = B0R0/x
B = np.zeros((segs, 3))
B[:, 2] = Bz


nz = 0.5
kz = nz * omega / spdl  # Example calculation for kz based on refractive index and omega
ky = 0.

print(kz)
conds = {"yz": (ky, kz),
         "bounds": (1, 1e5),
         "valid": lambda k: np.linalg.norm(k) > 100,
         "dir": lambda vg: vg[0] < 0}

plasma = SlabPlasma(x, B, te, ne, ti, ni, [massu['D']*Da], [1.0], 10)
ray = RayRK45(1000)

ray.initialize_ray((0.99, 0, 0.), omega, plasma, conds, )
                    #dielectric_model="hot_xx_yy_xz")
ray.run(0.001, method="DOP853")

from ifigure.interactive import figure
v = figure()
v.nsec(3)
v.isec(0);v.plot(ray.loc[:,0], ray.loc[:,2])
v.isec(1);v.plot(ray.loc[:,0], ray.pow)
v.isec(2);v.plot(ray.loc[:,0], ray.k_errors)

