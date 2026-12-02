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
ray = RayRK45(5)
ray.initialize_ray((0.99, 0, 0.), omega, plasma, conds)
ray.run(0.005)

n = self.index + 1
fraction = self.k_error[:n] / np.linalg.norm(self.loc[:n, 3:6], axis=1)