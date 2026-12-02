from abc import ABC, abstractmethod
from typing import Literal

import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

from bg_plasma import BackgroundPlasma
from dispersion import DIELECTRIC_MODELS, dispersion, dispersion_residual, ray_rates

class Ray(ABC):
    def __init__(self, storage: int = 1000):

        self.loc = np.empty((storage, 6))
        self.pow = np.empty((storage))
        self.s = np.empty(storage)
        self.det = np.empty(storage)
        self.k_error = np.empty(storage)
        self.index = -1

        self.bg_evaluators = None
        self._dielectric_model = "hot"

    def _check_inits(self,x, omega: float, bg: BackgroundPlasma, 
                     conds: dict, power: float=1.0):
        
        position = np.asarray(x, dtype=float)
        fixed = np.asarray(conds['yz'], dtype=float)
        bounds = np.asarray(conds['bounds'], dtype=float)

        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError('x must be finite with shape (3,)')
        if fixed.shape != (2,) or not np.all(np.isfinite(fixed)):
            raise ValueError('yz must contain two finite wave numbers')
        if (bounds.shape != (2,) or not np.all(np.isfinite(bounds))
                or bounds[0] >= bounds[1]                
                or bounds[0] <= 0 or bounds[1] < 0):            
            raise ValueError('bounds must contain two finite/positive increasing wave numbers')
        if not np.isscalar(omega) or not np.isfinite(omega) or omega <= 0:
            raise ValueError('omega must be a finite positive scalar')
        if (not np.isscalar(power) or np.iscomplexobj(power)
                or not np.isfinite(power) or power < 0):
            raise ValueError('power must be a finite nonnegative scalar')
        valid, direction = conds['valid'], conds['dir']
        if not callable(valid) or not callable(direction):
            raise ValueError('valid and dir must be callable')
        if not bg.is_xvalid(position):
            raise ValueError('invalid x')

        return position, fixed, bounds, valid, direction
            
    def initialize_ray(self, x, omega: float, bg: BackgroundPlasma, 
                       conds: dict, power: float=1.0, *,
                       dielectric_model: Literal["hot", "hot_xx_yy", "hot_xx_yy_xz"]="hot"):
        """
        Initialize x and k from the local dispersion relation.

        dielectric_model selects "hot", "hot_xx_yy", or "hot_xx_yy_xz" for
        initialization, propagation, absorption, and validity checks until
        reinitialization.

        conds = {"yz": (value1, value2),
                 "bounds": (kx_min, kx_max),
                 "valid": lambda k: np.linalg.norm(k) > 100,
                 "dir": lambda vg: vg[0] > 0}

        In this case, ky = value1 and kz = value2, in rad/m. The local
        dispersion is solved for kx with magnitude within bounds. valid is
        used to pick the solution among possible k. It also needs to satisfy dir,
        evaluated using the group-velocity orientation.
        Scan 257 points and refine simple sign-changing roots. Closely
        spaced or tangent roots may be missed; choose bounds accordingly.
        Return False if no candidate passes. Multiple passing roots raise
        ValueError. Failed initialization leaves the ray unchanged.
        """
        if dielectric_model not in DIELECTRIC_MODELS:
            raise ValueError('dielectric_model must be "hot", "hot_xx_yy", or "hot_xx_yy_xz"')
        position, fixed, bounds, valid, direction = self._check_inits(x, omega, bg, conds, power)
        
        plasma, gradients = bg.get_parameters(position)
        B = np.asarray(plasma['B'])
        Bnorm = np.linalg.norm(B)
        if Bnorm == 0:
            raise ValueError('B must be nonzero')
        b = B / Bnorm

        def wave_vector(kx):
            return np.array([kx, fixed[0], fixed[1]])

        def hamiltonian(kx):
            k = wave_vector(kx)
            q = np.dot(k, b)
            # The current dielectric excludes exactly parallel/perpendicular k.
            if q == 0 or np.linalg.norm(k-q*b) <= 1e-14*np.linalg.norm(k):
                return np.nan
            return dispersion(omega, k, plasma, gradients, dielectric_model)[0]

        #samples = np.linspace(bounds[0], bounds[1], 257)
        nsample = 257
        _bounds = np.log10(np.abs(bounds))
        samples = np.logspace(_bounds[0], _bounds[1], nsample)
        samples = np.hstack([-np.flip(samples), samples])
        values = np.array([hamiltonian(kx) for kx in samples])

        print(values)

        roots = list(samples[np.isfinite(values) & (values == 0)])
        for j in range(len(samples)-1):
            if j == nsample-1:
                continue
            left, right = values[j], values[j+1]
            if (not np.isfinite(left) or not np.isfinite(right)
                    or left == 0 or right == 0 or np.signbit(left) == np.signbit(right)):
                continue
            try:
                root = brentq(hamiltonian, samples[j], samples[j+1],
                              xtol=1e-10, rtol=1e-12)
            except (ValueError, RuntimeError):
                # A bracket may cross an unsupported wave-vector orientation.
                continue
            roots.append(root)

        accepted = []
        orientations = []
        for kx in sorted(roots):
            if accepted and np.isclose(kx, accepted[-1][0], rtol=1e-9, atol=1e-10):
                continue
            k = wave_vector(kx)
            H, _, dH_dk = dispersion(omega, k, plasma, gradients, dielectric_model)
            if (not np.isfinite(H) or not np.all(np.isfinite(dH_dk))
                    or dH_dk[0] == 0
                    or abs(H) > 1e-8*max(1., abs(kx))*abs(dH_dk[0])):
                continue
            if not valid(k.copy()):
                continue
            derivatives = []
            for relative_step in (1e-5, 5e-6):
                delta = relative_step*omega
                plus = dispersion(omega+delta, k, plasma, gradients, dielectric_model)[0]
                minus = dispersion(omega-delta, k, plasma, gradients, dielectric_model)[0]
                derivative = (plus-minus)/(2*delta)
                noise = 64*np.finfo(float).eps*(abs(plus)+abs(minus))/(2*delta)
                if not np.isfinite(derivative) or abs(derivative) <= noise:
                    break
                derivatives.append(derivative)
            if (len(derivatives) != 2
                    or np.signbit(derivatives[0]) != np.signbit(derivatives[1])):
                continue
            # A positive multiple of -dH_dk/dH_domega, avoiding division.
            vg_direction = -np.sign(derivatives[-1])*dH_dk
            if direction(vg_direction):
                accepted.append(k)
                orientations.append(-np.sign(derivatives[-1]))

        if not accepted:
            return False
        if len(accepted) > 1:
            raise ValueError('Multiple initial wave vectors satisfy conds; narrow bounds or filters')
        
        evaluator = bg.get_evaluator()
        masses = np.array(plasma['masses'], dtype=float, copy=True)
        charges = np.array(plasma['charges'], dtype=np.int32, copy=True)
        nhrms = int(plasma['nhrms'])
        determinant, _, dH_dk = dispersion(omega, accepted[0], plasma, gradients, dielectric_model)
        gradient_norm = np.linalg.norm(dH_dk)
        k_error = (abs(determinant)/gradient_norm
                   if np.isfinite(gradient_norm) and gradient_norm > np.finfo(float).tiny
                   else np.inf)
        self.det[0] = determinant
        self.k_error[0] = k_error
        self.loc[0, :3] = position
        self.loc[0, 3:] = accepted[0]
        self.pow[0] = power
        self.omega = float(omega)
        self._dielectric_model = dielectric_model
        self.bg_evaluators = evaluator
        self._masses, self._charges, self._nhrms = masses, charges, nhrms
        self._orientation = orientations[0]
        self.s[0] = 0.
        self.index = 0
        return True

    @property
    def dielectric_model(self):
        """
        Return the dielectric choice retained from successful initialization.
        """
        return self._dielectric_model

    @abstractmethod
    def step(self):
        # advance the ray by one step (to be implemented)
        pass

    @property
    @abstractmethod
    def k_errors(self):
        # estimated relative error in k
        pass

    def run(self, ds, rtol=1e-6, atol=1e-9, *, k_rtol=1e-8, k_atol=1e-6,
            method:Literal["RK45", "DOP853", "Radau", "BDF", "LSODA"]="RK45"):
        # Run the ray integration.
        self.index = 0
        for i in range(len(self.s)-1):
            if not self.step(ds, rtol=rtol, atol=atol, k_rtol=k_rtol, k_atol=k_atol,
                             method=method):
                break


class RayRK45(Ray):
    """
    Adaptive integration of ray position, wave vector, and weak absorption.

    loc, pow, s, det, and k_error contain accepted samples through index
    inclusive. det stores H; k_error estimates abs(H)/norm(dH_dk) in rad/m.
    s is distance in metres. The initial propagation orientation is retained;
    the mode must remain regular, isolated, and weakly damped.
    """
    def _rhs(self, distance, state):
        """
        Evaluate the seven ODE components at a trial position and wave vector.
        """
        plasma, gradients = self.bg_evaluators(state[:3])
        H, tangent, force, alpha = ray_rates(
            self.omega, state[3:6], plasma, gradients,
            self._masses, self._charges, self._nhrms, self._orientation,
            self._dielectric_model)
        return np.concatenate((tangent, force, np.array([alpha])))

    def step(self, ds, rtol=1e-6, atol=1e-9, *, k_rtol=1e-8, k_atol=1e-6,
             method:Literal["RK45", "DOP853", "Radau", "BDF", "LSODA"]="RK45"):
        """
        Advance ds metres with adaptive RK45 internal steps and append a sample.

        Return False without appending if a trial stage leaves the valid
        background, a numerical rate is undefined, integration fails, or the
        endpoint dispersion error exceeds k_atol + k_rtol*norm(k).
        Invalid requests, uninitialized rays, and full storage raise errors.
        atol may be a scalar or seven values for x, k, and optical depth.
        k_atol (rad/m) and k_rtol are independent dispersion tolerances,
        nonnegative with at least one positive. Failed checks do not retry.
        """
        if self.index < 0:
            raise RuntimeError('Initialize the ray before stepping')
        if not np.isscalar(ds) or not np.isfinite(ds) or ds <= 0:
            raise ValueError('ds must be a finite positive distance')
        if self.index+1 >= len(self.loc):
            raise RuntimeError('Ray storage is full')
        if not np.isscalar(rtol) or not np.isfinite(rtol) or rtol <= 0:
            raise ValueError('rtol must be finite and positive')
        if method not in ("RK45", "DOP853", "Ranau", "BDF", "LSODA"):
            raise ValueError('method must be one of "RK45", "DOP853", "Radau", "BDF", and "LSODA"')
        tolerances = np.asarray(atol)
        if (tolerances.shape not in ((), (7,))
                or not np.all(np.isfinite(tolerances)) or np.any(tolerances <= 0)):
            raise ValueError('atol must be positive and finite, scalar or shape (7,)')
        
        for name, value in (("k_rtol", k_rtol), ("k_atol", k_atol)):
            if (not np.isscalar(value) or np.iscomplexobj(value)
                    or not np.isfinite(value) or value < 0):
                raise ValueError(f'{name} must be finite and nonnegative')
        if k_rtol == 0 and k_atol == 0:
            raise ValueError('k_rtol and k_atol cannot both be zero')

        initial = np.concatenate((self.loc[self.index], np.zeros(1)))
        try:
            solution = solve_ivp(self._rhs, (0., float(ds)), initial,
                                 method=method, rtol=rtol, atol=atol)
        except ValueError:
            return False
        if not solution.success or not np.all(np.isfinite(solution.y[:, -1])):
            return False
        power = self.pow[self.index]*np.exp(-solution.y[6, -1])
        if not np.isfinite(power):
            return False
        try:
            state = solution.y[:6, -1]
            plasma, gradients = self.bg_evaluators(state[:3])
            determinant, k_error = dispersion_residual(
                self.omega, state[3:], plasma, gradients,
                self._masses, self._charges, self._nhrms, self._dielectric_model)
        except ValueError:
            return False
        if (not np.isfinite(determinant) or not np.isfinite(k_error)
                or k_error > k_atol + k_rtol*np.linalg.norm(state[3:])):
            return False
        index = self.index+1
        self.det[index] = determinant
        self.k_error[index] = k_error
        self.loc[index] = solution.y[:6, -1]
        self.pow[index] = power
        self.s[index] = self.s[self.index]+ds
        self.index = index
        return True

    @property
    def k_errors(self):
        n = self.index + 1
        fraction = self.k_error[:n] / np.linalg.norm(self.loc[:n, 3:6], axis=1)
        return fraction
