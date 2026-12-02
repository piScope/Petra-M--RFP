"""
Spline backgrounds with Cartesian values and analytic spatial gradients.

Ion profiles put the species axis first; vector fields put the Cartesian
component axis last. See RFPx_02_RT_PoC.md for sample layouts and units.
"""
from abc import ABC, abstractmethod

import numpy as np
from numba import njit, literal_unroll
from petram.helper.numba_interp import (interp1d_cubics, 
                                        interp2d_cubics,
                                        interp3d_cubics)


def _real_array(value, name):
    """
    Copy a finite real input so caller edits cannot change the fitted data.
    """
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must be real')
    result = np.array(value, dtype=float, copy=True)
    if not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must be finite')
    return result


def _shape(value, shape, name):
    """
    Check an array shape with a useful error message.
    """
    if value.shape != shape:
        raise ValueError(f'{name} must have shape {shape}, got {value.shape}')


def _grid(axis, name):
    """
    Require four or more increasing coordinates for a cubic fit.
    """
    if axis.ndim != 1 or len(axis) < 4 or np.any(np.diff(axis) <= 0):
        raise ValueError(f'{name} must contain at least four strictly increasing coordinates')


def _position(x):
    """
    Validate a single Cartesian query position.
    """
    result = _real_array(x, 'position')
    _shape(result, (3,), 'position')
    return result


class BackgroundPlasma(ABC):
    """
    Common sampled inputs and dispersion-compatible output packing.

    Te/ne have the spatial grid shape; B adds a final component axis of
    length three. temps/denses add a leading ion axis. masses and charges
    are constant one-dimensional ion arrays; electrons are separate.
    """
    def __init__(self, x, B, Te, ne, temps, denses, masses, charges, nhrms):
        # Subclasses normalize their geometry-specific coordinate inputs.
        self.x = x
        for name, value in (('B', B), ('Te', Te), ('ne', ne),
                            ('temps', temps), ('denses', denses),
                            ('masses', masses), ('charges', charges)):
            setattr(self, name, _real_array(value, name))
        if self.masses.ndim != 1:
            raise ValueError('masses must be a one-dimensional ion array')
        count = len(self.masses)
        _shape(self.charges, (count,), 'charges')
        _shape(self.ne, self.Te.shape, 'ne')
        _shape(self.B, self.Te.shape + (3,), 'B')
        _shape(self.temps, (count,) + self.Te.shape, 'temps')
        _shape(self.denses, (count,) + self.Te.shape, 'denses')
        if np.any(self.masses <= 0):
            raise ValueError('masses must be positive')
        if np.any(self.charges == 0) or np.any(self.charges != np.floor(self.charges)):
            raise ValueError('charges must be nonzero integer charge numbers')
        self._physical_profiles(self.Te, self.ne, self.temps, self.denses)
        if (not np.isscalar(nhrms) or np.iscomplexobj(nhrms)
                or not 0 <= nhrms <= 20 or nhrms != int(nhrms)):
            raise ValueError('nhrms must be an integer in [0, 20]')
        self.nhrms = int(nhrms)

    @staticmethod
    def _physical_profiles(Te, ne, temps, denses):
        """
        Reject invalid samples or spline overshoots without clipping.
        """
        if np.any(Te <= 0) or np.any(temps <= 0):
            raise ValueError('Electron and ion temperatures must be positive')
        if np.any(ne < 0) or np.any(denses < 0):
            raise ValueError('Electron and ion densities must be nonnegative')

    def get_ion_counts(self):
        """
        Return the fixed number of configured ion species, excluding electrons.
        """
        return len(self.masses)

    def _parameters(self, B, Te, ne, temps, denses):
        """
        Pack independently owned local values for the dispersion evaluator.
        """
        temps, denses = np.asarray(temps), np.asarray(denses)
        self._physical_profiles(Te, ne, temps, denses)
        return dict(B=np.array(B), Te=float(Te), ne=float(ne),
                    temps=temps.copy(), denses=denses.copy(),
                    masses=self.masses.copy(), charges=self.charges.copy(),
                    nhrms=self.nhrms)

    @abstractmethod
    def get_parameters(self, x):
        """
        Return plasma and plasma_gradients at Cartesian position x (metres).

        The trailing gradient axis denotes Cartesian position, so the
        magnetic Jacobian has entries gradients['B'][i,j] = dB_i/dx_j.
        """
        raise NotImplementedError

    @abstractmethod
    def get_evaluator(self):
        """
        Return numba-compiled callable for the plasma parameters
        and gradients.
        """
        raise NotImplementedError

    @abstractmethod
    def is_xvalid(self, x):
        # Return True if the Cartesian position x is within the valid domain.
        # Valid domain is the domain where gradient can be compulted correctly.
        raise NotImplementedError

class SlabPlasma(BackgroundPlasma):
    """
    Profiles varying only in Cartesian x, interpolated with cubic splines.

    x: (Nx,) Cartesian x-coordinate grid. B: (Nx,3) Cartesian components.
    Te/ne: (Nx,). temps/denses: (Nion,Nx). Query with (x,y,z).
    """
    def __init__(self, x, B, Te, ne, temps, denses, masses, charges, nhrms):
        super().__init__(_real_array(x, 'x'), B, Te, ne, temps, denses, masses, charges, nhrms)
        _grid(self.x, 'x')
        _shape(self.Te, self.x.shape, 'Te')

        Bx_fit, Bx_dx = interp1d_cubics(self.x, self.B[:,0])
        By_fit, By_dx = interp1d_cubics(self.x, self.B[:,1])
        Bz_fit, Bz_dx = interp1d_cubics(self.x, self.B[:,2])        
        self.B_fit = lambda x: np.array([Bx_fit(x), By_fit(x), Bz_fit(x)])
        self.B_dx = lambda x: np.array([Bx_dx(x), By_dx(x), Bz_dx(x)])
        self.Te_fit, self.Te_dx = interp1d_cubics(self.x, self.Te)
        self.ne_fit, self.ne_dx = interp1d_cubics(self.x, self.ne)
                                      
        # self.Te_fit = CubicSpline(self.x, self.Te, extrapolate=False)
        # self.ne_fit = CubicSpline(self.x, self.ne, extrapolate=False)
        tmp = [interp1d_cubics(self.x, t) for t in self.temps]
        self.temps_fit = [x[0] for x in tmp]
        self.temps_dx = [x[1] for x in tmp]
        tmp = [interp1d_cubics(self.x, n) for n in self.denses]
        self.denses_fit = [x[0] for x in tmp]
        self.denses_dx = [x[1] for x in tmp]

    def get_parameters(self, x):
        """
        Evaluate values and analytic derivatives; y/z gradients are zero.
        """
        coordinate = _position(x)[0]
        if coordinate < self.x[0] or coordinate > self.x[-1]:
            raise ValueError('Position is outside the slab x grid')
        plasma = self._parameters(
            self.B_fit(coordinate), self.Te_fit(coordinate), self.ne_fit(coordinate),
            [fit(coordinate) for fit in self.temps_fit],
            [fit(coordinate) for fit in self.denses_fit])
        gradients = dict(B=np.zeros((3, 3)), Te=np.zeros(3), ne=np.zeros(3),
                         temps=np.zeros((self.get_ion_counts(), 3)),
                         denses=np.zeros((self.get_ion_counts(), 3)))
        gradients['B'][:, 0] = self.B_dx(coordinate)
        gradients['Te'][0] = self.Te_dx(coordinate)
        gradients['ne'][0] = self.ne_dx(coordinate)
        gradients['temps'][:, 0] = [fit(coordinate) for fit in self.temps_dx]
        gradients['denses'][:, 0] = [fit(coordinate) for fit in self.denses_dx]
        return plasma, gradients

    def get_evaluator(self):
        """
        Return a Numba evaluator accepting a Cartesian position array.

        Return (plasma, gradients), where plasma is
        (B, Te, ne, temps, denses) and gradients is
        (grad_B, grad_Te, grad_ne, grad_temps, grad_denses). The trailing
        gradient axis denotes Cartesian position, as in get_parameters.
        Queries must satisfy x[1] <= position[0] <= x[-2].
        """
        B_fit, B_dx = njit(self.B_fit), njit(self.B_dx)
        Te_fit, Te_dx = self.Te_fit, self.Te_dx
        ne_fit, ne_dx = self.ne_fit, self.ne_dx
        temps_fit, temps_dx = tuple(self.temps_fit), tuple(self.temps_dx)
        denses_fit, denses_dx = tuple(self.denses_fit), tuple(self.denses_dx)
        count = self.get_ion_counts()
        species = tuple(range(count))
        lower, upper = self.x[1], self.x[-2]

        @njit
        def evaluate_ions(coordinate):
            temps, denses = np.empty(count), np.empty(count)
            grad_temps, grad_denses = np.zeros((count, 3)), np.zeros((count, 3))
            if count:
                for j in literal_unroll(species):
                    temps[j] = temps_fit[j](coordinate)
                    denses[j] = denses_fit[j](coordinate)
                    grad_temps[j, 0] = temps_dx[j](coordinate)
                    grad_denses[j, 0] = denses_dx[j](coordinate)
            return temps, denses, grad_temps, grad_denses

        @njit
        def evaluate(position):
            if position.ndim != 1 or len(position) != 3:
                raise ValueError('position must have shape (3,)')
            if not np.all(np.isfinite(position)):
                raise ValueError('position must be finite')
            coordinate = position[0]
            if not lower <= coordinate <= upper:
                raise ValueError('Position is outside the valid slab x range')
            B = B_fit(coordinate)
            Te, ne = Te_fit(coordinate), ne_fit(coordinate)
            temps, denses, grad_temps, grad_denses = evaluate_ions(coordinate)
            grad_B = np.zeros((3, 3))
            grad_Te, grad_ne = np.zeros(3), np.zeros(3)
            grad_B[:, 0] = B_dx(coordinate)
            grad_Te[0], grad_ne[0] = Te_dx(coordinate), ne_dx(coordinate)
            if Te <= 0 or np.any(temps <= 0):
                raise ValueError('Electron and ion temperatures must be positive')
            if ne < 0 or np.any(denses < 0):
                raise ValueError('Electron and ion densities must be nonnegative')
            plasma = (B, Te, ne, temps, denses)
            gradients = (grad_B, grad_Te, grad_ne, grad_temps, grad_denses)
            return plasma, gradients

        return evaluate

    def is_xvalid(self, x):
        # Omit the first and last gird segment from the valid range.
        return self.x[1] <= x[0] <= self.x[-2]

class AxissymetricPlasma(BackgroundPlasma):
    """
    Axisymmetric R-Z splines queried at Cartesian positions.

    x: (r, z), where r = [Nr] and z = [Nz]
    B: (Nr,Nz,3) Cartesian components on the phi=0 (x,z) plane, equivalent
    to (B_R, B_phi, B_Z) there. Te/ne: (Nr,Nz).
    temps/denses: (Nion,Nr,Nz). Query x is any Cartesian (x,y,z) with R>0
    inside the R-Z domain. The cylindrical axis is unsupported.
    """
    def __init__(self, x, B, Te, ne, temps, denses, masses, charges, nhrms):
        from scipy.interpolate import RectBivariateSpline

        if not isinstance(x, (tuple, list)) or len(x) != 2:
            raise ValueError('Axisymmetric x must be a pair (r, z) of 1D arrays')
        self.r = _real_array(x[0], 'R')
        self.z = _real_array(x[1], 'Z')
        _grid(self.r, 'R')
        _grid(self.z, 'Z')
        if np.any(self.r <= 0):
            raise ValueError('Axisymmetric samples require R > 0')
        super().__init__((self.r, self.z), B, Te, ne, temps, denses, masses, charges, nhrms)
        _shape(self.Te, (len(self.r), len(self.z)), 'Te')
        self.B_fit = [RectBivariateSpline(self.r, self.z, self.B[..., j], s=0)
                      for j in range(3)]
        self.Te_fit = RectBivariateSpline(self.r, self.z, self.Te, s=0)
        self.ne_fit = RectBivariateSpline(self.r, self.z, self.ne, s=0)
        self.temps_fit = [RectBivariateSpline(self.r, self.z, t, s=0) for t in self.temps]
        self.denses_fit = [RectBivariateSpline(self.r, self.z, n, s=0) for n in self.denses]

    @staticmethod
    def _scalar(fit, radius, height, cosine, sine):
        """
        Evaluate an axisymmetric scalar and convert its gradient to Cartesian.
        """
        dr = float(fit.ev(radius, height, dx=1))
        dz = float(fit.ev(radius, height, dy=1))
        return float(fit.ev(radius, height)), np.array([dr*cosine, dr*sine, dz])

    def get_parameters(self, x):
        """
        Return Cartesian values and gradients, including field-basis derivatives.
        """
        point = _position(x)
        radius = np.hypot(point[0], point[1])
        height = point[2]
        if radius == 0:
            raise ValueError('The cylindrical axis R=0 is unsupported')
        if not self.r[0] <= radius <= self.r[-1] or not self.z[0] <= height <= self.z[-1]:
            raise ValueError('Position is outside the axisymmetric R-Z grid')
        cosine, sine = point[0]/radius, point[1]/radius
        rotation = np.array([[cosine, -sine, 0.], [sine, cosine, 0.], [0., 0., 1.]])
        cylindrical = np.array([fit.ev(radius, height) for fit in self.B_fit])
        B = rotation @ cylindrical
        dr_B = rotation @ np.array([fit.ev(radius, height, dx=1) for fit in self.B_fit])
        dz_B = rotation @ np.array([fit.ev(radius, height, dy=1) for fit in self.B_fit])
        dphi_B = np.array([-B[1], B[0], 0.])
        grad_B = (np.outer(dr_B, [cosine, sine, 0.])
                  + np.outer(dphi_B, [-sine/radius, cosine/radius, 0.])
                  + np.outer(dz_B, [0., 0., 1.]))
        Te, grad_Te = self._scalar(self.Te_fit, radius, height, cosine, sine)
        ne, grad_ne = self._scalar(self.ne_fit, radius, height, cosine, sine)
        temps, denses = [], []
        grad_temps = np.empty((self.get_ion_counts(), 3))
        grad_denses = np.empty((self.get_ion_counts(), 3))
        for j in range(self.get_ion_counts()):
            t, grad_temps[j] = self._scalar(self.temps_fit[j], radius, height, cosine, sine)
            n, grad_denses[j] = self._scalar(self.denses_fit[j], radius, height, cosine, sine)
            temps.append(t)
            denses.append(n)
        plasma = self._parameters(B, Te, ne, temps, denses)
        return plasma, dict(B=grad_B, Te=grad_Te, ne=grad_ne,
                            temps=grad_temps, denses=grad_denses)

    def is_xvalid(self, x):
        # Omit the first and last gird segment from the valid range.
        point = _position(x)
        radius = np.hypot(point[0], point[1])
        return (self.r[1] <= radius <= self.r[-2] and
                self.z[1] <= point[2] <= self.z[-2])

    def get_evaluator(self):
        """
        Return a Numba evaluator queried with Cartesian positions.

        Values: (B, Te, ne, temps, denses). Gradients:
        (grad_B, grad_Te, grad_ne, grad_temps, grad_denses), with the
        trailing axis denoting Cartesian derivatives. Magnetic gradients
        include rotation of the cylindrical basis. Constant masses, charges,
        and harmonic count are not returned.

        Queries must have R>0 and satisfy r[1] <= R <= r[-2] and
        z[1] <= position[2] <= z[-2], as in is_xvalid.
        """
        fields = ([self.B[..., j] for j in range(3)] + [self.Te, self.ne]
                  + list(self.temps) + list(self.denses))
        # Public samples use (Nr,Nz); interp2d_cubics expects p[z,r].
        fits = tuple(interp2d_cubics(self.r, self.z, field.T) for field in fields)
        indices = tuple(range(len(fits)))
        count = self.get_ion_counts()
        r_lower, r_upper = self.r[1], self.r[-2]
        z_lower, z_upper = self.z[1], self.z[-2]

        @njit
        def evaluate_fields(radius, height):
            values = np.empty(len(fits))
            derivatives = np.empty((len(fits), 2))
            for j in literal_unroll(indices):
                values[j] = fits[j][0](radius, height)
                derivatives[j, 0] = fits[j][1](radius, height)
                derivatives[j, 1] = fits[j][2](radius, height)
            return values, derivatives

        @njit
        def evaluate(position):
            if position.ndim != 1 or len(position) != 3:
                raise ValueError('position must have shape (3,)')
            if not np.all(np.isfinite(position)):
                raise ValueError('position must be finite')
            radius = np.hypot(position[0], position[1])
            height = position[2]
            if radius == 0:
                raise ValueError('The cylindrical axis R=0 is unsupported')
            if not (r_lower <= radius <= r_upper and z_lower <= height <= z_upper):
                raise ValueError('Position is outside the valid axisymmetric R-Z range')
            values, derivatives = evaluate_fields(radius, height)
            cosine, sine = position[0]/radius, position[1]/radius
            rotation = np.array([[cosine, -sine, 0.],
                                 [sine, cosine, 0.], [0., 0., 1.]])
            gradients = np.empty((len(fits), 3))
            gradients[:, 0] = derivatives[:, 0]*cosine
            gradients[:, 1] = derivatives[:, 0]*sine
            gradients[:, 2] = derivatives[:, 1]
            B = rotation @ values[:3]
            dphi_B = np.array([-B[1], B[0], 0.])
            grad_B = (rotation @ gradients[:3]
                      + np.outer(dphi_B, np.array([-sine/radius, cosine/radius, 0.])))
            Te, ne = values[3], values[4]
            temps, denses = values[5:5+count], values[5+count:]
            if Te <= 0 or np.any(temps <= 0):
                raise ValueError('Electron and ion temperatures must be positive')
            if ne < 0 or np.any(denses < 0):
                raise ValueError('Electron and ion densities must be nonnegative')
            plasma = (B, Te, ne, temps, denses)
            result_gradients = (grad_B, gradients[3], gradients[4],
                                gradients[5:5+count], gradients[5+count:])
            return plasma, result_gradients

        return evaluate


class GeneralBackgroundPlasma(BackgroundPlasma):
    """
    Tensor-product cubic splines on a Cartesian 3D grid.

    x: (x_axis, y_axis, z_axis), each a 1D increasing coordinate array.
    Te/ne: (Nz,Ny,Nx). B: (Nz,Ny,Nx,3).
    temps/denses: (Nion,Nz,Ny,Nx). Gradients end in the Cartesian axis.
    The first and last segment on each axis are outside the valid region.
    """
    def __init__(self, x, B, Te, ne, temps, denses, masses, charges, nhrms):
        if not isinstance(x, (tuple, list)) or len(x) != 3:
            raise ValueError('General background x must be three 1D coordinate arrays')
        axes = tuple(_real_array(axis, name) for axis, name in zip(x, ('x', 'y', 'z')))
        for axis, name in zip(axes, ('x', 'y', 'z')):
            _grid(axis, name)
        super().__init__(axes, B, Te, ne, temps, denses, masses, charges, nhrms)
        _shape(self.Te, tuple(len(axis) for axis in reversed(axes)), 'Te')
        fields = ([self.B[..., j] for j in range(3)] + [self.Te, self.ne]
                  + list(self.temps) + list(self.denses))
        self._fits = tuple(interp3d_cubics(*axes, field) for field in fields)
        self._evaluate = self.get_evaluator()

    def is_xvalid(self, x):
        """
        Check the interior domain, omitting the outermost grid segments.
        """
        point = _position(x)
        return all(axis[1] <= coordinate <= axis[-2]
                   for coordinate, axis in zip(point, self.x))

    def get_parameters(self, x):
        """
        Return dispersion dictionaries with Cartesian values and gradients.
        """
        values, derivatives = self._evaluate(_position(x))
        plasma = self._parameters(*values)
        gradients = dict(zip(('B', 'Te', 'ne', 'temps', 'denses'), derivatives))
        return plasma, gradients

    def get_evaluator(self):
        """
        Return a Numba callable with the slab evaluator's tuple contract.

        Values: (B, Te, ne, temps, denses). Gradients:
        (grad_B, grad_Te, grad_ne, grad_temps, grad_denses).
        Constant masses, charges, and harmonic count stay on the object.
        """
        fits = self._fits
        indices = tuple(range(len(fits)))
        count = self.get_ion_counts()
        lower = np.array([axis[1] for axis in self.x])
        upper = np.array([axis[-2] for axis in self.x])

        @njit
        def evaluate_fields(x, y, z):
            values = np.empty(len(fits))
            gradients = np.empty((len(fits), 3))
            for j in literal_unroll(indices):
                values[j] = fits[j][0](x, y, z)
                gradients[j, 0] = fits[j][1](x, y, z)
                gradients[j, 1] = fits[j][2](x, y, z)
                gradients[j, 2] = fits[j][3](x, y, z)
            return values, gradients

        @njit
        def evaluate(position):
            if position.ndim != 1 or len(position) != 3:
                raise ValueError('position must have shape (3,)')
            if not np.all(np.isfinite(position)):
                raise ValueError('position must be finite')
            if np.any(position < lower) or np.any(position > upper):
                raise ValueError('Position is outside the valid Cartesian grid')
            values, gradients = evaluate_fields(position[0], position[1], position[2])
            B, Te, ne = values[:3], values[3], values[4]
            temps = values[5:5+count]
            denses = values[5+count:]
            if Te <= 0 or np.any(temps <= 0):
                raise ValueError('Electron and ion temperatures must be positive')
            if ne < 0 or np.any(denses < 0):
                raise ValueError('Electron and ion densities must be nonnegative')
            plasma = (B, Te, ne, temps, denses)
            derivatives = (gradients[:3], gradients[3], gradients[4],
                           gradients[5:5+count], gradients[5+count:])
            return plasma, derivatives

        return evaluate
