"""
Real-argument plasma dispersion function using SciPy's native Dawson function.

The original approximation remains in numba_zfunc.py.
"""
from ctypes import CFUNCTYPE, c_double

import numpy as np
from numba import njit
from numba.extending import get_cython_function_address


_special_module = "petram.ext.rfp.dawsn"
dawsn = CFUNCTYPE(c_double, c_double)(
    get_cython_function_address(_special_module, "dawsn"))


@njit
def zfunc(x):
    """
    Evaluate Z for real x, retaining its Landau imaginary part.
    """
    return -2.0 * dawsn(x) + 1j * np.sqrt(np.pi) * np.exp(-x*x)
