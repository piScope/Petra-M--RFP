"""
Create an access to scipy's dawsn. Both C and Numba dielectric kernels will
use it for plasma dispersion function.
"""
from scipy.special.cython_special cimport dawsn as scipy_dawsn


cdef api double dawsn(double x) noexcept nogil:
    """
    Evaluate SciPy's real Dawson function without Python dispatch.
    """
    return scipy_dawsn(x)
