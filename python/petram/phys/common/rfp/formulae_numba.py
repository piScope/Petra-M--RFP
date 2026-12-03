"""
Shared Numba formulas for plasma waves.

Frequencies are in Hz, magnetic fields in tesla, densities in m^-3,
and temperatures in keV. Ion mass A is in proton-mass units; Z is
the charge state. Thermal velocities are normalized by c; cyclotron
frequencies and squared plasma frequencies are normalized by omega
and omega squared, respectively.
"""
from numba import njit
from numpy import pi, sqrt

from petram.phys.phys_const import q0 as q_base
from petram.phys.phys_const import c_cgs as clight

from petram.phys.phys_const import (q0_cgs,
                                   mass_electron,
                                   mass_proton)

gausspertesla = 1.E4
meter3_per_cm3 = 1.0E-6
me_gram = mass_electron * 1000.
mp_gram = mass_proton * 1000.
ergperkev = q_base * 1e10


@njit("float64(float64)")
def om(freq):
    return 2.0 * pi * freq


@njit("float64(float64, float64)")
def wpesq(ne, freq):
    # wpe**2 normalized by omega**2
    return 4.0 * pi * ne * meter3_per_cm3 * q0_cgs**2 / me_gram / om(freq)**2


@njit("float64(float64, float64, float64, float64)")
def wpisq(ni, A, Z, freq):
    # wpi**2 normalized by omega**2

    return 4.0 * pi * ni * meter3_per_cm3 * \
        (q0_cgs * Z)**2 / (A * mp_gram) / om(freq)**2


@njit("float64(float64, float64)")
def wce(Bmagn, freq):
    # wce normalized by omega

    return (-q0_cgs * Bmagn * gausspertesla) / (me_gram * clight) / om(freq)


@njit("float64(float64, float64, float64, float64)")
def wci(Bmagn, freq, A, Z):
    # wci normalized by omega

    return (q0_cgs * Z * Bmagn * gausspertesla) / (A * mp_gram * clight) / om(freq)


@njit("float64(float64)")
def vte(te_kev):
    tee = ergperkev * te_kev
    return sqrt(2.0 * tee / me_gram) / clight


@njit("float64(float64, float64)")
def vti(ti_kev, A):
    tii = ergperkev * ti_kev
    return sqrt(2.0 * tii / (A * mp_gram)) / clight


@njit("float64(float64, float64, float64, float64, float64, float64)")
def lam_i(nperp, ti_kev, Bmagn, freq, A, Z):
    """
    Lambda for ions in Stix notation (Eq. (10-55), p. 258).
    """
    return nperp**2 * vti(ti_kev, A)**2 / (2.0 * wci(Bmagn, freq, A, Z)**2)


@njit("float64(float64, float64, float64, float64)")
def lam_e(nperp, te_kev, Bmagn, freq):
    """
    Lambda for electrons in Stix notation (Eq. (10-55), p. 258).
    """
    return nperp**2 * vte(te_kev)**2 / (2.0 * wce(Bmagn, freq)**2)
