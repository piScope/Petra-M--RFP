"""
Analytic LKplasma determinant Hamiltonian for the Cartesian RT prototype.

All numerical work is Numba compiled. The dictionary wrapper is Python;
see RFPx_02_RT_PoC.md for the local background and gradient contract.
"""
import numpy as np
from numba import njit

from petram.helper.bessel import ive
from petram.phys.common.numba_zfunc_dawsn import zfunc
from petram.phys.common.rf_dispersion_lkplasma_numba import (
    vte, vti, epsilonr_pl_hot_std)
from petram.phys.common.rf_plasma_wc_wp import wce, wci, wpesq, wpisq
from petram.phys.phys_const import Da, c


DIELECTRIC_MODELS = ("hot", "hot_xx_yy", "hot_xx_yy_xz")


@njit
def _z_combinations(z):
    """
    Return Re(Z), its derivative, U=1+z*Re(Z), and U's derivative.
    """
    if abs(z) < 12.0:
        value = zfunc(z).real
        u = 1.0 + z * value
        dz = -2.0 * u
        return value, dz, u, value + z * dz

    # U = -1/(2*z**2) - 3/(4*z**4) - ... . Differentiate
    # these terms directly rather than subtracting nearly equal numbers.
    term = -0.5 / z**2
    u = 0.0
    du = 0.0
    for m in range(1, 17):
        u += term
        du += -2.0 * m * term / z
        term *= (2.0 * m + 1.0) / (2.0 * z**2)
    return (u - 1.0) / z, -2.0 * u, u, du


@njit
def _scaled_bessel(h, lam):
    """
    Return exp(-lam)*I_h(lam) and its first two analytic derivatives.
    """
    f = ive(h, lam)
    fm = ive(h - 1, lam)
    fp = ive(h + 1, lam)
    df = 0.5 * (fm + fp) - f
    ddf = (0.25 * (ive(h - 2, lam) + 2.0 * f + ive(h + 2, lam))
           - fm - fp + f)
    return f, df, ddf


@njit
def _species(npara, nperp, B, T, density, gyro, vt, wp_unit, nhrms,
             dielectric_model="hot"):
    """
    Return one Hermitian susceptibility and its five local derivatives.

    Derivative order: npara, nperp, |B|, temperature (eV), density (m^-3).
    gyro is the signed cyclotron frequency / omega, vt is v_thermal/c,
    and wp_unit is (omega_p/omega)**2 per unit density. Ion thermal and
    frequency conventions intentionally follow LKplasma (mass/Da).
    """
    dgyro = np.zeros(5)
    dgyro[2] = gyro / B
    dvt = np.zeros(5)
    dvt[3] = vt / (2.0 * T)
    dq = np.zeros(5)
    dq[0] = 1.0
    dp = np.zeros(5)
    dp[1] = 1.0
    wp = wp_unit * density
    dwp = np.zeros(5)
    dwp[4] = wp_unit
    lam = nperp**2 * vt**2 / (2.0 * gyro**2)
    dlam = lam * (2.0 * dp / nperp + 2.0 * dvt / vt
                  - 2.0 * dgyro / gyro)
    entries = np.zeros(6, dtype=np.complex128)
    derivs = np.zeros((5, 6), dtype=np.complex128)

    for h in range(-nhrms, nhrms + 1):
        f, df, ddf = _scaled_bessel(h, lam)
        # J = h*exp(-lam)*I_h(lam)/lam, expressed by recurrence.
        fm, dfm, unused = _scaled_bessel(h - 1, lam)
        fp, dfp, unused = _scaled_bessel(h + 1, lam)
        J = 0.5 * (fm - fp)
        dJ = 0.5 * (dfm - dfp) * dlam
        D = -df
        dD = -ddf * dlam
        dF = df * dlam
        resonance = 1.0 - h * gyro
        dr = -h * dgyro
        z = resonance / (npara * vt)
        dz = dr / (npara * vt) - z * (dq / npara + dvt / vt)
        Z, Zprime, U, Uprime = _z_combinations(z)

        # a = wp2An; b = wp2Bn / c_cgs in the original LKplasma.
        a = wp * Z / (npara * vt)
        da = ((dwp * Z + wp * Zprime * dz) / (npara * vt)
              - a * (dq / npara + dvt / vt))
        b = wp * U / npara
        db = (dwp * U + wp * Uprime * dz) / npara - b * dq / npara
        cross = nperp / gyro
        dcross = dp / gyro - cross * dgyro / gyro
        parallel = 2.0 * resonance / (npara * vt**2)
        dparallel = (2.0 * dr / (npara * vt**2)
                     - parallel * (dq / npara + 2.0 * dvt / vt))

        xx = h * J * a
        dxx = h * (dJ * a + J * da)
        entries[0] += xx
        derivs[:, 0] += dxx
        entries[1] += -1j * h * D * a
        derivs[:, 1] += -1j * h * (dD * a + D * da)
        entries[2] += xx + 2.0 * lam * D * a
        derivs[:, 2] += dxx + 2.0 * (dlam * D * a + lam * dD * a + lam * D * da)
        entries[3] += cross * J * b
        derivs[:, 3] += dcross * J * b + cross * dJ * b + cross * J * db
        entries[4] += 1j * cross * D * b
        derivs[:, 4] += 1j * (dcross * D * b + cross * dD * b + cross * D * db)
        entries[5] += parallel * f * b
        derivs[:, 5] += dparallel * f * b + parallel * dF * b + parallel * f * db

    tensor, derivatives = _tensor(entries), _tensor_derivatives(derivs)
    if dielectric_model != "hot":
        cold, cold_derivatives = _cold_species(B, density, gyro, wp_unit)
        tensor = _select_mixed_dielectric(tensor, cold, dielectric_model)
        for j in range(5):
            derivatives[j] = _select_mixed_dielectric(derivatives[j], cold_derivatives[j], dielectric_model)
    return tensor, derivatives


@njit
def _select_mixed_dielectric(hot, cold, dielectric_model):
    """
    Keep selected hot entries and take the remaining local entries from cold.
    """
    result = cold.copy()
    result[0, 0] = hot[0, 0]
    result[1, 1] = hot[1, 1]
    if dielectric_model == "hot_xx_yy_xz":
        result[0, 2] = hot[0, 2]
        result[2, 0] = hot[2, 0]
    return result


@njit
def _cold_species(B, density, gyro, wp_unit):
    """
    Return collisionless cold susceptibility and five local derivatives.

    Use the same signed gyro and plasma-frequency normalization as LKplasma.
    The derivative order is npara, nperp, |B|, temperature, density.
    """
    denominator = 1.0 - gyro**2
    if denominator == 0.0:
        raise ValueError('Cold-plasma cyclotron pole')
    wp = wp_unit*density
    S = -wp/denominator
    D = wp*gyro/denominator
    entries = np.array([S+0j, -1j*D, S+0j, 0j, 0j, -wp+0j])
    derivatives = np.zeros((5, 6), dtype=np.complex128)
    dS_dB = -2.0*wp*gyro**2/(B*denominator**2)
    dD_dB = wp*gyro*(1.0+gyro**2)/(B*denominator**2)
    derivatives[2, 0] = dS_dB
    derivatives[2, 1] = -1j*dD_dB
    derivatives[2, 2] = dS_dB
    derivatives[4, 0] = -wp_unit/denominator
    derivatives[4, 1] = -1j*wp_unit*gyro/denominator
    derivatives[4, 2] = -wp_unit/denominator
    derivatives[4, 5] = -wp_unit
    return _tensor(entries), _tensor_derivatives(derivatives)


@njit
def _tensor(v):
    """
    Assemble LKplasma's six entries in its field-aligned frame.
    """
    return np.array([[v[0], v[1], v[3]],
                     [-v[1], v[2], v[4]],
                     [v[3], -v[4], v[5]]])


@njit
def _tensor_derivatives(v):
    """
    Assemble one tensor per derivative direction.
    """
    result = np.empty((len(v), 3, 3), dtype=np.complex128)
    for j in range(len(v)):
        result[j] = _tensor(v[j])
    return result


@njit
def _adjugate(M):
    """
    Compute the 3-by-3 adjugate directly, including at singular M.
    """
    result = np.empty((3, 3), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            # Cyclic row/column ordering incorporates the cofactor signs.
            result[j, i] = (M[(i + 1) % 3, (j + 1) % 3] * M[(i + 2) % 3, (j + 2) % 3]
                            - M[(i + 1) % 3, (j + 2) % 3] * M[(i + 2) % 3, (j + 1) % 3])
    return result


@njit
def _local_matrix(omega, npara, nperp, B, temps, denses, masses, charges,
                  Te, ne, nhrms, dielectric_model="hot"):
    """
    Return M and derivatives in order npara,nperp,|B|,Te,ne,Ti0,ni0,... .
    """
    if dielectric_model not in DIELECTRIC_MODELS:
        raise ValueError('dielectric_model must be "hot", "hot_xx_yy", or "hot_xx_yy_xz"')

    count = len(temps)
    derivatives = np.zeros((5 + 2 * count, 3, 3), dtype=np.complex128)
    freq = omega / (2.0 * np.pi)
    M, ds = _species(npara, nperp, B, Te, ne, wce(B, freq),
                     vte(Te / 1000.0), wpesq(1.0, freq), nhrms, dielectric_model)
    M += np.eye(3)
    derivatives[:5] = ds
    for s in range(count):
        A = masses[s] / Da
        chi, ds = _species(npara, nperp, B, temps[s], denses[s],
                           wci(B, freq, A, charges[s]), vti(temps[s] / 1000.0, A),
                           wpisq(1.0, A, charges[s], freq), nhrms, dielectric_model)
        M += chi
        derivatives[:3] += ds[:3]
        derivatives[5 + 2*s] = ds[3]
        derivatives[6 + 2*s] = ds[4]

    n = np.array([nperp, 0.0, npara])
    M += np.outer(n, n) - np.dot(n, n) * np.eye(3)
    for j in range(2):
        dn = np.zeros(3)
        dn[2 if j == 0 else 0] = 1.0
        derivatives[j] += (np.outer(dn, n) + np.outer(n, dn)
                            - 2.0 * np.dot(n, dn) * np.eye(3))
    return M, derivatives


@njit
def _dispersion_core(omega, k, Bvec, temps, denses, masses, charges, Te, ne, nhrms,
                grad_B, grad_Te, grad_ne, grad_temps, grad_denses,
                dielectric_model="hot"):
    """
    Evaluate the determinant, cofactor contractions, and Cartesian chain rule.
    """
    B = np.linalg.norm(Bvec)
    if B == 0.0:
        raise ValueError('B must be nonzero')
    b = Bvec / B
    q = np.dot(k, b)
    kperp = k - q * b
    p = np.linalg.norm(kperp)
    if q == 0.0 or p <= 1e-14 * np.linalg.norm(k):
        raise ValueError('Parallel and perpendicular wave numbers must be nonzero')
    scale = c / omega
    M, dM = _local_matrix(omega, q * scale, p * scale, B, temps, denses,
                          masses, charges, Te, ne, nhrms, dielectric_model)
    adj = _adjugate(M)
    # Laplace expansion of the determinant, with no inverse or LU required.
    H = (M[0, 0]*adj[0, 0] + M[0, 1]*adj[1, 0] + M[0, 2]*adj[2, 0]).real
    dH = np.empty(len(dM))
    for j in range(len(dM)):
        dH[j] = np.trace(adj @ dM[j]).real
    Hq = scale * dH[0]
    Hp = scale * dH[1]
    dH_dk = Hq * b + Hp * kperp / p
    dH_dx = dH[3] * grad_Te + dH[4] * grad_ne
    for j in range(3):
        dB = b[0]*grad_B[0, j] + b[1]*grad_B[1, j] + b[2]*grad_B[2, j]
        db = (grad_B[:, j] - b * dB) / B
        dH_dx[j] += dH[2]*dB + (Hq - q/p*Hp) * np.dot(k, db)
    for s in range(len(temps)):
        dH_dx += dH[5 + 2*s]*grad_temps[s] + dH[6 + 2*s]*grad_denses[s]
    return H, dH_dx, dH_dk, adj, q*scale, p*scale


@njit
def _dispersion(omega, k, Bvec, temps, denses, masses, charges, Te, ne, nhrms,
                grad_B, grad_Te, grad_ne, grad_temps, grad_denses,
                dielectric_model="hot"):
    """
    Return the determinant Hamiltonian and its Cartesian derivatives.
    """
    H, dx, dk, adj, npara, nperp = _dispersion_core(
        omega, k, Bvec, temps, denses, masses, charges, Te, ne, nhrms,
        grad_B, grad_Te, grad_ne, grad_temps, grad_denses, dielectric_model)
    return H, dx, dk


@njit
def dispersion_residual(omega, k, plasma, gradients, masses, charges, nhrms,
                        dielectric_model="hot"):
    """
    Return H and the first-order distance to H=0 in wave-number space.

    The error is abs(H)/norm(dH_dk), in rad/m, on a regular branch.
    A nonfinite or numerically vanishing gradient gives an infinite error.
    Plasma and gradients follow the compiled background tuple contract.
    """
    B, Te, ne, temps, denses = plasma
    grad_B, grad_Te, grad_ne, grad_temps, grad_denses = gradients
    H, _, dH_dk = _dispersion(
        omega, k, B, temps, denses, masses, charges, Te, ne, nhrms,
        grad_B, grad_Te, grad_ne, grad_temps, grad_denses, dielectric_model)
    norm = np.linalg.norm(dH_dk)
    if not np.isfinite(H) or not np.isfinite(norm) or norm <= np.finfo(np.float64).tiny:
        return H, np.inf
    return H, abs(H)/norm


@njit
def ray_rates(omega, k, plasma, gradients, masses, charges, nhrms, orientation,
              dielectric_model="hot"):
    """
    Return H, dx/ds, dk/ds, and power optical depth per metre.

    plasma and gradients follow the compiled background tuple contract.
    orientation is -sign(dH/domega) on the initialized regular branch.
    Absorption uses the weak-damping adjugate contraction with the selected
    collisionless dielectric, using the exp(-i*omega*t) convention. Mixed
    modes retain the same selected hot components in the anti-Hermitian part.
    """
    B, Te, ne, temps, denses = plasma
    grad_B, grad_Te, grad_ne, grad_temps, grad_denses = gradients
    H, dx, dk, adj, npara, nperp = _dispersion_core(
        omega, k, B, temps, denses, masses, charges, Te, ne, nhrms,
        grad_B, grad_Te, grad_ne, grad_temps, grad_denses, dielectric_model)
    norm = np.linalg.norm(dk)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError('The ray tangent is undefined')
    count = len(temps)
    epsilon = epsilonr_pl_hot_std(
        omega, B, temps, denses, masses, charges, Te, ne, npara, nperp,
        nhrms, np.ones((count+1, 8), dtype=np.int32), np.int32(1),
        np.zeros(count+1))
    anti = (epsilon-epsilon.conj().T)/(2j)
    if dielectric_model != "hot":
        # The replaced collisionless cold components have no anti-Hermitian part.
        anti = _select_mixed_dielectric(
            anti, np.zeros((3, 3), dtype=np.complex128), dielectric_model)
    absorption = np.trace(adj @ anti).real
    alpha = -2*orientation*absorption/norm
    tangent = orientation*dk/norm
    force = -orientation*dx/norm
    if (not np.isfinite(H) or not np.isfinite(alpha)
            or not np.all(np.isfinite(tangent)) or not np.all(np.isfinite(force))):
        raise ValueError('Nonfinite ray rates')
    return H, tangent, force, alpha


def _array(value, shape, name):
    """
    Normalize a finite real array, checking its shape before JIT entry.
    """
    if np.iscomplexobj(value):
        raise ValueError(f'{name} must be real')
    result = np.ascontiguousarray(value, dtype=np.float64)
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f'{name} must be finite with shape {shape}')
    return result


def dispersion(omega, k, plasma, plasma_gradients, dielectric_model="hot"):
    """
    Return H, dH_dx, dH_dk for a local Cartesian, fixed-frequency plasma.

    omega: positive angular frequency (rad/s); k: real Cartesian (3,), rad/m.
    plasma keys: B (3,) in T; Te, ne scalars; temps, denses, masses, charges
    ion arrays (N,) in eV, m^-3, kg, and integer charge numbers; nhrms integer
    in [0, 20]. Te is in eV and ne in m^-3. All temperatures and masses must
    be positive; densities must be nonnegative. Charge numbers are nonzero.

    plasma_gradients keys: B (3,3), Te (3,), ne (3,), temps (N,3), denses
    (N,3). The trailing axis is Cartesian position: B[i,j] means dB_i/dx_j.
    Masses, charges, and harmonic count are constant. Supply explicit zeros
    for uniform quantities. Exactly parallel/perpendicular propagation and
    zero magnetic field are unsupported. Evaluation uses zero added
    collisions and Hermitian projection.
    dielectric_model="hot" uses the full LKplasma tensor; "hot_xx_yy" keeps
    its local xx/yy and uses collisionless cold values for other entries.
    "hot_xx_yy_xz" additionally retains the hot xz/zx pair.
    Local z follows B and local x follows k_perp. The selected tensor and
    all analytic derivatives use the same model.

    The numerical kernel uses analytic derivatives and Numba nopython mode.
    The returned float and two real (3,) arrays use the unscaled determinant
    Hamiltonian; the associated ray parameter is not physical time.
    """
    if dielectric_model not in DIELECTRIC_MODELS:
        raise ValueError('dielectric_model must be "hot", "hot_xx_yy", or "hot_xx_yy_xz"')
    if not np.isscalar(omega) or np.iscomplexobj(omega) or not np.isfinite(omega) or omega <= 0:
        raise ValueError('omega must be a finite positive scalar')
    temps = np.asarray(plasma['temps'])
    if temps.ndim != 1:
        raise ValueError('temps must be one dimensional')
    count = len(temps)
    vectors = {key: _array(plasma[key], (count,), key)
               for key in ('temps', 'denses', 'masses', 'charges')}
    if (np.any(vectors['temps'] <= 0) or np.any(vectors['masses'] <= 0)
            or np.any(vectors['denses'] < 0)):
        raise ValueError('Ion temperatures/masses must be positive and densities nonnegative')
    charges = vectors['charges']
    if np.any(charges == 0) or np.any(charges != np.floor(charges)):
        raise ValueError('charges must be nonzero integer charge numbers')
    scalars = {}
    for key in ('Te', 'ne'):
        value = plasma[key]
        if not np.isscalar(value) or np.iscomplexobj(value) or not np.isfinite(value):
            raise ValueError(f'{key} must be a finite real scalar')
        scalars[key] = float(value)
    if scalars['Te'] <= 0 or scalars['ne'] < 0:
        raise ValueError('Te must be positive and ne nonnegative')
    nhrms = plasma['nhrms']
    if not np.isscalar(nhrms) or np.iscomplexobj(nhrms) or not 0 <= nhrms <= 20 or nhrms != int(nhrms):
        raise ValueError('nhrms must be an integer in [0, 20]')

    gradients = {key: _array(plasma_gradients[key], shape, f'gradient {key}')
                 for key, shape in (('B', (3, 3)), ('Te', (3,)), ('ne', (3,)),
                                    ('temps', (count, 3)), ('denses', (count, 3)))}

    return _dispersion(float(omega), _array(k, (3,), 'k'),
                       _array(plasma['B'], (3,), 'B'), vectors['temps'],
                       vectors['denses'], vectors['masses'], charges, scalars['Te'],
                       scalars['ne'], int(nhrms), gradients['B'], gradients['Te'],
                       gradients['ne'], gradients['temps'], gradients['denses'],
                       dielectric_model)
