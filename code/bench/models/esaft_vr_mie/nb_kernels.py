"""Numba kernels for the native (Python) layers of the eSAFT-VR Mie engine.

PROTOTYPE (2026-10-02).  The association (Wertheim, Dufal kernel) and electrolyte
(Debye-Hueckel + Born) terms are evaluated about 10^4 times per solubility point; in
plain Python/NumPy they take ~90 % of the time (cProfile).  These functions are line-for-line
the same formulas as Engine._a_assoc / Engine._a_elec, written for numba.njit on scalars and
small arrays, with everything that depends only on (species, T) -- the Dufal kernel
polynomial coefficients, the Barker-Henderson ion diameters, the permittivity -- precomputed
once per temperature by the engine (engine_teqp_nb.NumbaTeqpEngine).

Numerical differences from the NumPy engine are rounding-level only: the 3x3 association
Newton solves by Gaussian elimination instead of LAPACK, the Dufal polynomial is summed by
Horner's rule, and x @ sij3 @ x is accumulated in a different order.
"""
import numpy as np
from numba import njit

ASSOC_MAXITER = 50
ASSOC_TOL = 1e-14


@njit(cache=True)
def _horner(c, x):
    r = 0.0
    for k in range(c.shape[0] - 1, -1, -1):
        r = r * x + c[k]
    return r


@njit(cache=True)
def _solve3(J, R, out):
    """Solve J dX = R for a 3x3 system by Gaussian elimination with partial pivoting.
    Returns False if singular."""
    a = J.copy()
    b = R.copy()
    for col in range(3):
        piv = col
        big = abs(a[col, col])
        for r in range(col + 1, 3):
            if abs(a[r, col]) > big:
                big = abs(a[r, col])
                piv = r
        if big == 0.0 or not np.isfinite(big):
            return False
        if piv != col:
            for c in range(3):
                t = a[col, c]; a[col, c] = a[piv, c]; a[piv, c] = t
            t = b[col]; b[col] = b[piv]; b[piv] = t
        for r in range(col + 1, 3):
            f = a[r, col] / a[col, col]
            for c in range(col, 3):
                a[r, c] -= f * a[col, c]
            b[r] -= f * b[col]
    for r in range(2, -1, -1):
        s = b[r]
        for c in range(r + 1, 3):
            s -= a[r, c] * out[c]
        out[r] = s / a[r, r]
    return True


@njit(cache=True)
def a_assoc_nb(x, rhoN, iw, ic, sij3, F_ww, K_ww, ca_ww, F_wc, K_wc, ca_wc):
    """Association Helmholtz term; returns (a, newton_iterations)."""
    if iw < 0:
        return 0.0, 0
    xw = x[iw]
    if xw <= 0.0:
        return 0.0, 0
    xc = x[ic] if ic >= 0 else 0.0
    n = x.shape[0]
    s3 = 0.0
    for i in range(n):
        for j in range(n):
            s3 += x[i] * sij3[i, j] * x[j]
    rho_star = rhoN * s3
    I_ww = _horner(ca_ww, rho_star)
    d_ww = max(F_ww * K_ww * I_ww, 0.0)
    rho_w = xw * rhoN
    A = 2.0 * rho_w * d_ww
    X0 = 1.0 if A <= 0.0 else (-1.0 + np.sqrt(1.0 + 4.0 * A)) / (2.0 * A)
    if ic < 0 or xc <= 0.0:
        a = xw * (2.0 * (np.log(X0) - X0 / 2.0 + 0.5) + 2.0 * (np.log(X0) - X0 / 2.0 + 0.5))
        return a, 0
    I_wc = _horner(ca_wc, rho_star)
    d_wc = max(F_wc * K_wc * I_wc, 0.0)
    rho_c = xc * rhoN
    B = rho_c * d_wc
    C = 2.0 * rho_w * d_wc
    if not np.isfinite(d_ww + d_wc):
        return np.nan, 0
    Xp = X0
    Xn = X0
    Xg = 1.0 / (1.0 + C * X0)
    step = np.inf
    nit = 0
    converged = False
    R = np.empty(3)
    J = np.empty((3, 3))
    dX = np.empty(3)
    for _ in range(ASSOC_MAXITER):
        nit += 1
        R[0] = Xp * (1.0 + A * Xn) - 1.0
        R[1] = Xn * (1.0 + A * Xp + B * Xg) - 1.0
        R[2] = Xg * (1.0 + C * Xn) - 1.0
        J[0, 0] = 1.0 + A * Xn; J[0, 1] = A * Xp; J[0, 2] = 0.0
        J[1, 0] = A * Xn; J[1, 1] = 1.0 + A * Xp + B * Xg; J[1, 2] = B * Xn
        J[2, 0] = 0.0; J[2, 1] = C * Xg; J[2, 2] = 1.0 + C * Xn
        nR = -R
        if not _solve3(J, nR, dX):
            return np.nan, nit
        Xp = min(max(Xp + dX[0], 1e-12), 1.0)
        Xn = min(max(Xn + dX[1], 1e-12), 1.0)
        Xg = min(max(Xg + dX[2], 1e-12), 1.0)
        step = max(abs(dX[0]), abs(dX[1]), abs(dX[2]))
        if step < ASSOC_TOL:
            converged = True
            break
    if not converged:
        if not (np.isfinite(step) and step < 1e-10):
            return np.nan, nit
    a = xw * (2.0 * (np.log(Xp) - Xp / 2.0 + 0.5) + 2.0 * (np.log(Xn) - Xn / 2.0 + 0.5))
    a += xc * (np.log(Xg) - Xg / 2.0 + 0.5)
    return a, nit


@njit(cache=True)
def _chi(y):
    if y < 1e-2:
        return 1.0 - 0.75 * y + 0.6 * y * y - 0.5 * y ** 3
    return 3.0 / y ** 3 * (1.5 + np.log1p(y) - 2.0 * (1.0 + y) + 0.5 * (1.0 + y) ** 2)


@njit(cache=True)
def a_elec_nb(x, rhoN, ion_idx, z, d_i, born_w, kappa_pref, s_len, born_pref):
    """Debye-Hueckel + Born."""
    ni = ion_idx.shape[0]
    if ni == 0:
        return 0.0
    sz = 0.0
    for k in range(ni):
        sz += x[ion_idx[k]] * z[k] * z[k]
    if sz <= 0.0:
        return 0.0
    kappa = np.sqrt(kappa_pref * rhoN * sz)
    a_dh = 0.0
    born = 0.0
    for k in range(ni):
        xi = x[ion_idx[k]]
        a_dh += xi * z[k] * z[k] * _chi(kappa * d_i[k])
        born += xi * z[k] * z[k] * born_w[k]
    a_dh *= -(1.0 / 3.0) * s_len * kappa
    return a_dh + born_pref * born
