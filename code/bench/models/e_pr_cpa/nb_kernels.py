"""Numba kernels for e-PR-CPA (2026-10-02).

``ssi_nb``: the damped successive substitution of EPRCPA._assoc_ssi (Chabab 2019 Eq. 29).

``F_nb``: the whole reduced residual Helmholtz energy EPRCPA._F (cubic PR-1978, Wertheim
association, MSA + Born with the Uematsu-Franck / Simonin dielectric constant), for the
model's DEFAULT options (dielectric_mode "full", msa_uses = born_uses = "D", simonin_basis
"x_ions", x_ion_denominator "total"; delta_minus_one either way).  Line-for-line the same
formulas and summation order as the Python, evaluated in complex arithmetic so the
complex-step derivatives of the caller (dF/dV, dF/dn_i) work unchanged.  Per-species data
come in as flat arrays.

Returns (F, assoc_sweeps, msa_iters, status): status 0 = ok, 1 = association did not
converge, 2 = MSA did not converge (the caller raises, as the Python does).
"""
import math

import numpy as np
from numba import njit


@njit(cache=True)
def ssi_nb(cw, cc, d_ww, d_wc, maxiter, tol):
    z = cw * 0.0
    Xa = 0.2 + z
    Xd = 0.2 + z
    Xc = 0.2 + z
    err = np.inf
    for it in range(maxiter):
        Xa_n = 1.0 / (1.0 + 2.0 * cw * Xd * d_ww)
        Xd_n = 1.0 / (1.0 + 2.0 * cw * Xa * d_ww + cc * Xc * d_wc)
        Xc_n = 1.0 / (1.0 + 2.0 * cw * Xd * d_wc)
        err = abs(Xa_n - Xa) + abs(Xd_n - Xd) + abs(Xc_n - Xc)
        Xa = 0.5 * (Xa + Xa_n)
        Xd = 0.5 * (Xd + Xd_n)
        Xc = 0.5 * (Xc + Xc_n)
        if err < tol:
            return Xa, Xd, Xc, it + 1, err, True
    return Xa, Xd, Xc, maxiter, err, False


@njit(cache=True)
def _uematsu_franck(Ts, rs):
    return (1.0
            + (7.62571 / Ts) * rs
            + (244.003 / Ts - 140.569 + 27.7841 * Ts) * rs ** 2
            + (-96.2805 / Ts + 41.7909 * Ts - 10.2099 * Ts ** 2) * rs ** 3
            + (-45.2059 / Ts ** 2 + 84.6395 / Ts - 35.8644) * rs ** 4)


@njit(cache=True)
def F_nb(T, V, n, a0, b, m, Tref, Zc, sig, K, iw, ic, eps_w, beta_w, beta_c, dm1,
         alpha_sim, x_scale, R, NAV, E_CHG, EPS0, M_W, UF_T0, UF_RHO0,
         assoc_maxiter, assoc_tol, msa_maxiter, msa_rtol):
    nsp = n.shape[0]
    ntot = 0.0 + 0.0j
    for i in range(nsp):
        ntot = ntot + n[i]
    # --- cubic (PR-1978)
    a_i = np.empty(nsp)
    for i in range(nsp):
        t = 1.0 + m[i] * (1.0 - math.sqrt(T / Tref[i]))
        a_i[i] = a0[i] * t * t
    nb = 0.0 + 0.0j
    for i in range(nsp):
        nb = nb + n[i] * b[i]
    n2a = 0.0 + 0.0j
    for i in range(nsp):
        for j in range(nsp):
            n2a = n2a + (n[i] * n[j] * math.sqrt(a_i[i] * a_i[j]) * (1.0 - K[i, j]))
    sq2 = math.sqrt(2.0)
    F_pr = (-ntot * np.log(1.0 - nb / V)
            - n2a / (2.0 * sq2 * R * T * nb)
            * np.log((V + (1.0 + sq2) * nb) / (V + (1.0 - sq2) * nb)))
    # --- association (Wertheim)
    F_as = 0.0 + 0.0j
    nsw = 0
    if iw >= 0:
        bmix = nb / ntot
        rho = ntot / V
        eta = bmix * rho / 4.0
        g = 1.0 / (1.0 - 1.9 * eta)
        ex_w = math.exp(eps_w / (R * T))
        ex_c = math.exp(eps_w / (2.0 * R * T))
        if dm1:
            ex_w = ex_w - 1.0
            ex_c = ex_c - 1.0
        d_ww = g * ex_w * b[iw] * beta_w
        d_wc = 0.0 + 0.0j
        if ic >= 0:
            b_wc = 0.5 * (b[iw] + b[ic])
            d_wc = g * ex_c * b_wc * beta_c
        cw = n[iw] / V
        cc = n[ic] / V if ic >= 0 else 0.0 + 0.0j
        Xa, Xd, Xc, nsw, err, ok = ssi_nb(cw, cc, d_ww, d_wc, assoc_maxiter, assoc_tol)
        if not ok:
            return 0.0 + 0.0j, nsw, 0, 1
        F_as = n[iw] * (2.0 * (np.log(Xa) + (1.0 - Xa) / 2.0)
                        + 2.0 * (np.log(Xd) + (1.0 - Xd) / 2.0))
        if ic >= 0 and d_wc != 0.0:
            F_as = F_as + n[ic] * (np.log(Xc) + (1.0 - Xc) / 2.0)
    # --- electrolyte terms (MSA + Born)
    F_msa = 0.0 + 0.0j
    F_born = 0.0 + 0.0j
    nit = 0
    nion = 0
    for i in range(nsp):
        if Zc[i] != 0:
            nion += 1
    if nion > 0 and iw >= 0:
        rho_w = n[iw] * M_W / V
        sion = 0.0 + 0.0j
        for i in range(nsp):
            if Zc[i] != 0:
                sion = sion + n[i]
        x_ions = sion / ntot
        Ds = _uematsu_franck(T / UF_T0, rho_w / UF_RHO0)
        D = Ds / (1.0 + alpha_sim * x_scale * x_ions)
        a2 = NAV * E_CHG ** 2 / (EPS0 * D * R * T)
        sz = 0.0 + 0.0j
        for i in range(nsp):
            if Zc[i] != 0:
                sz = sz + n[i] * Zc[i] ** 2
        kap2 = a2 * NAV * sz / V
        gam = 0.5 * np.sqrt(kap2)
        converged = False
        for it in range(msa_maxiter):
            s2 = 0.0 + 0.0j
            for i in range(nsp):
                if Zc[i] != 0:
                    s2 = s2 + (n[i] / V) * (Zc[i] / (1.0 + gam * sig[i])) ** 2
            gam_n = 0.5 * np.sqrt(a2 * NAV * s2)
            nit = it + 1
            if abs(gam_n - gam) < msa_rtol * abs(gam_n):
                gam = gam_n
                converged = True
                break
            gam = gam_n
        if not converged:
            return 0.0 + 0.0j, nsw, nit, 2
        s1 = 0.0 + 0.0j
        for i in range(nsp):
            if Zc[i] != 0:
                s1 = s1 + (n[i] * Zc[i] ** 2 * gam / (1.0 + gam * sig[i]))
        F_msa = (-(a2 / (4.0 * math.pi)) * s1 + V * gam ** 3 / (3.0 * math.pi * NAV))
        sb = 0.0 + 0.0j
        for i in range(nsp):
            if Zc[i] != 0:
                sb = sb + n[i] * Zc[i] ** 2 / sig[i]
        F_born = (-(NAV * E_CHG ** 2 / (4.0 * math.pi * EPS0 * R * T))
                  * (1.0 - 1.0 / D) * sb)
    return F_pr + F_as + F_msa + F_born, nsw, nit, 0
