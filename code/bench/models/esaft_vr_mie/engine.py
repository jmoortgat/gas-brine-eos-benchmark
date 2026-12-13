"""Hybrid eSAFT-VR Mie engine.

Numeric core layout
-------------------
- a_mono + a_chain : sgtpy (Chaparro & Mejia) SAFT-VR Mie mixture object,
  built with association DISABLED and all cross dispersion energies
  imposed through sgtpy's native kij(T) = k0 + k1*T + k2*T^2 + k3/T
  machinery (sgtpy applies kij inside the Lafitte combining rule,
  Novak eq 12).
- a_assoc : native Wertheim TPT1 with the Dufal 2015 polynomial kernel
  I(rho*, T*) and constant bonding volumes (Selam eq 8-11; water 2A2B
  with eps_HB/kB = 1600 K, K_AB = 496.66 A^3; CO2 one electron-acceptor
  site cross-associating with the water electron-donor sites, Novak
  T1/T2).  sgtpy's own association kernel (geometric rc/rd bonding
  volume with a hard-sphere RDF) is NOT the kernel the Selam/Novak
  parameterization was fitted with, hence the native term.
- a_DH : Debye-Hueckel, Selam eqs 12-16, characteristic diameter =
  Barker-Henderson diameter of each ion (Selam eq 19).
- a_Born : Born solvation, Selam eq 18, Rashin-Honig cavity diameters.
- eps_r : Zuo-Furst pure-water correlation (Selam eq 17/T1); composition
  and volume dependence neglected (both papers).

Phase-level properties (fugacity coefficients, density roots, phase
equilibrium) are produced by numerical differentiation of the total
residual Helmholtz function; conventions follow Selam eqs 29-36.
"""
import numpy as np

from .params import (KB, NA, EC, EPS0, RGAS, WATER, GASES, IONS,
                     ION_LAMBDA_R, ION_LAMBDA_A, KIJ_H2O_GAS,
                     CO2_CROSS_ASSOC, EPS_GAS_ION, eps_r_water,
                     london_eps_K)
from .dufal_kernel import dufal_I

A2M = 1e-10  # Angstrom -> m

# Pure-water psat loop: the 1e-10 target sits below the finite-difference
# noise floor of lnphi, so the loop habitually runs to the cap.  Falling
# off it used to return the last iterate silently; PSAT_ACCEPT is the
# tolerance actually verified before a capped result is handed back (see
# the matching block in esaft_vr_mie/model.py).
PSAT_MAXITER = 60
PSAT_TOL = 1e-10
PSAT_ACCEPT = 1e-5

# Association-site Newton (3-site class system, _a_assoc).  Quadratic, so
# 50 steps is generous, but the result feeds straight into the Helmholtz
# free energy: exhausting it is a failure, not a last-iterate hand-off.
ASSOC_MAXITER = 50
ASSOC_TOL = 1e-14

# 64-point Gauss-Legendre nodes for the BH-diameter integral (Selam eq 19)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def mie_C(lr, la):
    """Mie prefactor, Selam eq 5."""
    return lr / (lr - la) * (lr / la) ** (la / (lr - la))


def bh_diameter_A(sigma, eps_K, lr, la, T):
    """Barker-Henderson diameter [Angstrom], Selam eq 19.

    d = int_0^sigma (1 - exp(-u(r)/kT)) dr with the Mie potential.
    """
    C = mie_C(lr, la)
    # map GL nodes to (0, sigma)
    r = 0.5 * sigma * (_GL_X + 1.0)
    w = 0.5 * sigma * _GL_W
    sr = sigma / r
    u_over_T = C * eps_K * (sr ** lr - sr ** la)  # u/kB [K]
    expo = np.clip(-u_over_T / T, -700.0, 0.0)
    return float(np.sum(w * (1.0 - np.exp(expo))))


class Engine:
    """Helmholtz-level engine over a mutable parameter store.

    ``store`` is a flat dict (see model.ESaftVRMie.published_params) with
    per-ion sigma / eps0_wi / eps1_wi / eps_gas_ion entries plus the
    gas-water kij coefficients and CO2 cross-association parameters.
    """

    def __init__(self, store):
        self.store = store
        self._eos_cache = {}
        self._bh_cache = {}
        self.reset_counters()

    # ------------------------------------------- cost instrumentation
    def reset_counters(self):
        """Zero the cost counters (integer increments only; negligible
        against one ares_total evaluation).  Read by the model layer
        for bench/run_cost_sweep.py."""
        self.n_ares = 0           # ares_total kernel evaluations
        self.n_assoc_inner = 0    # association-site Newton iterations
        self.n_density_inner = 0  # density-root Newton iterations

    # ------------------------------------------------------------ params
    def invalidate(self):
        self._eos_cache.clear()
        self._bh_cache.clear()

    def _comp_params(self, name):
        """(ms, sigma_A, lr, la, eps_K) for any species name."""
        s = self.store
        if name == "h2o":
            return (WATER["ms"], WATER["sigma"], WATER["lambda_r"],
                    WATER["lambda_a"], WATER["eps"])
        if name in GASES:
            g = GASES[name]
            return (g["ms"], g["sigma"], g["lambda_r"], g["lambda_a"],
                    g["eps"])
        # ion: sigma refittable; eps_ii from the London relation
        # (Selam eq 22 with i = j)
        ion = IONS[name]
        sig = s[f"sigma_{name}"]
        eps_ii = london_eps_K(ion["alpha0"], ion["alpha0"],
                              ion["ion_pot"], ion["ion_pot"], sig)
        return (1.0, sig, ION_LAMBDA_R, ION_LAMBDA_A, eps_ii)

    def _pair_kij(self, ni, nj):
        """(k0, k1, k2, k3) imposing the published cross energy on the
        combining rule eps_CR_ij = sqrt(eps_i eps_j sigma_i^3 sigma_j^3)
        / sigma_ij^3 (Novak eq 12); kij(T) = 1 - eps_target(T)/eps_CR."""
        s = self.store
        pi, pj = self._comp_params(ni), self._comp_params(nj)
        si, sj = pi[1], pj[1]
        sij3 = ((si + sj) / 2.0) ** 3
        cr = np.sqrt(pi[4] * pj[4] * si ** 3 * sj ** 3) / sij3
        pair = tuple(sorted((ni, nj)))
        names = set(pair)
        if "h2o" in names and (names & set(GASES)):
            gas = (names - {"h2o"}).pop()
            k0 = s[f"kij0_h2o_{gas}"]
            k1 = s[f"kij1_h2o_{gas}"]
            k2 = s[f"kij2_h2o_{gas}"]
            return (k0, k1, k2, 0.0)
        if "h2o" in names:                     # water-ion, Novak eq 23
            ion = (names - {"h2o"}).pop()
            e0 = s[f"eps0_wi_{ion}"]
            e1 = s[f"eps1_wi_{ion}"]
            # eps_wi(T) = e0*(1 - e1/T)  ->  kij = (1 - e0/cr) + (e0*e1/cr)/T
            return (1.0 - e0 / cr, 0.0, 0.0, e0 * e1 / cr)
        if names & set(GASES):                 # gas-ion, Novak T8
            gas = (names & set(GASES)).pop()
            ion = (names - {gas}).pop()
            eps = s[f"eps_{gas}_{ion}"]
            return (1.0 - eps / cr, 0.0, 0.0, 0.0)
        # ion-ion, Selam eq 22 (predictive London/Hudson-McCoubrey)
        ii, jj = IONS[ni], IONS[nj]
        eps = london_eps_K(ii["alpha0"], jj["alpha0"], ii["ion_pot"],
                           jj["ion_pot"], (si + sj) / 2.0)
        return (1.0 - eps / cr, 0.0, 0.0, 0.0)

    # --------------------------------------------------------- sgtpy eos
    def _get_eos(self, species):
        """sgtpy SAFT-VR Mie mixture eos (mono + chain only)."""
        key = tuple(species)
        if key in self._eos_cache:
            return self._eos_cache[key]
        from sgtpy import component, mixture, saftvrmie
        names = list(species)
        if len(names) == 1:          # sgtpy mixture needs >= 2 components
            names = names + names    # duplicate; used with x = [1, 0]
        comps = []
        for n in names:
            ms, sig, lr, la, eps = self._comp_params(n)
            comps.append(component(n, ms=ms, sigma=sig, eps=eps,
                                   lambda_r=lr, lambda_a=la))
        mix = mixture(comps[0], comps[1])
        for c in comps[2:]:
            mix.add_component(c)
        nc = len(names)
        K0 = np.zeros((nc, nc))
        K1 = np.zeros((nc, nc))
        K2 = np.zeros((nc, nc))
        K3 = np.zeros((nc, nc))
        for i in range(nc):
            for j in range(i + 1, nc):
                if names[i] == names[j]:
                    continue         # duplicated pure component
                k0, k1, k2, k3 = self._pair_kij(names[i], names[j])
                K0[i, j] = K0[j, i] = k0
                K1[i, j] = K1[j, i] = k1
                K2[i, j] = K2[j, i] = k2
                K3[i, j] = K3[j, i] = k3
        mix.kij_saft(K0, K1, K2, K3)
        eos = saftvrmie(mix)
        self._eos_cache[key] = eos
        return eos

    # ------------------------------------------------- helper quantities
    def _bh_ion(self, ion, T):
        key = (ion, round(float(T), 8), self.store[f"sigma_{ion}"])
        if key not in self._bh_cache:
            ms, sig, lr, la, eps = self._comp_params(ion)
            self._bh_cache[key] = bh_diameter_A(sig, eps, lr, la, T)
        return self._bh_cache[key]

    def _eps_wc_K(self, T):
        """Mie cross energy water-CO2 [K] incl. kij(T) (for the kernel
        reduced temperature)."""
        pw, pc = self._comp_params("h2o"), self._comp_params("co2")
        sij3 = ((pw[1] + pc[1]) / 2.0) ** 3
        cr = np.sqrt(pw[4] * pc[4] * pw[1] ** 3 * pc[1] ** 3) / sij3
        s = self.store
        kij = (s["kij0_h2o_co2"] + s["kij1_h2o_co2"] * T
               + s["kij2_h2o_co2"] * T * T)
        return cr * (1.0 - kij)

    # ------------------------------------------------- Helmholtz pieces
    def _a_assoc(self, species, x, rhoN, T):
        """Native Wertheim association (Selam eqs 8-11, Dufal kernel).

        Water: 2 proton (P) + 2 electron (N) sites; P-N bonding only.
        CO2: 1 electron-acceptor site bonding to water N sites.
        """
        if "h2o" not in species:
            return 0.0
        iw = species.index("h2o")
        xw = x[iw]
        if xw <= 0.0:
            return 0.0
        has_co2 = "co2" in species
        xc = x[species.index("co2")] if has_co2 else 0.0

        # one-fluid vdW sigma^3 (Dufal 2015 eq 40; mole-fraction weights
        # and molecular density, following the teqp reference
        # implementation validated against Dufal's water)
        sig = np.array([self._comp_params(n)[1] for n in species]) * A2M
        sij3 = ((sig[:, None] + sig[None, :]) / 2.0) ** 3
        sigma3_x = float(x @ sij3 @ x)
        rho_star = rhoN * sigma3_x

        s = self.store
        # water-water Delta (Selam eq 10: Delta = F * K_AB * I)
        F_ww = np.expm1(WATER["eps_hb"] / T)
        I_ww = dufal_I(rho_star, T / WATER["eps"], WATER["lambda_r"])
        d_ww = max(F_ww * WATER["K_ab"] * 1e-30 * I_ww, 0.0)

        rho_w = xw * rhoN
        A = 2.0 * rho_w * d_ww
        # water-only closed form: X*(1 + A*X) = 1
        X0 = 1.0 if A <= 0 else (-1.0 + np.sqrt(1.0 + 4.0 * A)) / (2.0 * A)

        if not has_co2 or xc <= 0.0:
            Xp = Xn = X0
            a = xw * (2.0 * (np.log(Xp) - Xp / 2.0 + 0.5)
                      + 2.0 * (np.log(Xn) - Xn / 2.0 + 0.5))
            return float(a)

        # CO2 solvation (Novak): Delta water(N)-CO2(P); pair lambda_r
        # from the Lafitte combining rule (Novak eq 14)
        lr_wc = 3.0 + np.sqrt((WATER["lambda_r"] - 3.0)
                              * (GASES["co2"]["lambda_r"] - 3.0))
        F_wc = np.expm1(s["epsHB_h2o_co2"] / T)
        I_wc = dufal_I(rho_star, T / self._eps_wc_K(T), lr_wc)
        d_wc = max(F_wc * s["Kab_h2o_co2"] * 1e-30 * I_wc, 0.0)
        rho_c = xc * rhoN
        B = rho_c * d_wc
        C = 2.0 * rho_w * d_wc

        if not np.isfinite(d_ww + d_wc):
            return float("nan")
        Xp, Xn, Xg = X0, X0, 1.0 / (1.0 + C * X0)
        step = float("inf")
        for _it_as in range(ASSOC_MAXITER):  # Newton on the 3-site system
            self.n_assoc_inner += 1  # cost instrumentation
            R = np.array([Xp * (1.0 + A * Xn) - 1.0,
                          Xn * (1.0 + A * Xp + B * Xg) - 1.0,
                          Xg * (1.0 + C * Xn) - 1.0])
            J = np.array([[1.0 + A * Xn, A * Xp, 0.0],
                          [A * Xn, 1.0 + A * Xp + B * Xg, B * Xn],
                          [0.0, C * Xg, 1.0 + C * Xn]])
            try:
                dX = np.linalg.solve(J, -R)
            except np.linalg.LinAlgError:
                return float("nan")
            Xp = min(max(Xp + dX[0], 1e-12), 1.0)
            Xn = min(max(Xn + dX[1], 1e-12), 1.0)
            Xg = min(max(Xg + dX[2], 1e-12), 1.0)
            step = float(np.max(np.abs(dX)))
            if step < ASSOC_TOL:
                break
        else:
            # Never hand an unconverged site-fraction set to the free
            # energy: NaN propagates into the density Newton, which
            # already treats a non-finite pressure as a failed step, and
            # on into the flash -- visible, unlike the last iterate.
            if not (np.isfinite(step) and step < 1e-10):
                return float("nan")
        a = xw * (2.0 * (np.log(Xp) - Xp / 2.0 + 0.5)
                  + 2.0 * (np.log(Xn) - Xn / 2.0 + 0.5))
        a += xc * (np.log(Xg) - Xg / 2.0 + 0.5)
        return float(a)

    @staticmethod
    def _chi(y):
        """Selam eq 15 with a series branch for small y."""
        if y < 1e-2:
            return 1.0 - 0.75 * y + 0.6 * y * y - 0.5 * y ** 3
        return 3.0 / y ** 3 * (1.5 + np.log1p(y) - 2.0 * (1.0 + y)
                               + 0.5 * (1.0 + y) ** 2)

    def _a_elec(self, species, x, rhoN, T):
        """Debye-Hueckel (Selam eqs 12-16) + Born (Selam eq 18)."""
        ions = [(i, n) for i, n in enumerate(species) if n in IONS]
        if not ions:
            return 0.0
        z = np.array([IONS[n]["z"] for _, n in ions], dtype=float)
        xi = np.array([x[i] for i, _ in ions])
        if float(xi @ (z * z)) <= 0.0:
            return 0.0
        epsr = eps_r_water(T)
        if epsr <= 1.0:
            raise ValueError(f"Zuo-Furst permittivity invalid at T={T} K")
        # eq 13: s = e^2/(4 pi eps0 epsr k T)   [m]
        s_len = EC ** 2 / (4.0 * np.pi * EPS0 * epsr * KB * T)
        # eq 14: kappa^2 = e^2/(eps0 epsr k T) * sum rho_i Z_i^2
        kappa = np.sqrt(EC ** 2 / (EPS0 * epsr * KB * T)
                        * rhoN * float(xi @ (z * z)))
        a_dh = 0.0
        for (i, n), zi in zip(ions, z):
            d_i = self._bh_ion(n, T) * A2M
            a_dh += x[i] * zi * zi * self._chi(kappa * d_i)
        a_dh *= -(1.0 / 3.0) * s_len * kappa
        # Born, eq 18 (d_born is the Rashin-Honig cavity diameter)
        born = 0.0
        for (i, n), zi in zip(ions, z):
            born += x[i] * zi * zi / (IONS[n]["d_born"] * A2M)
        a_born = (EC ** 2 / (4.0 * np.pi * EPS0 * KB * T)
                  * (1.0 / epsr - 1.0) * born)
        return float(a_dh + a_born)

    # -------------------------------------------------- total residual a
    def ares_total(self, species, x, rhoN, T):
        """Dimensionless residual Helmholtz a = A_res/(N kB T)."""
        self.n_ares += 1   # cost instrumentation: single hot kernel entry
        eos = self._get_eos(species)
        xx = np.asarray(x, dtype=float)
        if len(species) == 1:
            xx = np.array([1.0, 0.0])
        a = eos.ares(xx, rhoN, T)
        a += self._a_assoc(species, np.asarray(x, dtype=float), rhoN, T)
        a += self._a_elec(species, np.asarray(x, dtype=float), rhoN, T)
        return float(a)

    # ------------------------------------------------------ bulk P, rho
    def pressure(self, species, x, rhoN, T):
        """P [Pa] from a central difference of a(rho)."""
        h = 1e-6 * rhoN
        ap = self.ares_total(species, x, rhoN + h, T)
        am = self.ares_total(species, x, rhoN - h, T)
        dadrho = (ap - am) / (2.0 * h)
        return rhoN * KB * T * (1.0 + rhoN * dadrho)

    def density(self, species, x, T, P, phase, rho_guess=None):
        """Molecular density root [molecules/m3] of P(rho) = P."""
        x = np.asarray(x, dtype=float)
        ms = np.array([self._comp_params(n)[0] for n in species])
        sig = np.array([self._comp_params(n)[1] for n in species]) * A2M
        mbar = float(x @ ms)
        xs = x * ms / mbar
        sij3 = ((sig[:, None] + sig[None, :]) / 2.0) ** 3
        sigma3_x = float(xs @ sij3 @ xs)
        rho_cap = 0.70 * 6.0 / (np.pi * mbar * sigma3_x)  # eta ~ 0.70
        if rho_guess is not None:
            rho = min(rho_guess, rho_cap)
        elif phase == "V":
            rho = P / (KB * T)
        else:
            rho = 0.45 * 6.0 / (np.pi * mbar * sigma3_x)
        # Newton with numerical dP/drho
        for _ in range(80):
            self.n_density_inner += 1   # cost instrumentation
            f = self.pressure(species, x, rho, T) - P
            if not np.isfinite(f):
                rho *= 0.6
                continue
            h = 1e-4 * rho
            fp = self.pressure(species, x, rho + h, T)
            fm = self.pressure(species, x, rho - h, T)
            dP = (fp - fm) / (2.0 * h)
            if not np.isfinite(dP) or dP <= 0.0:  # unstable branch; nudge
                rho = min(rho * (1.05 if phase == "L" else 0.7), rho_cap)
                continue
            step = f / dP
            new = rho - step
            if new <= 0.0:
                new = rho / 2.0
            if phase == "L" and new < 0.3 * rho:
                new = 0.3 * rho
            rho = min(new, rho_cap)
            if abs(step) < 1e-10 * rho:
                return rho
        # fallback: bracket scan
        grid = np.geomspace(1e-8 * rho_cap, rho_cap, 500)
        vals = np.array([self.pressure(species, x, r, T) - P
                         for r in grid])
        roots = []
        for i in range(len(grid) - 1):
            if not (np.isfinite(vals[i]) and np.isfinite(vals[i + 1])):
                continue
            if vals[i] * vals[i + 1] < 0:
                from scipy.optimize import brentq
                r = brentq(lambda rr: self.pressure(species, x, rr, T) - P,
                           grid[i], grid[i + 1], xtol=1e-2)
                # keep mechanically stable roots only
                hh = 1e-5 * r
                slope = (self.pressure(species, x, r + hh, T)
                         - self.pressure(species, x, r - hh, T))
                if slope > 0:
                    roots.append(r)
        if not roots:
            raise RuntimeError(
                f"no density root: {species}, T={T}, P={P}, phase={phase}")
        return max(roots) if phase == "L" else min(roots)

    # -------------------------------------------------------- fugacities
    def lnphi(self, species, x, T, P, phase, rho_guess=None):
        """(lnphi array, rhoN) at (T, P, x) for the requested phase.

        ln phi_i = d(A_res/RT)/dn_i - ln Z  (Selam eq 29) via central
        differences of F(n, V) = n_tot * a(x, rho, T) at constant V.
        """
        x = np.asarray(x, dtype=float)
        rhoN = self.density(species, x, T, P, phase, rho_guess=rho_guess)
        V = NA / rhoN                       # m3 per (1 mol total)
        n0 = x.copy()                       # n_tot = 1 mol

        def F(n):
            nt = float(np.sum(n))
            return nt * self.ares_total(species, n / nt, nt * NA / V, T)

        lnph = np.full(len(x), np.nan)
        Z = P * V / (RGAS * T)
        for i in range(len(x)):
            if x[i] <= 0.0:
                continue
            h = min(1e-5, 0.4 * x[i])
            np_ = n0.copy(); np_[i] += h
            nm_ = n0.copy(); nm_[i] -= h
            dFdn = (F(np_) - F(nm_)) / (2.0 * h)
            lnph[i] = dFdn - np.log(Z)
        return lnph, rhoN

    # --------------------------------------------------- pure-water psat
    def psat_water(self, T):
        """Pure-water saturation pressure [Pa] (Selam eq 36 with x_w=1)."""
        # Antoine-type start (fit to IAPWS, adequate as an initial guess)
        P = 1e5 * 10.0 ** (5.20389 - 1733.926 / (T - 39.485))
        sp = ("h2o",)
        xx = np.array([1.0])
        rho_l = None
        rho_v = None
        d = float("inf")
        for _ in range(PSAT_MAXITER):
            lp_l, rho_l = self.lnphi(sp, xx, T, P, "L", rho_guess=rho_l)
            lp_v, rho_v = self.lnphi(sp, xx, T, P, "V", rho_guess=rho_v)
            ratio = np.exp(lp_l[0] - lp_v[0])
            P_new = P * ratio
            d = abs(P_new / P - 1.0)
            if d < PSAT_TOL:
                return P_new
            P = P_new
        # Cap reached.  The 1e-10 target is below this kernel's
        # finite-difference noise floor, so most calls land here; accept
        # only a demonstrable stall, never a diverging iterate.
        if not (np.isfinite(d) and d <= PSAT_ACCEPT and np.isfinite(P)):
            raise RuntimeError(
                f"eSAFT-VR Mie pure-water psat did not converge at "
                f"T={T} K ({PSAT_MAXITER} iterations; last relative step "
                f"{d:.3e} > {PSAT_ACCEPT:g})")
        return P
