"""teqp-backed eSAFT-VR Mie engine (drop-in for :class:`.engine.Engine`).

Motivation (measured on the sgtpy hybrid engine): one solubility flash
costs ~1e4 ``ares_total`` kernel evaluations because every fugacity
coefficient is a central difference over composition and every density
root a Newton with finite-difference dP/drho — and each evaluation is
dominated by sgtpy's Python monomer+chain term (~460 us vs ~110 us for
the native association+electrolyte layers).  teqp (NIST, C++) evaluates
the same Lafitte 2013 SAFT-VR Mie monomer+chain term in ~7 us AND
exposes analytic derivatives (autodiff): ``get_Ar01/get_Ar02`` in
density and ``build_Psir_gradient_autodiff`` in composition.

Split
-----
- monomer + chain : teqp ``SAFT-VR-Mie`` model, one instance per
  (species tuple, T) — teqp's ``kmat`` is temperature-constant, so the
  published kij(T) = k0 + k1*T + k2*T^2 + k3/T machinery of the sgtpy
  engine is imposed by evaluating kij at the requested T and caching
  the model per temperature (construction ~0.4 ms, amortized over the
  thousands of evaluations of a flash at fixed T).
- association (Dufal kernel, incl. the CO2-solvation cross term with
  Novak's off-combining-rule eps_HB/K_AB), Debye-Hueckel, Born:
  UNCHANGED native Python from the base class.  teqp's own association
  term was not used: its canonical/Dufal association supports
  self-association but has no hook for the custom water-CO2 cross pair
  (eps_HB 1708.27 K / K_AB 577.2 A^3 with a kij(T)-corrected cross
  Mie energy in the kernel's reduced temperature), and keeping the
  association in Python preserves the refit parameter semantics
  bit-for-bit between backends.
- pressure : analytic rho*(da/drho) from teqp (Ar01) for the
  monomer+chain part + central difference over the cheap Python part
  (same 1e-6*rho step as the base engine).
- lnphi : analytic composition gradient from teqp
  (``build_Psir_gradient_autodiff`` -> mu_i^res/(RT)) for the
  monomer+chain part + the base engine's central difference restricted
  to the cheap Python part.

Known numerical difference vs the sgtpy backend
-----------------------------------------------
teqp and sgtpy agree on the monomer+chain a_res only to ~5e-6 relative
(measured; pure water and brine+gas mixtures alike).  This is an
implementation-level difference between the two Lafitte codes (e.g.
Barker-Henderson diameter quadrature), not a parameterization issue —
the kij(T) mapping above reproduces the sgtpy cross energies exactly.
Everything downstream (psat, densities, solubilities) therefore
reproduces the sgtpy backend to ~1e-5..1e-4 relative, NOT to machine
precision; the model class keeps ``engine="sgtpy"`` as the default so
all published/benchmark numbers stay bit-compatible.  Measured
agreement is pinned in tests/test_esaft_vr_mie.py.
"""
import numpy as np

from .params import KB, NA, RGAS
from .engine import Engine


class TeqpEngine(Engine):
    """Engine with teqp monomer+chain and analytic derivatives."""

    def __init__(self, store):
        self._teqp_cache = {}
        super().__init__(store)

    # ------------------------------------------------------------ params
    def invalidate(self):
        super().invalidate()
        self._teqp_cache.clear()

    # -------------------------------------------------------- teqp model
    def _get_teqp(self, species, T):
        """teqp SAFT-VR-Mie (monomer+chain) model with the engine's
        kij(T) frozen into ``kmat`` at this temperature."""
        key = (tuple(species), round(float(T), 10))
        m = self._teqp_cache.get(key)
        if m is not None:
            return m
        import teqp
        coeffs = []
        for n in species:
            ms, sig, lr, la, eps = self._comp_params(n)
            coeffs.append(dict(name=n, BibTeXKey="benchmark", m=ms,
                               sigma_Angstrom=sig, epsilon_over_k=eps,
                               lambda_r=lr, lambda_a=la))
        nc = len(species)
        kmat = [[0.0] * nc for _ in range(nc)]
        for i in range(nc):
            for j in range(i + 1, nc):
                k0, k1, k2, k3 = self._pair_kij(species[i], species[j])
                kij = k0 + k1 * T + k2 * T * T + k3 / T
                kmat[i][j] = kmat[j][i] = float(kij)
        m = teqp.make_model({"kind": "SAFT-VR-Mie",
                             "model": {"coeffs": coeffs, "kmat": kmat}})
        self._teqp_cache[key] = m
        return m

    # ------------------------------------------------- Helmholtz pieces
    def _a_py(self, species, x, rhoN, T):
        """The native Python part (association + DH + Born) only."""
        x = np.asarray(x, dtype=float)
        return (self._a_assoc(species, x, rhoN, T)
                + self._a_elec(species, x, rhoN, T))

    def ares_total(self, species, x, rhoN, T):
        """Dimensionless residual a; monomer+chain from teqp."""
        self.n_ares += 1
        m = self._get_teqp(species, T)
        x = np.asarray(x, dtype=float)
        a = m.get_Ar00(T, rhoN / NA, x)
        return float(a + self._a_py(species, x, rhoN, T))

    # ------------------------------------------------------ bulk P, rho
    def pressure(self, species, x, rhoN, T):
        """P [Pa]: analytic rho*da/drho (teqp Ar01) for monomer+chain,
        central difference (base engine's 1e-6*rho step) for the
        Python part."""
        m = self._get_teqp(species, T)
        x = np.asarray(x, dtype=float)
        self.n_ares += 1
        ar01 = m.get_Ar01(T, rhoN / NA, x)      # = rho * d(a_mc)/drho
        h = 1e-6 * rhoN
        ap = self._a_py(species, x, rhoN + h, T)
        am = self._a_py(species, x, rhoN - h, T)
        dadrho_py = (ap - am) / (2.0 * h)
        return rhoN * KB * T * (1.0 + ar01 + rhoN * dadrho_py)

    # -------------------------------------------------------- fugacities
    def lnphi(self, species, x, T, P, phase, rho_guess=None):
        """(lnphi array, rhoN): analytic monomer+chain composition
        gradient (teqp autodiff) + the base central difference applied
        to the cheap Python part only (same steps)."""
        x = np.asarray(x, dtype=float)
        rhoN = self.density(species, x, T, P, phase, rho_guess=rho_guess)
        m = self._get_teqp(species, T)
        rho_molar = rhoN / NA
        # mu_i^res(mono+chain)/(RT) = dPsir/drho_i / (R T)
        self.n_ares += 1
        grad = np.asarray(
            m.build_Psir_gradient_autodiff(T, rho_molar * x), dtype=float)
        mc = grad / (RGAS * T)

        V = NA / rhoN                       # m3 per (1 mol total)
        n0 = x.copy()

        def F_py(n):
            nt = float(np.sum(n))
            return nt * self._a_py(species, n / nt, nt * NA / V, T)

        lnph = np.full(len(x), np.nan)
        Z = P * V / (RGAS * T)
        for i in range(len(x)):
            if x[i] <= 0.0:
                continue
            h = min(1e-5, 0.4 * x[i])
            np_ = n0.copy(); np_[i] += h
            nm_ = n0.copy(); nm_[i] -= h
            dFdn_py = (F_py(np_) - F_py(nm_)) / (2.0 * h)
            lnph[i] = mc[i] + dFdn_py - np.log(Z)
        return lnph, rhoN
