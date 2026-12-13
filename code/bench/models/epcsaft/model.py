"""ePC-SAFT revised (Held line) behind the benchmark interface.

Model: Held et al. 2014 revised ePC-SAFT as applied to CO2-brine by
Pabsch, Held, Sadowski, JCED 2020, 65:5768-5777 (DOI
10.1021/acs.jced.0c00704):

    a_res = a_hc + a_disp + a_assoc + a_ion(Debye-Hueckel)

with the pure-water dielectric constant eps_r(T,p) (Held 2020 eqs
10-14), ion diameter d_i = 0.88 sigma_i (eq 9), like-charge dispersion
zeroed, water 2B, CO2 induced association (Kleiner-Sadowski), and
kij(T) = kij_a + kij_T (T - 298.15) (eq 18).

Engine: the `pcsaft` package of Zach Baird ("zmeri/PC-SAFT", v1.5.0,
C++/Cython), which implements exactly this electrolyte variant (ion
diameter sigma*(1-0.12), like-ion dispersion zeroed per Held 2014,
user-supplied dielectric constant).  FeOs 0.10 also ships ePC-SAFT,
but its "revised" variant refuses systems with more than one uncharged
component (crates/feos/src/epcsaft/eos/permittivity.rs:
"ePC-SAFT revised cannot be used for more than 1 solvent."), which
rules out the water+CO2+ions flash; hence the zmeri engine.

The dielectric constant is evaluated at the state (T, p) before each
calculation, matching Held 2020 ("the pressure is iteratively solved
and the dielectric constant is calculated accordingly"); within one
phase-equilibrium solve it is composition- and density-independent,
exactly as in the revised model.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import optimize

from bench.core.base import BrineGasModel, FreeParam, Unsupported, NotAvailable, IONS

from . import params as pp

# molality of pure water, mol/kg
_N_W = 1.0 / 0.01801528
_T_REF = 298.15  # K, reference temperature of Held 2020 eq 18

_ION_ORDER = ("Na", "Cl", "K", "Ca", "Mg")  # SO4 unsupported (revised line)

# Trivial-solution guard on the flash (see _flash_co2): reject a "split"
# whose K-values are BOTH within exp(+-TRIVIAL_LNK) of 1.  0.05 = 5 % in
# K; genuine gas-brine splits over the scored database sit at |ln K| of
# order 1 or larger.
TRIVIAL_LNK = 0.05


def eps_r_water(T_K: float, P_bar: float) -> float:
    """Held 2020 eqs 10-14 (Bradley-Pitzer), constants Table 1; p in bar."""
    U1, U2, U3, U4, U5, U6, U7, U8, U9 = pp.DIELECTRIC_U
    eps1000 = U1 * math.exp(U2 * T_K + U3 * T_K * T_K)
    C = U4 + U5 / (U6 + T_K)
    B = U7 + U8 / T_K + U9 * T_K
    return eps1000 + C * math.log((B + P_bar) / (B + 1000.0))


def sigma_water(T_K: float, sigma0: float) -> float:
    """T-dependent water segment diameter, Held 2020 Table 2 footnote b."""
    a1, b1, a2, b2 = pp.WATER_SIGMA_T
    return sigma0 + a1 * math.exp(b1 * T_K) + a2 * math.exp(b2 * T_K)


def _antoine_psat_water_bar(T_K: float) -> float:
    """Rough pure-water psat for initial guesses only (NIST Antoine,
    Stull 1947 set, bar/K)."""
    return 10.0 ** (5.0768 - 1659.793 / (T_K - 45.854))


class EpcSaftHeld(BrineGasModel):
    """ePC-SAFT revised with the Held-line CO2/brine parameterization."""

    name = "epcsaft"
    engine = "c++/cython (zmeri pcsaft 1.5.0)"
    references = [
        "Held, Reschke, Mohammad, Luza, Sadowski, Chem. Eng. Res. Des. 92 "
        "(2014) 2884-2897 (ePC-SAFT revised; ion parameters)",
        "Pabsch, Held, Sadowski, J. Chem. Eng. Data 65 (2020) 5768-5777 "
        "(CO2-brine application; kij sets; DOI 10.1021/acs.jced.0c00704)",
        "Buelow, Ascani, Held, Fluid Phase Equilib. 535 (2021) 112967 "
        "(Table 2 reprint of the Held 2014 ion set)",
        "Schick, Bierhaus, Strangmann, Figiel, Sadowski, Held, Fluid Phase "
        "Equilib. 567 (2023) 113714 (Table 1 reprint of the ion set)",
        "Engine: Z. Baird, pcsaft (zmeri/PC-SAFT) v1.5.0",
    ]

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): dict set
    #: after every successful solubility()/y_h2o() flash, or None.
    #: The numeric engine is opaque C++ (zmeri pcsaft), so only the
    #: wrapper-level solve loop is countable: outer_iters = isofugacity
    #: residual evaluations consumed by scipy's hybr root (including
    #: its internal finite-difference Jacobian columns), summed over
    #: all initial-guess attempts; engine_calls = pcsaft engine entries
    #: (3 density solves + 3 fugacity-coefficient calls per residual:
    #: one pair on the aqueous side, and both density branches of the
    #: CO2-rich side for the minimum-Gibbs root selection of
    #: :meth:`_stable_root`);
    #: inner_iters/helmholtz_evals = None (engine internals — density
    #: iterations, association solves, Helmholtz kernel counts — are
    #: not observable from Python).
    last_stats = None

    def __init__(self):
        self._p = self.published_params()

    # ------------------------------------------------------- parameters
    def published_params(self) -> dict:
        d = {}
        d["water.m"] = pp.WATER["m"]
        d["water.sigma0"] = pp.WATER["sigma0"]
        d["water.u"] = pp.WATER["u"]
        d["water.epsAB"] = pp.WATER["epsAB"]
        d["water.kappaAB"] = pp.WATER["kappaAB"]
        d["co2.m"] = pp.CO2["m"]
        d["co2.sigma"] = pp.CO2["sigma"]
        d["co2.u"] = pp.CO2["u"]
        d["co2.kappaAB"] = pp.CO2["kappaAB"]
        for ion, rec in pp.ION_PARAMS_HELD2014.items():
            d[f"{ion}.sigma"] = rec["sigma"]
            d[f"{ion}.u"] = rec["u"]
        for ion, (a, kT) in pp.KIJ_WATER_ION.items():
            d[f"kw_{ion}.a"] = a
            d[f"kw_{ion}.T"] = kT
        for (c, an), (a, kT) in pp.KIJ_ION_ION.items():
            d[f"kii_{c}_{an}.a"] = a
            d[f"kii_{c}_{an}.T"] = kT
        d["kco2_w.a"], d["kco2_w.T"] = pp.KIJ_CO2_WATER
        for ion, (a, kT) in pp.KIJ_CO2_ION.items():
            d[f"kco2_{ion}.a"] = a
            d[f"kco2_{ion}.T"] = kT
        return d

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            if k not in self._p:
                raise KeyError(f"unknown ePC-SAFT parameter {k!r}")
            self._p[k] = float(v)

    def free_param_spec(self) -> list:
        """Held 2020's own fitted parameters: CO2-water (Table 6) and
        CO2-ion (Table 9) kij_a / kij_T."""
        spec = []
        pub = self.published_params()
        names = ["kco2_w"] + [f"kco2_{i}" for i in _ION_ORDER]
        for n in names:
            spec.append(FreeParam(f"{n}.a", pub[f"{n}.a"], -1.0, 1.2,
                                  unit="-", note="kij at 298.15 K"))
            spec.append(FreeParam(f"{n}.T", pub[f"{n}.T"], -2e-2, 2e-2,
                                  unit="1/K", note="d kij / dT"))
        return spec

    # -------------------------------------------------- pcsaft plumbing
    def _ions_present(self, mi):
        mi = np.asarray(mi, dtype=float)
        if mi.shape != (6,):
            raise ValueError("mi must be the 6-vector (Na,Cl,K,Ca,Mg,SO4)")
        md = dict(zip(IONS, mi))
        if md["SO4"] > 0.0:
            raise Unsupported(
                "revised ePC-SAFT has no sulfate parameterization "
                "(Schick 2023 Sec 4.2.1: cannot model sulfate brines)")
        return {ion: md[ion] for ion in _ION_ORDER if md[ion] > 0.0}

    def _kij_pair(self, ci: str, cj: str, T_K: float) -> float:
        """kij(T) per Held 2020 eq 18 for a component-name pair."""
        p = self._p

        def lin(pref):
            return p[pref + ".a"] + p[pref + ".T"] * (T_K - _T_REF)

        if {ci, cj} == {"h2o", "co2"}:
            return lin("kco2_w")
        if "h2o" in (ci, cj):
            ion = cj if ci == "h2o" else ci
            return lin(f"kw_{ion}")
        if "co2" in (ci, cj):
            ion = cj if ci == "co2" else ci
            return lin(f"kco2_{ion}")
        # ion-ion: stored with cation first
        for c, an in ((ci, cj), (cj, ci)):
            if f"kii_{c}_{an}.a" in p:
                return lin(f"kii_{c}_{an}")
        # like-charge pairs: engine zeroes dispersion regardless
        return 0.0

    def _build_params(self, comps, T_K: float, P_bar: float) -> dict:
        """pcsaft parameter dict for a component-name list."""
        p = self._p
        n = len(comps)
        m = np.zeros(n)
        s = np.zeros(n)
        e = np.zeros(n)
        e_assoc = np.zeros(n)
        vol_a = np.zeros(n)
        z = np.zeros(n)
        for i, c in enumerate(comps):
            if c == "h2o":
                m[i] = p["water.m"]
                s[i] = sigma_water(T_K, p["water.sigma0"])
                e[i] = p["water.u"]
                e_assoc[i] = p["water.epsAB"]
                vol_a[i] = p["water.kappaAB"]
            elif c == "co2":
                m[i] = p["co2.m"]
                s[i] = p["co2.sigma"]
                e[i] = p["co2.u"]
                e_assoc[i] = 0.0            # induced association
                vol_a[i] = p["co2.kappaAB"]
            else:
                m[i] = 1.0                   # Schick 2023 Table 1: m_ion = 1
                s[i] = p[f"{c}.sigma"]
                e[i] = p[f"{c}.u"]
                z[i] = pp.ION_PARAMS_HELD2014[c]["z"]  # formula charge
        kij = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                kij[i, j] = kij[j, i] = self._kij_pair(comps[i], comps[j], T_K)
        out = {"m": m, "s": s, "e": e, "e_assoc": e_assoc, "vol_a": vol_a,
               "k_ij": kij}
        if np.any(z != 0.0):
            out["z"] = z
            out["dielc"] = eps_r_water(T_K, P_bar)
        return out

    @staticmethod
    def _pcsaft():
        import pcsaft
        return pcsaft

    # -------------------------------------------------- root selection
    @staticmethod
    def _stable_root(ps, T_K, P_pa, z, prm):
        """Density and fugacity coefficients of the STABLE root at
        (T, P, z), chosen by minimum Gibbs energy.

        ``pcsaft_den`` takes a ``phase`` string and returns the
        corresponding branch of the density equation.  Asking for one
        branch by name is a *guess* about which phase is stable, not a
        thermodynamic statement: below CO2's critical temperature and
        above its saturation pressure the stable CO2-rich phase is
        liquid, and a hard-coded ``phase="vap"`` there returns a
        metastable root.  The standard criterion resolves it: at fixed
        (T, P, z) the stable root is the one with the lower molar Gibbs
        energy, and because the ideal and composition terms are common
        to both roots the comparison reduces to the residual part,
        ``sum_i z_i ln(phi_i)``.

        Components with ``z_i = 0`` are skipped in that sum (their
        fugacity coefficient is finite but carries no weight, and the
        engine may return 0 for them).  A branch the engine cannot
        solve is simply not a candidate; if neither branch solves the
        engine's own exception propagates.

        Cost note: this evaluates both branches, so it roughly doubles
        the engine work per residual evaluation relative to naming one
        branch (Section "Computational cost" of the paper).
        """
        best, last_exc = None, None
        for phase in ("vap", "liq"):
            try:
                rho = ps.pcsaft_den(T_K, P_pa, z, prm, phase=phase)
                phi = ps.pcsaft_fugcoef(T_K, rho, z, prm)
            except Exception as exc:          # engine density failure
                last_exc = exc
                continue
            if not np.all(np.isfinite(phi)):
                continue
            g = float(sum(zi * math.log(pi) for zi, pi in zip(z, phi)
                          if zi > 0.0 and pi > 0.0))
            if not math.isfinite(g):
                continue
            if best is None or g < best[0]:
                best = (g, rho, phi)
        if best is None:
            raise last_exc if last_exc is not None else \
                RuntimeError("no solvable density root")
        return best[1], best[2]

    # ------------------------------------------------------ VLE solver
    def _flash_co2(self, T_K: float, P_bar: float, ions: dict):
        """Isofugacity solve for water+CO2+ions; ions nonvolatile.

        Unknowns: molality of dissolved CO2 (mc) and vapor water mole
        fraction (yw).  Returns (mc, yw)."""
        ps = self._pcsaft()
        comps = ["h2o", "co2"] + list(ions)
        prm = self._build_params(comps, T_K, P_bar)
        P_pa = P_bar * 1e5
        n_ions = np.array([ions[c] for c in ions])

        def compositions(mc, yw):
            nl = np.concatenate(([_N_W, mc], n_ions))
            x = nl / nl.sum()
            y = np.zeros_like(x)
            y[0] = yw
            y[1] = 1.0 - yw
            return x, y

        n_resid = 0   # cost instrumentation: wrapper residual evaluations
        n_engine = 0  # cost instrumentation: pcsaft engine entries

        def resid(u):
            nonlocal n_resid, n_engine
            n_resid += 1
            mc = math.exp(u[0])
            yw = 1.0 / (1.0 + math.exp(-u[1]))  # logistic: yw in (0,1)
            x, y = compositions(mc, yw)
            # aqueous side: the brine is a liquid at every scored state
            # (ions are nonvolatile, so no vapor branch of this
            # composition is a candidate phase) -- the liquid branch is
            # named, not guessed.
            rl = ps.pcsaft_den(T_K, P_pa, x, prm, phase="liq")
            fl = ps.pcsaft_fugcoef(T_K, rl, x, prm)
            # CO2-rich side: below CO2's critical temperature and above
            # its saturation pressure the stable phase is LIQUID CO2,
            # so the branch must be selected by minimum Gibbs energy
            # rather than named (see _stable_root).
            rv, fv = self._stable_root(ps, T_K, P_pa, y, prm)
            n_engine += 6   # 2 aqueous + up to 4 on the CO2-rich side
            return [math.log(x[1] * fl[1]) - math.log(y[1] * fv[1]),
                    math.log(x[0] * fl[0]) - math.log(y[0] * fv[0])]

        # initial guesses: Raoult-ish water, Henry-ish CO2
        yw0 = min(0.5, max(1e-5, _antoine_psat_water_bar(T_K) / P_bar))
        H0 = 29.4 * math.exp(1700.0 * (1.0 / 298.15 - 1.0 / T_K))  # bar kg/mol
        mc0 = min(2.0, max(1e-4, (1.0 - yw0) * P_bar / H0))
        last_err = None
        for n_attempt, fac in enumerate((1.0, 0.5, 2.0, 0.25), start=1):
            u0 = [math.log(mc0 * fac), math.log(yw0 / (1.0 - yw0))]
            try:
                sol = optimize.root(resid, u0, method="hybr",
                                    options={"xtol": 1e-12})
            except Exception as exc:  # engine density failures etc.
                last_err = exc
                continue
            if sol.success and np.max(np.abs(sol.fun)) < 1e-8:
                mc = math.exp(sol.x[0])
                yw = 1.0 / (1.0 + math.exp(-sol.x[1]))
                # ---- trivial-solution guard -------------------------
                # A satisfied isofugacity residual is not proof of a
                # two-phase split: K_i = 1 with both compositions on the
                # same density root is an exact root of `resid`, and
                # `sol.success` reports it as a clean solve.  Reject a
                # "split" whose K-values are both within 5 % of unity --
                # the two phases are then the same fluid.  Unguarded
                # this returned 27.3 mol CO2/kg water at 623 K /
                # 1379 bar with K_CO2 = 1.0000.
                x, y = compositions(mc, yw)
                K_w = y[0] / x[0]
                K_c = y[1] / x[1]
                if (abs(math.log(K_w)) < TRIVIAL_LNK
                        and abs(math.log(K_c)) < TRIVIAL_LNK):
                    last_err = RuntimeError(
                        f"trivial solution (K_H2O={K_w:.6g}, "
                        f"K_CO2={K_c:.6g}); the two phases are the "
                        f"same fluid")
                    continue
                # cost instrumentation (see class docstring note):
                # each residual eval = 1 den + 1 fugcoef on the aqueous
                # side plus, on the CO2-rich side, both density
                # branches and their fugacity coefficients for the
                # minimum-Gibbs root selection = 6 engine entries
                # (was 4 when the CO2-rich branch was named).
                self.last_stats = {
                    "outer_iters": n_resid,
                    "inner_iters": None,      # opaque C++ engine
                    "helmholtz_evals": None,  # opaque C++ engine
                    "engine_calls": n_engine,
                    "n_root_attempts": n_attempt,
                }
                return mc, yw
            last_err = RuntimeError(f"flash not converged: {sol.message}")
        raise RuntimeError(
            f"ePC-SAFT CO2 flash failed at T={T_K} K, P={P_bar} bar: "
            f"{last_err}")

    # ------------------------------------------------------- interface
    def solubility(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        if gas != "co2":
            raise Unsupported(
                f"no revised ePC-SAFT parameters for gas {gas!r} in the "
                "Held-line papers (CO2 only)")
        ions = self._ions_present(mi)
        mc, _ = self._flash_co2(float(T_K), float(P_bar), ions)
        return mc

    def y_h2o(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        if gas != "co2":
            raise Unsupported("y_h2o available for co2 only")
        ions = self._ions_present(mi)
        _, yw = self._flash_co2(float(T_K), float(P_bar), ions)
        return yw

    def rho_brine(self, T_K: float, P_bar: float, mi) -> float:
        ps = self._pcsaft()
        ions = self._ions_present(mi)
        comps = ["h2o"] + list(ions)
        prm = self._build_params(comps, float(T_K), float(P_bar))
        nl = np.concatenate(([_N_W], [ions[c] for c in ions]))
        x = nl / nl.sum()
        rho_mol = ps.pcsaft_den(float(T_K), float(P_bar) * 1e5, x, prm,
                                phase="liq")
        mbar = float(sum(xi * pp.MOLAR_MASS[c] for xi, c in zip(x, comps)))
        return rho_mol * mbar  # kg/m3

    def phi_osm(self, T_K: float, P_bar: float, mi) -> float:
        """Molal osmotic coefficient phi = -ln a_w / (M_w sum m_i)."""
        ps = self._pcsaft()
        T_K, P_bar = float(T_K), float(P_bar)
        ions = self._ions_present(mi)
        if not ions:
            raise ValueError("phi_osm needs at least one ion")
        comps = ["h2o"] + list(ions)
        prm = self._build_params(comps, T_K, P_bar)
        nl = np.concatenate(([_N_W], [ions[c] for c in ions]))
        x = nl / nl.sum()
        P_pa = P_bar * 1e5
        rho = ps.pcsaft_den(T_K, P_pa, x, prm, phase="liq")
        phiw = ps.pcsaft_fugcoef(T_K, rho, x, prm)[0]
        # pure-water reference at the same T, p
        prm0 = self._build_params(["h2o"], T_K, P_bar)
        rho0 = ps.pcsaft_den(T_K, P_pa, np.array([1.0]), prm0, phase="liq")
        phiw0 = ps.pcsaft_fugcoef(T_K, rho0, np.array([1.0]), prm0)[0]
        ln_aw = math.log(x[0] * phiw / phiw0)
        return -ln_aw / (0.01801528 * sum(ions.values()))

    def psat_brine(self, T_K: float, mi) -> float:
        """Bubble pressure of the gas-free brine (vapor = pure steam)."""
        ps = self._pcsaft()
        T_K = float(T_K)
        ions = self._ions_present(mi)
        comps = ["h2o"] + list(ions)
        nl = np.concatenate(([_N_W], [ions[c] for c in ions]))
        x = nl / nl.sum()
        x0 = np.array([1.0])

        def g(P_bar):
            prm = self._build_params(comps, T_K, P_bar)
            prm0 = self._build_params(["h2o"], T_K, P_bar)
            P_pa = P_bar * 1e5
            rl = ps.pcsaft_den(T_K, P_pa, x, prm, phase="liq")
            fl = ps.pcsaft_fugcoef(T_K, rl, x, prm)[0]
            rv = ps.pcsaft_den(T_K, P_pa, x0, prm0, phase="vap")
            fv = ps.pcsaft_fugcoef(T_K, rv, x0, prm0)[0]
            return math.log(x[0] * fl) - math.log(fv)

        p_guess = _antoine_psat_water_bar(T_K)
        lo, hi = 0.2 * p_guess, 2.0 * p_guess
        glo, ghi = g(lo), g(hi)
        tries = 0
        while glo * ghi > 0 and tries < 6:
            lo *= 0.5
            hi *= 1.5
            glo, ghi = g(lo), g(hi)
            tries += 1
        if glo * ghi > 0:
            raise RuntimeError(f"psat_brine bracket failed at T={T_K} K")
        return optimize.brentq(g, lo, hi, xtol=1e-10, rtol=1e-12)

    def dh_sol(self, gas, T_K, P_MPa, mi):
        raise NotAvailable
