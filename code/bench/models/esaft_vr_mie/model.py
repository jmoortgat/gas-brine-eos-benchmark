"""eSAFT-VR Mie benchmark model (Selam 2018 + Novak 2021).

Implements the :class:`bench.core.base.BrineGasModel` contract with the
full 6-ion (Na, Cl, K, Ca, Mg, SO4) parameterization and the fitted
gas-ion dispersion energies of Novak 2021 (approach d, Table 8).
"""
import numpy as np

from bench.core.base import BrineGasModel, FreeParam, Unsupported, IONS
from .engine import Engine
from .params import (WATER, GASES, IONS as ION_TAB, KIJ_H2O_GAS,
                     CO2_CROSS_ASSOC, EPS_GAS_ION, T_MAX, NA, RGAS)

M_W = WATER["Mw"]           # kg/mol water
P_REF_BAR = 1.01325         # default pressure for brine-only properties

# --------------------------------------------------- solver tolerances
# The fugacity coefficients are central differences of the Helmholtz
# kernel (step h = 1e-5 in mole number), so lnphi carries a numerical
# noise floor around 1e-8.  The SSI targets below sit UNDER that floor:
# the iteration reaches the noise and then hunts inside it, so on ~39 %
# of the scored solubility/y_h2o rows it runs to FLASH_MAXITER instead
# of triggering its own convergence test.
#
# That used to be silent -- the loop fell off the cap and returned the
# last iterate as a valid number, so "stalled inside the noise floor"
# and "diverging" were indistinguishable downstream.  The ACCEPT
# tolerances below close that gap without failing good rows: at the cap
# the last update is measured and the result is accepted only if it is
# demonstrably converged to that level, and raised otherwise.
#
# Calibration, measured over ALL 3185 evaluable scored CO2/CH4 rows
# (teqp backend).  2236 of them (70 %) run to the cap.  Among those the
# last relative step in the gas molality has median 3.1e-8, 75th
# percentile 5.9e-8 and worst case 9.2e-3; the last step in y_w has
# median 1.7e-9 and worst case 3.0e-4.
#
# The acceptance band is deliberately set ABOVE that measured worst case
# rather than at some tighter round number.  This guard exists to catch
# DIVERGENCE -- which shows up as a step of order one, or NaN -- not to
# re-adjudicate marginal convergence.  A tighter band (1e-3) would
# reject exactly four rows, all CO2 y_H2O at 533 K in the dense-CO2
# region the paper already discusses, and whose SCORED quantity y_w is
# converged to 0.04 % even there.  Rejecting them would move a published
# AAD on the strength of an arbitrary cut, which is the opposite of what
# this audit is for.  1e-2 is still three orders below the least
# significant digit of any AAD this model reports (11-13 %).
FLASH_MAXITER = 80
FLASH_TOL_M = 1e-9          # SSI target, relative on m_gas
FLASH_TOL_Y = 1e-10         # SSI target, absolute on y_w
FLASH_ACCEPT_M = 1e-2       # acceptance at the cap, relative on m_gas
FLASH_ACCEPT_Y = 1e-3       # acceptance at the cap, absolute on y_w

# Same story for the two saturation-pressure loops: 20 of the 21 scored
# psat_ratio rows run to PSAT_MAXITER, at exit residuals between 1e-10
# and 3.9e-8.  PSAT_ACCEPT = 1e-5 is ~250x above the worst observed
# stall and three orders below the psat_ratio AAD (0.013 ratio units).
PSAT_MAXITER = 60
PSAT_TOL = 1e-10            # loop target, relative on P
PSAT_ACCEPT = 1e-5          # acceptance at the cap, relative on P


def _published_store():
    p = {}
    for ion, d in ION_TAB.items():
        p[f"sigma_{ion}"] = d["sigma"]
        p[f"eps0_wi_{ion}"] = d["eps0_wi"]
        p[f"eps1_wi_{ion}"] = d["eps1_wi"]
        p[f"eps_ch4_{ion}"] = EPS_GAS_ION["ch4"][ion]
        p[f"eps_co2_{ion}"] = EPS_GAS_ION["co2"][ion]
    for gas in GASES:
        k0, k1, k2 = KIJ_H2O_GAS[gas]
        p[f"kij0_h2o_{gas}"] = k0
        p[f"kij1_h2o_{gas}"] = k1
        p[f"kij2_h2o_{gas}"] = k2
    p["epsHB_h2o_co2"] = CO2_CROSS_ASSOC["eps_hb"]
    p["Kab_h2o_co2"] = CO2_CROSS_ASSOC["K_ab"]
    return p


class ESaftVRMie(BrineGasModel):
    """eSAFT-VR Mie: SAFT-VR Mie (Lafitte 2013 via sgtpy) + native
    Dufal-kernel association + Debye-Hueckel + Born + Zuo-Furst."""

    name = "esaft_vr_mie"
    engine = "python (sgtpy monomer/chain core + native electrolyte layer)"
    references = [
        "Selam, Economou, Castier (2018) Fluid Phase Equilib. 464:47-63, "
        "doi 10.1016/j.fluid.2018.02.018 (electrolyte foundation; "
        "Tables 1-5)",
        "Novak, Kontogeorgis, Castier, Economou (2021) Ind. Eng. Chem. "
        "Res. 60:15327-15342, doi 10.1021/acs.iecr.1c02923 (gas layer; "
        "Tables 1-3, 8)",
        "Lafitte et al. (2013) J. Chem. Phys. 139:154504 (SAFT-VR Mie)",
        "Dufal et al. (2015) Mol. Phys. 113:948-984 (association kernel, "
        "4C water)",
        "Chaparro & Mejia, sgtpy (open-source SAFT-VR Mie monomer/chain "
        "numeric core)",
    ]

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): dict set
    #: after every solubility()/y_h2o() flash, or None.
    last_stats = None

    #: harness hint (bench.core.scoring / bench.core.refit): evaluating
    #: rows sorted by (gas, salt composition, T, P) lets the warm-start
    #: carry-over below reuse the previous converged flash state, which
    #: cuts SSI outer iterations without changing converged results
    #: beyond the solver tolerance.
    prefers_neighbor_ordering = True

    def __init__(self, engine="sgtpy"):
        """``engine`` selects the numeric backend:

        - ``"sgtpy"`` (default): the original hybrid engine (sgtpy
          Python monomer/chain, finite-difference fugacities).  All
          published benchmark numbers were produced with it; keep it
          for bit-compatibility.
        - ``"teqp"``: teqp C++ monomer/chain with analytic density and
          composition derivatives (see engine_teqp.TeqpEngine); same
          parameter store and identical native association +
          electrolyte layers, ~5-6x faster per point, reproduces the
          sgtpy backend to ~1e-5..1e-4 relative (the two Lafitte
          implementations differ at ~5e-6 in a_res; measured, pinned
          in tests).
        """
        self._store = _published_store()
        if engine == "sgtpy":
            self._eng = Engine(self._store)
        elif engine == "teqp":
            from .engine_teqp import TeqpEngine
            self._eng = TeqpEngine(self._store)
            self.engine = ("python (teqp C++ monomer/chain core, "
                           "analytic derivatives + native electrolyte "
                           "layer)")
        elif engine == "teqp_nb":
            # teqp + numba-compiled association/electrolyte layers (engine_teqp_nb):
            # same formulas, ~16x faster, agrees with "teqp" to ~1e-7 in solubility
            from .engine_teqp_nb import NumbaTeqpEngine
            self._eng = NumbaTeqpEngine(self._store)
            self.engine = ("python (teqp C++ monomer/chain core, numba-compiled "
                           "association + electrolyte layer)")
        else:
            raise ValueError(f"unknown engine {engine!r} "
                             "(expected 'sgtpy', 'teqp' or 'teqp_nb')")
        self.engine_kind = engine
        #: warm-start carry-over: converged state of the previous
        #: _flash call (see _flash); cleared whenever parameters change
        self._warm = None

    def _set_stats(self, n_outer):
        """Populate last_stats from the engine counters.

        outer_iters:     SSI passes of the isofugacity loop in _flash.
        inner_iters:     nested-solve iterations summed over the call =
                         association-site Newton iterations (engine
                         _a_assoc, CO2-solvation branch; the water-only
                         branch is closed form and counts 0) + density-
                         root Newton iterations (engine density()).
        helmholtz_evals: ares_total kernel evaluations -- includes the
                         2 evals per pressure central difference and
                         the finite-difference fugacity evaluations in
                         lnphi() (2 per component per phase per pass).
        """
        eng = self._eng
        self.last_stats = {
            "outer_iters": n_outer,
            "inner_iters": eng.n_assoc_inner + eng.n_density_inner,
            "helmholtz_evals": eng.n_ares,
            "inner_assoc_iters": eng.n_assoc_inner,
            "inner_density_iters": eng.n_density_inner,
        }

    # ----------------------------------------------------------- params
    def published_params(self):
        return dict(_published_store())

    def set_params(self, params):
        unknown = set(params) - set(self._store)
        if unknown:
            raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
        # cheap no-op detection: the refit/scoring workers call
        # set_params with IDENTICAL values once per row; skipping the
        # cache invalidation then is numerically a no-op (the caches
        # are pure functions of the store) but keeps the sgtpy/teqp
        # eos objects and the warm-start state alive across rows
        if all(self._store[k] == v for k, v in params.items()):
            return
        self._store.update(params)
        self._eng.invalidate()
        self._warm = None

    def free_param_spec(self):
        pub = _published_store()
        spec = []
        for ion in ION_TAB:
            s = pub[f"sigma_{ion}"]
            spec.append(FreeParam(f"sigma_{ion}", s, 0.7 * s, 1.4 * s,
                                  "A", "ion segment diameter (Selam T5)"))
            e0 = pub[f"eps0_wi_{ion}"]
            spec.append(FreeParam(f"eps0_wi_{ion}", e0, 50.0, 3500.0,
                                  "K", "water-ion eps0 (Novak T3/eq 23)"))
            e1 = pub[f"eps1_wi_{ion}"]
            spec.append(FreeParam(f"eps1_wi_{ion}", e1, -1500.0, 1500.0,
                                  "K", "water-ion eps1 (Novak eq 23)"))
            for gas in ("co2", "ch4"):
                eg = pub[f"eps_{gas}_{ion}"]
                spec.append(FreeParam(f"eps_{gas}_{ion}", eg, 0.0, 3000.0,
                                      "K", f"{gas}-ion dispersion "
                                      "energy (Novak T8)"))
        # The two CO2-water parameters whose printed values are mutually
        # inconsistent with Novak's own reported deviations (see
        # params.CO2_CROSS_ASSOC note) are exposed for the refit harness.
        spec.append(FreeParam("Kab_h2o_co2", pub["Kab_h2o_co2"], 30.0,
                              1200.0, "A^3",
                              "CO2-water cross bonding volume; printed "
                              "57.72 (Novak T2), shipped 577.2 (10x, "
                              "suspected misprint)"))
        spec.append(FreeParam("kij0_h2o_co2", pub["kij0_h2o_co2"], -0.5,
                              0.3, "-", "CO2-water kij constant term "
                              "(Novak T2)"))
        return spec

    # ----------------------------------------------------------- guards
    @staticmethod
    def _check_T(T_K):
        if not (250.0 < T_K < T_MAX):
            raise Unsupported(
                f"T={T_K} K outside eSAFT-VR Mie validity (<{T_MAX} K, "
                "Zuo-Furst permittivity; Novak 2021 p.10)")

    @staticmethod
    def _ion_list(mi):
        mi = np.asarray(mi, dtype=float)
        if mi.shape != (6,):
            raise ValueError("mi must be the 6-vector (Na,Cl,K,Ca,Mg,SO4)")
        if np.any(mi < 0):
            raise ValueError("negative molality")
        return [(name, m) for name, m in zip(IONS, mi) if m > 0.0]

    # ------------------------------------------------------- composition
    def _liq_moles(self, gas, m_gas, ions):
        """mole vector per kg water: [h2o, gas?, ions...]"""
        n = [1.0 / M_W]
        if gas is not None:
            n.append(m_gas)
        n += [m for _, m in ions]
        return np.array(n)

    # ------------------------------------------------------- solubility
    def _flash(self, gas, T_K, P_bar, mi):
        """Isothermal two-phase solve; returns (m_gas, y_h2o)."""
        self._check_T(T_K)
        if gas not in ("co2", "ch4"):
            raise Unsupported(f"gas '{gas}' not parameterized "
                              "(Novak 2021 covers co2/ch4)")
        ions = self._ion_list(mi)
        sp_l = ("h2o", gas) + tuple(n for n, _ in ions)
        sp_v = ("h2o", gas)
        P = P_bar * 1e5
        eng = self._eng
        eng.reset_counters()   # cost instrumentation: per-call reset

        psat_guess = 1e5 * 10.0 ** (5.20389 - 1733.926 / (T_K - 39.485))
        y_w = min(0.9, psat_guess / P)
        # initial gas molality guess from a crude Henry constant
        m_g = min(0.3 * P / 1e7 + 0.01, 2.0)

        rho_l = rho_v = None
        # warm start: reuse the previous converged state when this call
        # is a (gas, brine) neighbor of the last one — the SSI fixed
        # point is unchanged, only the iteration path shortens, so the
        # result agrees with a cold start to the solver tolerance
        w = self._warm
        mi_key = tuple(float(v) for v in np.asarray(mi, dtype=float))
        if (w is not None and w["gas"] == gas and w["mi"] == mi_key
                and abs(T_K - w["T"]) <= 25.0
                and 0.5 <= P_bar / w["P"] <= 2.0):
            m_g = w["m_g"]
            y_w = min(max(w["y_w"], 1e-8), 0.999)
            rho_l, rho_v = w["rho_l"], w["rho_v"]
        d_m = d_y = float("inf")
        for it in range(FLASH_MAXITER):
            n_l = self._liq_moles(gas, m_g, ions)
            x_l = n_l / n_l.sum()
            lp_l, rho_l = eng.lnphi(sp_l, x_l, T_K, P, "L", rho_guess=rho_l)
            y = np.array([y_w, 1.0 - y_w])
            lp_v, rho_v = eng.lnphi(sp_v, y, T_K, P, "V", rho_guess=rho_v)
            K_g = np.exp(lp_l[1] - lp_v[1])   # phi_g^L / phi_g^V
            K_w = np.exp(lp_l[0] - lp_v[0])
            x_g_new = (1.0 - y_w) / K_g
            y_w_new = K_w * x_l[0]
            # update molality from salt-free-side mole balance
            n_other = n_l.sum() - n_l[1]
            m_g_new = x_g_new * n_other / (1.0 - x_g_new)
            # last update, measured relative on m_gas and absolute on y_w
            d_m = abs(m_g_new - m_g) / max(abs(m_g), 1e-3)
            d_y = abs(y_w_new - y_w)
            if (abs(m_g_new - m_g) < FLASH_TOL_M * max(m_g, 1e-3)
                    and abs(y_w_new - y_w) < FLASH_TOL_Y):
                self._set_stats(it + 1)   # cost instrumentation
                self._warm = dict(gas=gas, mi=mi_key, T=T_K, P=P_bar,
                                  m_g=float(m_g_new), y_w=float(y_w_new),
                                  rho_l=rho_l, rho_v=rho_v)
                return m_g_new, y_w_new
            m_g, y_w = m_g_new, min(max(y_w_new, 1e-8), 0.999)
        self._set_stats(FLASH_MAXITER)    # cost instrumentation (cap hit)
        # Cap reached.  Accept only if the iteration demonstrably stalled
        # inside the kernel's noise floor (see the FLASH_ACCEPT_* note at
        # the top of the module); otherwise this is a real failure and
        # must be reported as one, not returned as a number.
        if not (np.isfinite(d_m) and np.isfinite(d_y)
                and d_m <= FLASH_ACCEPT_M and d_y <= FLASH_ACCEPT_Y):
            raise RuntimeError(
                f"eSAFT-VR Mie {gas} flash did not converge at "
                f"T={T_K} K, P={P_bar} bar ({FLASH_MAXITER} SSI passes; "
                f"last step d_m={d_m:.3e} (tol {FLASH_ACCEPT_M:g}), "
                f"d_y={d_y:.3e} (tol {FLASH_ACCEPT_Y:g}))")
        if not (np.isfinite(m_g) and np.isfinite(y_w)):
            raise RuntimeError(
                f"eSAFT-VR Mie {gas} flash produced a non-finite state "
                f"at T={T_K} K, P={P_bar} bar")
        self._warm = dict(gas=gas, mi=mi_key, T=T_K, P=P_bar,
                          m_g=float(m_g), y_w=float(y_w),
                          rho_l=rho_l, rho_v=rho_v)
        return m_g, y_w

    def solubility(self, gas, T_K, P_bar, mi):
        m_g, _ = self._flash(gas, T_K, P_bar, mi)
        return float(m_g)

    def y_h2o(self, gas, T_K, P_bar, mi):
        _, y_w = self._flash(gas, T_K, P_bar, mi)
        return float(y_w)

    # ---------------------------------------------------- gas-free brine
    def rho_brine(self, T_K, P_bar, mi):
        self._check_T(T_K)
        ions = self._ion_list(mi)
        sp = ("h2o",) + tuple(n for n, _ in ions)
        n = self._liq_moles(None, 0.0, ions)
        x = n / n.sum()
        rhoN = self._eng.density(sp, x, T_K, P_bar * 1e5, "L")
        Mbar = x[0] * M_W + sum(
            xx * ION_TAB[name]["Mw"]
            for xx, (name, _) in zip(x[1:], ions))
        return float(rhoN / NA * Mbar)   # (molec/m3)/(1/mol)*(kg/mol) = kg/m3

    def phi_osm(self, T_K, P_bar, mi):
        """Osmotic coefficient, Selam eq 35."""
        self._check_T(T_K)
        ions = self._ion_list(mi)
        if not ions:
            raise ValueError("phi_osm needs a salty brine")
        sp = ("h2o",) + tuple(n for n, _ in ions)
        n = self._liq_moles(None, 0.0, ions)
        x = n / n.sum()
        P = P_bar * 1e5
        lp, _ = self._eng.lnphi(sp, x, T_K, P, "L")
        lp_pure, _ = self._eng.lnphi(("h2o",), np.array([1.0]), T_K, P, "L")
        ln_gam_w = lp[0] - lp_pure[0]
        sum_m = sum(m for _, m in ions)      # total ion molality
        return float(-(np.log(x[0]) + ln_gam_w) / (M_W * sum_m))

    def psat_brine(self, T_K, mi):
        """Bubble pressure [bar] of the gas-free brine (Selam eq 36,
        non-volatile ions, pure-water vapor)."""
        self._check_T(T_K)
        ions = self._ion_list(mi)
        if not ions:
            return float(self._eng.psat_water(T_K) / 1e5)
        sp = ("h2o",) + tuple(n for n, _ in ions)
        n = self._liq_moles(None, 0.0, ions)
        x = n / n.sum()
        P = 1e5 * 10.0 ** (5.20389 - 1733.926 / (T_K - 39.485))
        rho_l = rho_v = None
        d = float("inf")
        for _ in range(PSAT_MAXITER):
            lp_l, rho_l = self._eng.lnphi(sp, x, T_K, P, "L",
                                          rho_guess=rho_l)
            lp_v, rho_v = self._eng.lnphi(("h2o",), np.array([1.0]), T_K,
                                          P, "V", rho_guess=rho_v)
            P_new = P * x[0] * np.exp(lp_l[0] - lp_v[0])
            d = abs(P_new / P - 1.0)
            if d < PSAT_TOL:
                return float(P_new / 1e5)
            P = P_new
        # Cap reached (the normal case: 20 of the 21 scored psat_ratio
        # rows get here).  Accept only if the iteration stalled inside
        # the kernel's noise floor; see the PSAT_ACCEPT note above.
        if not (np.isfinite(d) and d <= PSAT_ACCEPT and np.isfinite(P)):
            raise RuntimeError(
                f"eSAFT-VR Mie brine psat did not converge at T={T_K} K "
                f"({PSAT_MAXITER} iterations; last relative step "
                f"{d:.3e} > {PSAT_ACCEPT:g})")
        return float(P / 1e5)

    # -------------------------------------------- diagnostics (not in the
    # frozen interface, used by the regression tests)
    def gamma_pm(self, T_K, salt, m_s, P_bar=P_REF_BAR):
        """Molal mean ionic activity coefficient (Selam eqs 29-34)."""
        from bench.core.conventions import mi_from_salt
        self._check_T(T_K)
        mi = np.asarray(mi_from_salt(salt, m_s), dtype=float)
        ions = self._ion_list(mi)
        sp = ("h2o",) + tuple(nm for nm, _ in ions)
        P = P_bar * 1e5

        def _lnphi_ions(scale):
            n = self._liq_moles(None, 0.0,
                                [(nm, m * scale) for nm, m in ions])
            x = n / n.sum()
            lp, _ = self._eng.lnphi(sp, x, T_K, P, "L")
            return lp, x

        lp, x = _lnphi_ions(1.0)
        lp_inf, _ = _lnphi_ions(1e-8 / max(m for _, m in ions))
        x_s = x[0]
        nu = np.array([m for _, m in ions]) / m_s   # stoichiometric coeffs
        ln_gam = np.log(x_s) + lp[1:] - lp_inf[1:]
        return float(np.exp(np.dot(nu, ln_gam) / nu.sum()))
