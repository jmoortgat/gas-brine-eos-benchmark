"""Duan-Mao (2006) CH4 solubility model (gamma-phi baseline).

Model
-----
Duan, Z., Mao, S. (2006). "A thermodynamic model for calculating
methane solubility, density and gas phase composition of
methane-bearing aqueous fluids from 273 to 523 K and from 1 to
2000 bar." Geochimica et Cosmochimica Acta 70(13), 3369-3386.
(The task sheet's "Zheng-Mao" refers to this Zhenhao Duan / Shide Mao
model.)

Working equation — eq. (15) of the paper (multi-ion extension of
eq. (8), Sec. 5.1):

    ln m_CH4 = ln(y_CH4 phi_CH4 P) - mu_l0/RT
               - 2 lam_CH4-Na (mNa + mK + 2 mCa + 2 mMg)
               - xi_CH4-Na-Cl (mNa + mK + 2 mCa + 2 mMg)(mCl + 2 mSO4)
               - 4 lam_CH4-SO4 mSO4,        lam_CH4-SO4 = 0.0332

with the T-P parameter function of eq. (9):

    Par(T,P) = c1 + c2 T + c3/T + c4 T^2 + c5/T^2 + c6 P + c7 P T
               + c8 P/T + c9 P/T^2 + c10 P^2 T          [P in bar]

* mu_l0/RT, lam_CH4-Na, xi_CH4-Na-Cl coefficients: paper Table 3.
* phi_CH4: iteratively from the Duan, Moller, Weare (1992b) EoS for
  pure CH4 (paper Appendix A, eqs. A1-A4; Tc = 190.6 K,
  Pc = 46.41 bar, R = 83.14472 bar cm3/mol/K).
* Gas-phase water content: paper eqs. (5)-(6):
      y_H2O = (x_H2O psat/(phi_H2O P)) exp(v_l (P - psat)/(RT)),
  with phi_H2O from eq. (6) + Table 1, pure-water psat and saturated
  liquid molar volume from the IAPWS-95 auxiliary equations of Wagner
  & Pruss (as used via Shibue 2003), and x_H2O = 1 - 2 m_ions/(n_w +
  m_ions) (paper: "1 - 2 x_NaCl", x_NaCl counted per ion, which
  reproduces the paper's Tables 5-8); then y_CH4 = 1 - y_H2O (eq. (4)).

Coefficient transcription was cross-verified against two independent
open-source implementations: Heineken/BrineProp
(GasData/solubility_CH4_pTX_Duan2006.mo + fugacity_CH4_Duan1992.mo +
fugacity_H2O_Duan2006CH4.mo) and ufz/ogs5 (GCC/VLE.cpp), plus the
paper PDF itself (Tables 1 and 3, eqs. (9), (15), (A1)-(A4)).

Validity (the AUTHORS' stated range): 273-523 K (parameterized on data
to 513-565 K; the paper's own solubility tables extend to 573 K, which
is the limit enforced here), 1-2000 bar, 0-6 mol/kg \\ce{NaCl}.  The
salinity ceiling is enforced as a POLICY guard since 2026-09-14 --
``--stress`` releases it (see :data:`MAX_IONIC_STRENGTH`); it bites on
3 of the benchmark's 469 \\ce{CH4} solubility rows.

Regression anchors: the paper's Tables 4-8 (calculated m_CH4 grids in
pure water and 1/2/4/6 m NaCl) are encoded in the test suite.
"""
from __future__ import annotations

import math

from bench.core.base import BrineGasModel, FreeParam, Unsupported

_NW = 1.0 / 0.01801528     # mol water per kg water

# --------------------------------------------------- validity envelope
#: Salinity ceiling, **the authors' own number**: Duan & Mao (2006)
#: introduce their model as covering "the H2O-CH4-NaCl system
#: (273-523 K, 1-2000 bar and 0-6 molality of NaCl)" (Sec. 1), and the
#: abstract repeats the same window.  Their Section 5.1 extension to
#: \\ce{K+}, \\ce{Ca^2+}, \\ce{Mg^2+} and \\ce{SO4^2-} states no range
#: of its own -- it is explicitly a theoretical extrapolation ("Because
#: of the data limitations for aqueous solutions with salts other than
#: NaCl, it is impossible to fit directly to experimental measurements
#: ... We therefore take a theoretically predictive approach"), so the
#: \ce{NaCl} window is the only stated one and is applied to every
#: brine on the IONIC-STRENGTH basis, which coincides with molality
#: for the \\ce{NaCl} the number was stated for.
#:
#: This is a DIFFERENT number from the \\ce{CO2} correlation's 4.3
#: mol/kg (Duan & Sun 2003): each correlation gets the limit its own
#: authors state.
MAX_IONIC_STRENGTH = 6.0

#: shared with the CO2 twin so the two correlations cannot drift apart
#: on what "ionic strength" means
from .duan_sun_co2 import ionic_strength  # noqa: E402

# ------------------------------------------------- Table 3 parameters
# Par(T,P) coefficients c1..c10 of eq. (9); Duan & Mao (2006) Table 3.
_MU_L0_RT = (
    0.83143711e+1,    # c1
    -0.72772168e-3,   # c2
    0.21489858e+4,    # c3
    -0.14019672e-4,   # c4
    -0.66743449e+6,   # c5
    0.76985890e-2,    # c6
    -0.50253331e-5,   # c7
    -0.30092013e+1,   # c8
    0.48468502e+3,    # c9
    0.0,              # c10
)
_LAMBDA_CH4_NA = (
    -0.81222036e+0,   # c1
    0.10635172e-2,    # c2
    0.18894036e+3,    # c3
    0.0, 0.0,
    0.44105635e-4,    # c6
    0.0, 0.0, 0.0,
    -0.46797718e-10,  # c10
)
_XI_CH4_NA_CL = (
    -0.29903571e-2,   # c1 (constant; all other c's zero)
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
)
# lam_CH4-SO4 = 0.0332, stated below eq. (15) of Duan & Mao (2006).
_LAMBDA_CH4_SO4 = 0.0332

# ------------------------- phi_H2O in CH4-rich gas, eq. (6) + Table 1
# phi_H2O = exp(a1 + a2 P + a3 P^2 + a4 P T + a5 P/T + a6 P^2/T)
# Signs per BrineProp fugacity_H2O_Duan2006CH4.mo (paper Table 1).
_A_H2O = (-1.42006707e-2, 1.08369910e-2, -1.59213160e-6,
          -1.10804676e-5, -3.14287155e+0, 1.06338095e-3)

# --------------------- Duan, Moller, Weare (1992b) EoS for pure CH4
# Paper Appendix A; a1..a15 cross-checked BrineProp vs ufz/ogs5.
_EOS_A = (8.72553928e-2, -7.52599476e-1, 3.75419887e-1,
          1.07291342e-2, 5.49626360e-3, -1.84772802e-2,
          3.18993183e-4, 2.11079375e-4, 2.01682801e-5,
          -1.65606189e-5, 1.19614546e-4, -1.08087289e-4,
          4.48262295e-2, 7.53970000e-1, 7.71670000e-2)
_TC_CH4 = 190.6      # K   (Appendix A)
_PC_CH4 = 46.41      # bar (Appendix A)
_R = 83.14472        # bar cm3 / (mol K) (Appendix A)

# ---- IAPWS-95 auxiliary equations (Wagner & Pruss), for eq. (5) ----
# Saturation pressure of pure water:
_WP_A = (-7.85951783, 1.84408259, -11.7866497, 22.6807411,
         -15.9618719, 1.80122502)
_WP_EXP = (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)
_TC_H2O = 647.096    # K
_PC_H2O = 220.64     # bar
# Saturated liquid density:
_WP_B = (1.99274064, 1.09965342, -0.510839303, -1.75493479,
         -45.5170352, -6.74694450e5)
_WP_BEXP = (1.0 / 3, 2.0 / 3, 5.0 / 3, 16.0 / 3, 43.0 / 3, 110.0 / 3)
_RHOC_H2O = 322.0    # kg/m3
_M_H2O = 18.015268   # g/mol


def _par(T_K: float, P_bar: float, c) -> float:
    """Duan & Mao (2006) eq. (9) T-P parameter function."""
    return (c[0] + c[1] * T_K + c[2] / T_K + c[3] * T_K * T_K
            + c[4] / (T_K * T_K) + c[5] * P_bar + c[6] * P_bar * T_K
            + c[7] * P_bar / T_K + c[8] * P_bar / (T_K * T_K)
            + c[9] * P_bar * P_bar * T_K)


def psat_h2o_iapws(T_K: float) -> float:
    """Pure-water saturation pressure [bar] (Wagner-Pruss auxiliary)."""
    tau = 1.0 - T_K / _TC_H2O
    s = sum(a * tau ** e for a, e in zip(_WP_A, _WP_EXP))
    return _PC_H2O * math.exp(_TC_H2O / T_K * s)


def vl_h2o_iapws(T_K: float) -> float:
    """Saturated liquid water molar volume [cm3/mol] (Wagner-Pruss)."""
    tau = 1.0 - T_K / _TC_H2O
    rho = _RHOC_H2O * (1.0 + sum(b * tau ** e
                                 for b, e in zip(_WP_B, _WP_BEXP)))
    return _M_H2O / rho * 1000.0    # (g/mol)/(kg/m3) * 1000 = cm3/mol


#: volume-root bracket scan: geometric grid with a fixed node count
#: (deterministic).  The lower bound is a HARD-SPHERE floor, not a
#: numerical convenience: closest packing of CH4 spheres of
#: sigma = 3.758 A is N_A sigma^3 / sqrt(2) = 22.6 cm3/mol, so no real
#: molar volume can lie below ~20.  The truncated virial polynomial of
#: DMW-1992b nevertheless has a spurious sign change down at
#: Vr ~ 0.017 (V ~ 5.7 cm3/mol at 523 K), where the 1/Vr^5 term
#: dominates and the expansion is meaningless; scanning from 20 keeps
#: that artifact out of the bracket list so the uniqueness check below
#: tests the physical branch structure rather than the polynomial's.
_VROOT_LO_CM3 = 20.0
_VROOT_NODES = 2000
#: bisection tolerance, relative on V
_VROOT_RTOL = 1e-13


def _volume_root_bisect(T_K, P_bar, z_of_vr, Vc):
    """Molar volume [cm3/mol] solving V = Z(V) R T / P by bracketing.

    Fallback for the states where the successive substitution above
    diverges.  CH4 is supercritical over the whole 273-573 K range of
    this correlation, so the EoS must have exactly ONE real volume
    root; finding several means we are not in the regime this routine
    was reasoned about, and we refuse to pick a branch by guesswork
    rather than return a number from the wrong one.
    """
    def resid(V):
        return z_of_vr(V / Vc) * _R * T_K / P_bar - V

    # The dense-gas branch is much STIFFER than ideal (Z rises well
    # above 1: Z ~ 2.4 at 298 K / 1379 bar), so the root sits ABOVE the
    # ideal-gas volume, not below it.  Bracket generously on both sides.
    hi = max(20.0 * _R * T_K / P_bar, 100.0)
    if hi <= _VROOT_LO_CM3:
        raise RuntimeError(
            f"CH4 EoS volume bracket degenerate at T={T_K} K, "
            f"P={P_bar} bar")
    ratio = (hi / _VROOT_LO_CM3) ** (1.0 / (_VROOT_NODES - 1))
    grid, f_prev, V_prev, brackets = [], None, None, []
    for k in range(_VROOT_NODES):
        V = _VROOT_LO_CM3 * ratio ** k
        try:
            f = resid(V)
        except (OverflowError, ValueError):
            f_prev, V_prev = None, V
            continue
        if not math.isfinite(f):
            f_prev, V_prev = None, V
            continue
        if f == 0.0:
            return V
        if f_prev is not None and f_prev * f < 0.0:
            brackets.append((V_prev, V))
        f_prev, V_prev = f, V
        grid.append(V)
    if not brackets:
        raise RuntimeError(
            f"CH4 EoS has no real volume root at T={T_K} K, "
            f"P={P_bar} bar (successive substitution diverged and the "
            f"bracket scan found no sign change)")
    if len(brackets) > 1:
        raise RuntimeError(
            f"CH4 EoS volume root is not unique at T={T_K} K, "
            f"P={P_bar} bar ({len(brackets)} sign changes); refusing to "
            f"select a branch")
    lo, hi = brackets[0]
    f_lo = resid(lo)
    while (hi - lo) > _VROOT_RTOL * hi:
        mid = math.sqrt(lo * hi)
        f_mid = resid(mid)
        if f_mid == 0.0:
            return mid
        if f_lo * f_mid < 0.0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return math.sqrt(lo * hi)


def _phi_ch4_duan1992_iters(T_K: float, P_bar: float):
    """(phi_CH4, n_volume_iters) -- see :func:`phi_ch4_duan1992`.

    The iteration count is the number of successive-substitution sweeps
    of the volume loop below; exposed for the cost sweep
    (bench/run_cost_sweep.py).
    """
    a = _EOS_A
    alpha, beta, gamma = a[12], a[13], a[14]
    Tr = T_K / _TC_CH4
    Vc = _R * _TC_CH4 / _PC_CH4
    B = a[0] + a[1] / Tr ** 2 + a[2] / Tr ** 3
    C = a[3] + a[4] / Tr ** 2 + a[5] / Tr ** 3
    D = a[6] + a[7] / Tr ** 2 + a[8] / Tr ** 3
    E = a[9] + a[10] / Tr ** 2 + a[11] / Tr ** 3
    F = alpha / Tr ** 3

    def z_of_vr(Vr):
        return (1.0 + B / Vr + C / Vr ** 2 + D / Vr ** 4 + E / Vr ** 5
                + F / Vr ** 2 * (beta + gamma / Vr ** 2)
                * math.exp(-gamma / Vr ** 2))

    V = _R * T_K / P_bar          # ideal-gas start
    for it in range(300):
        Vr = V / Vc
        Z = z_of_vr(Vr)
        V_new = Z * _R * T_K / P_bar
        if abs(V_new - V) < 1e-10 * max(1.0, abs(V)):
            V = V_new
            break
        # light damping after the first few sweeps (BrineProp scheme)
        V = V_new if it < 5 else 0.7 * V_new + 0.3 * V
    else:
        # Successive substitution V <- Z(V) RT/P is unconditionally
        # divergent on the dense-gas branch of the DMW-1992b EoS (above
        # roughly 440 bar at 273 K, rising to ~1785 bar at 473 K), and
        # 0.7/0.3 damping does not rescue it.  The root is still THERE
        # -- Duan & Mao print m_CH4 at these conditions -- so giving up
        # here is a SOLVER failure, not a domain limit.  Raising
        # Unsupported (the pre-2026-09 behaviour) told the scoring
        # harness "outside the model's parameterization" and credited
        # the correlation with a clean domain boundary it does not have,
        # silently dropping 49 real database rows.  Bracket and bisect
        # instead; only a genuine absence of a real root is a failure.
        V = _volume_root_bisect(T_K, P_bar, z_of_vr, Vc)
        it = 299
    Vr = V / Vc
    Z = z_of_vr(Vr)
    G = F / (2.0 * gamma) * (beta + 1.0 -
                             (beta + 1.0 + gamma / Vr ** 2)
                             * math.exp(-gamma / Vr ** 2))
    ln_phi = (Z - 1.0 - math.log(Z) + B / Vr + C / (2.0 * Vr ** 2)
              + D / (4.0 * Vr ** 4) + E / (5.0 * Vr ** 5) + G)
    return math.exp(ln_phi), it + 1


def phi_ch4_duan1992(T_K: float, P_bar: float) -> float:
    """CH4 fugacity coefficient from the DMW-1992b EoS (Appendix A).

    Solved by damped successive substitution on V (single supercritical
    gas root for T > Tc = 190.6 K, which covers the model's whole
    273-573 K range).
    """
    return _phi_ch4_duan1992_iters(T_K, P_bar)[0]


def phi_h2o_duan2006(T_K: float, P_bar: float) -> float:
    """Water fugacity coefficient in CH4-rich gas, eq. (6) + Table 1."""
    a = _A_H2O
    return math.exp(a[0] + a[1] * P_bar + a[2] * P_bar ** 2
                    + a[3] * P_bar * T_K + a[4] * P_bar / T_K
                    + a[5] * P_bar ** 2 / T_K)


class DuanMao2006CH4(BrineGasModel):
    """Duan-Mao 2006 CH4-brine solubility model."""

    name = "duan_mao_2006_ch4"
    engine = "python"
    references = [
        "Duan, Z., Mao, S. (2006). Geochim. Cosmochim. Acta 70, "
        "3369-3386.",
        "Duan, Z., Moller, N., Weare, J.H. (1992). Geochim. Cosmochim. "
        "Acta 56, 2605-2617 (pure-CH4 EoS, Appendix A reprint).",
        "Coefficients cross-checked against Heineken/BrineProp "
        "solubility_CH4_pTX_Duan2006.mo and ufz/ogs5 GCC/VLE.cpp.",
    ]

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): set after
    #: every solubility() call.  The working equation (15) is closed
    #: form except for the DMW-1992b pure-CH4 volume iteration inside
    #: phi_CH4 -- that count is reported as inner_iters.
    last_stats = None

    #: stress-mode flag (bench/core/scoring.py convention); consulted
    #: only by the POLICY ionic-strength guard in :meth:`_check_brine`.
    #: The negative-molality rejection is STRUCTURAL; the T/P checks
    #: are left unconditional (same note as the CO2 twin).
    stress = False

    _PARAM_KEYS = (
        [f"mu_c{i+1}" for i in range(10)]
        + [f"lam_c{i+1}" for i in range(10)]
        + ["xi_c1", "lam_so4"]
    )

    def __init__(self):
        self._mu = list(_MU_L0_RT)
        self._lam = list(_LAMBDA_CH4_NA)
        self._xi = list(_XI_CH4_NA_CL)
        self._lam_so4 = _LAMBDA_CH4_SO4

    # ---------------------------------------------------- parameters
    def published_params(self) -> dict:
        p = {}
        for i in range(10):
            p[f"mu_c{i+1}"] = _MU_L0_RT[i]
            p[f"lam_c{i+1}"] = _LAMBDA_CH4_NA[i]
        p["xi_c1"] = _XI_CH4_NA_CL[0]
        p["lam_so4"] = _LAMBDA_CH4_SO4
        return p

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            if k not in self._PARAM_KEYS:
                raise KeyError(f"{self.name}: unknown parameter {k!r}")
            if k == "xi_c1":
                self._xi[0] = float(v)
            elif k == "lam_so4":
                self._lam_so4 = float(v)
            else:
                fam, idx = k.split("_c")
                i = int(idx) - 1
                {"mu": self._mu, "lam": self._lam}[fam][i] = float(v)

    def free_param_spec(self) -> list:
        # CH4-ion interaction coefficients only (mu_l0/RT is the
        # pure-water anchor).  Brackets: published +/- 2x scale.
        spec = []
        scales_lam = {0: 0.5, 1: 1e-3, 2: 100.0, 5: 5e-5, 9: 5e-10}
        for i, s in scales_lam.items():
            v = _LAMBDA_CH4_NA[i]
            w = 2.0 * max(abs(v), s)
            spec.append(FreeParam(f"lam_c{i+1}", v, v - w, v + w,
                                  note="lambda_CH4-Na, DM2006 Table 3"))
        v = _XI_CH4_NA_CL[0]
        spec.append(FreeParam("xi_c1", v, v - 2 * abs(v), v + 2 * abs(v),
                              note="xi_CH4-Na-Cl, DM2006 Table 3"))
        spec.append(FreeParam("lam_so4", _LAMBDA_CH4_SO4, -0.1, 0.2,
                              note="lam_CH4-SO4, DM2006 eq. (15)"))
        return spec

    # ---------------------------------------------------- properties
    def _check_range(self, T_K: float, P_bar: float) -> None:
        # 273-523 K is the paper's title range; its own solubility
        # tables extend to 573 K, which we allow (documented).
        if not (273.0 <= T_K <= 573.15):
            raise Unsupported(
                f"{self.name}: T={T_K} K outside 273-573.15 K validity")
        if not (1.0 <= P_bar <= 2000.0):
            raise Unsupported(
                f"{self.name}: P={P_bar} bar outside 1-2000 bar validity")

    def _check_brine(self, mi) -> None:
        """Composition guards; same two kinds as the \\ce{CO2} twin
        (:mod:`bench.models.correlations.duan_sun_co2`).

        * negative molality -> STRUCTURAL :class:`Unsupported`, in
          every mode;
        * ionic strength above :data:`MAX_IONIC_STRENGTH` -> POLICY
          guard, released by ``model.stress`` exactly like e-PR-CPA's
          ``MS_MAX_GAS`` cap (bench/core/scoring.py, stress-mode
          section).

        The ceiling differs from the \\ce{CO2} correlation's because
        the authors' stated ceiling differs: Duan & Mao (2006) claim
        "the H2O-CH4-NaCl system (273-523 K, 1-2000 bar and 0-6
        molality of NaCl)".
        """
        if any(float(m) < 0.0 for m in mi):
            raise Unsupported(
                f"{self.name}: negative molality in {list(mi)!r}")
        if getattr(self, "stress", False):
            return
        I = ionic_strength(mi)
        if I > MAX_IONIC_STRENGTH + 1e-9:
            raise Unsupported(
                f"{self.name}: ionic strength {I:.3f} mol/kg exceeds the "
                f"{MAX_IONIC_STRENGTH} mol/kg stated validity limit of "
                f"Duan & Mao (2006) (score with --stress to evaluate "
                f"out of domain)")

    def _y_h2o(self, T_K: float, P_bar: float, mi) -> float:
        """Eq. (5): y_H2O = (x_H2O psat/(phi_H2O P)) exp(vl(P-ps)/RT).

        x_H2O = 1 - 2 m_ions/(n_w + m_ions), with m_ions the sum of the
        ion molalities (x_NaCl of the paper's "1 - 2 x_NaCl" counted per
        ion, x_NaCl = m_ions/(n_w + m_ions)).  This is the form that
        reproduces Duan & Mao (2006) Tables 5-8 (1/2/4/6 m NaCl) to a
        median 0.002-0.02 % and at most 2 % (Correlation project,
        results/correlation_check_2026-10-22 and
        results/duanmao_fix_2026-10-22).  The earlier reading of the
        text, x_NaCl = m/(n_w + m), differed from the tables by up to
        42 % at 573 K, 100 bar, 4 m.  The same expression is applied to
        2:1 salts (sum of all ion molalities).
        """
        m_ions = sum(float(m) for m in mi)
        # Duan & Mao (2006) eq. (5) as used for their Tables 4-8
        x_h2o = 1.0 - 2.0 * m_ions / (_NW + m_ions)
        ps = psat_h2o_iapws(T_K)
        vl = vl_h2o_iapws(T_K)
        phi_w = phi_h2o_duan2006(T_K, P_bar)
        return (x_h2o * ps / (phi_w * P_bar)
                * math.exp(vl * (P_bar - ps) / (_R * T_K)))

    def solubility(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        if gas != "ch4":
            raise Unsupported(f"{self.name} is a CH4-only correlation")
        self._check_range(T_K, P_bar)
        self._check_brine(mi)
        mNa, mCl, mK, mCa, mMg, mSO4 = (float(m) for m in mi)
        y_ch4 = 1.0 - self._y_h2o(T_K, P_bar, mi)     # eq. (4)
        if y_ch4 <= 0.0:
            raise Unsupported(
                f"{self.name}: P={P_bar} bar below water psat at "
                f"T={T_K} K")
        phi, n_vol = _phi_ch4_duan1992_iters(T_K, P_bar)
        # cost instrumentation: no outer equilibrium loop (gamma-phi
        # correlation, eq. (15) closed form); inner_iters = successive-
        # substitution sweeps of the DMW-1992b CH4 volume solve inside
        # phi_CH4; no residual-Helmholtz/fugacity kernel exists (the
        # Z(V) virial evaluation is counted via inner_iters only).
        self.last_stats = {"outer_iters": 0, "inner_iters": n_vol,
                           "helmholtz_evals": 0}
        mu = _par(T_K, P_bar, self._mu)
        lam = _par(T_K, P_bar, self._lam)
        xi = _par(T_K, P_bar, self._xi)
        cat = mNa + mK + 2.0 * mCa + 2.0 * mMg
        # Duan & Mao (2006) eq. (15)
        ln_m = (math.log(y_ch4 * phi * P_bar) - mu
                - 2.0 * lam * cat
                - xi * cat * (mCl + 2.0 * mSO4)
                - 4.0 * self._lam_so4 * mSO4)
        return math.exp(ln_m)

    def y_h2o(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        """Gas-phase water mole fraction, Duan & Mao (2006) eq. (5)."""
        if gas != "ch4":
            raise Unsupported(f"{self.name} is a CH4-only correlation")
        self._check_range(T_K, P_bar)
        self._check_brine(mi)
        return min(self._y_h2o(T_K, P_bar, mi), 1.0)
