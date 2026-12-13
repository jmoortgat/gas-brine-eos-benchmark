"""Duan-Sun (2003/2006) CO2 solubility correlation (gamma-phi baseline).

Model
-----
Non-iterative gamma-phi correlation for CO2 solubility in water and
Na-K-Ca-Mg-Cl-SO4 brines:

    ln m_CO2 = ln(y_CO2 phi_CO2 P) - mu_l0/RT
               - 2 lam_CO2-Na (mNa + mK + 2 mCa + 2 mMg)
               - zeta_CO2-Na-Cl mCl (mNa + mK + mCa + mMg)
               + 0.07 mSO4

which is eq. (9) of Duan, Sun, Zhu, Chou (2006), Marine Chemistry 98,
131-139 ("An improved model for the calculation of CO2 solubility in
aqueous solutions containing Na+, K+, Ca2+, Mg2+, Cl-, and SO4 2-"),
built on Duan & Sun (2003), Chemical Geology 193, 257-271.  The 2006
paper replaces the iterative fifth-order virial EoS of the 2003 model
with a non-iterative fugacity-coefficient correlation (their eq. (2)
+ Table 1, six T-P ranges).

Parameter provenance
--------------------
* mu_l0/RT, lambda_CO2-Na, zeta_CO2-Na-Cl coefficients and the
  Par(T,P) functional form: Duan & Sun (2003) Table 2 / eq. (7)
  (identical values reprinted in Duan et al. 2006 Table 2).
* Non-iterative phi_CO2: Duan et al. (2006) eq. (2) + Table 1.
* Water saturation pressure: empirical psat formula of Duan & Sun
  (2003) (Tc = 647.29 K, Pc = 220.85 bar).
* All coefficient values were cross-verified against two independent
  open-source implementations that transcribe the printed tables:
  Reaktoro (Models/ActivityModels/ActivityModelDuanSun.cpp) and
  ljalil/CarbonexML (models/duan_sun_2006/DuanSun2006.py); the
  lambda/zeta values additionally agree with ufz/ogs5 (GCC/VLE.cpp).

Validity (the AUTHORS' stated range, enforced -- see
:data:`MAX_IONIC_STRENGTH` for the quotations): 273-533 K, 0-2000 bar,
ionic strength 0-4.3 mol/kg-water.  The salinity ceiling is a POLICY
guard in the harness sense: ``--stress`` releases it and scores the
honest extrapolation, default mode records those rows ``unsupported``.
Until 2026-09-14 the ceiling was documented here but never enforced,
so 30 % of the benchmark's scored \\ce{CO2} rows were extrapolations
reported as the correlation's accuracy.  Far enough out the
extrapolation also reverses sign: eq. (9)'s salinity terms are linear
and bilinear in the molalities, so at fixed (T, P) the predicted
\\ce{CO2} molality passes through a minimum and then rises with
salinity -- salting-IN, which no measurement supports.  The turning
point moves with condition: measured on this implementation it sits at
18.6 mol/kg \\ce{NaCl} at 298 K/50 bar, 14.9 at 323 K/100 bar, 10.5 at
373 K/200 bar and 6.9 at 423 K/500 bar, i.e. within a factor 1.6 of
the stated ceiling at geothermal conditions.

Known limitation (encoded in the tests): the SO4 treatment is the
crude "+0.07 mSO4" correction; dos Santos et al. (2021, Chem. Geol.
582:120442) quote (via Sun et al. 2021) an AAD of 27.33 % for
CO2 + Na2SO4 systems over 215 points because the model lacks a
proper lambda_CO2-SO4.
"""
from __future__ import annotations

import math

from bench.core.base import BrineGasModel, FreeParam, Unsupported

# ---------------------------------------------------------------- constants
# mol water per kg water (M_w = 18.01528 g/mol), shared convention
_NW = 1.0 / 0.01801528

# Par(T,P) coefficient sets, Duan & Sun (2003) Table 2 (T in K, P in bar):
# Par = c1 + c2 T + c3/T + c4 T^2 + c5/(630-T) + c6 P + c7 P lnT
#       + c8 P/T + c9 P/(630-T) + c10 P^2/(630-T)^2 + c11 T lnP   [eq. (7)]
_MU_L0_RT = (  # mu_l0(CO2)/RT column
    28.9447706,      # c1
    -0.0354581768,   # c2
    -4770.67077,     # c3
    1.02782768e-5,   # c4
    33.8126098,      # c5
    9.04037140e-3,   # c6
    -1.14934031e-3,  # c7
    -0.307405726,    # c8
    -0.0907301486,   # c9
    9.32713393e-4,   # c10
    0.0,             # c11
)
_LAMBDA_CO2_NA = (  # lambda_CO2-Na column
    -0.411370585,    # c1
    6.07632013e-4,   # c2
    97.5347708,      # c3
    0.0, 0.0, 0.0, 0.0,
    -0.0237622469,   # c8
    0.0170656236,    # c9
    0.0,
    1.41335834e-5,   # c11
)
_ZETA_CO2_NA_CL = (  # zeta_CO2-Na-Cl column
    3.36389723e-4,   # c1
    -1.98298980e-5,  # c2
    0.0, 0.0, 0.0, 0.0, 0.0,
    2.12220830e-3,   # c8
    -5.24873303e-3,  # c9
    0.0, 0.0,
)
# SO4 correction coefficient in eq. (9) of Duan et al. (2006): +0.07 mSO4
_SO4_COEFF = 0.07

# --------------------------------------------------- validity envelope
#: Ionic-strength ceiling of the correlation, **the authors' own
#: number**: Duan & Sun (2003) state their model's range three times in
#: the same words -- in the title ("from 273 to 533 K and from 0 to
#: 2000 bar"), in the abstract ("for temperatures from 273 to 533 K,
#: for pressures from 0 to 2000 bar, and for ionic strength from 0 to
#: 4.3 m") and in their Conclusions ("in the temperature range from
#: 273 to 533 K, for pressures from 0 to 2000 bar, and for ionic
#: strength from 0 to 4.3 m"); their Introduction quotes the slightly
#: rounder "(273-533 K, 0-2000 bar, 0-4 m)".  The stricter of the two
#: readings would be 4 m; the 4.3 m of the abstract and conclusions is
#: adopted, being the number the authors put on the model itself and
#: the one the literature quotes back at it -- Chabab et al. (2019,
#: IJGGC 91:102825), comparing this very model, write that "the Duan
#: model is widely used for the \\ce{CO2}-brine system, but it is
#: limited to a molality of 4.3 m (mol/kgw), therefore for storage
#: applications in salt caverns (saturated brine), it is necessary to
#: take the risk of extrapolation beyond the 4.3 m".
#:
#: The 2006 multi-ion extension (Marine Chemistry 98:131-139) reprints
#: the 2003 interaction coefficients unchanged (their Table 2) and
#: adds ions rather than salinity range, so 4.3 m is the ceiling of
#: the parameterization this module evaluates, whichever of the two
#: papers is cited for it.
#:
#: Basis: IONIC STRENGTH I = 1/2 sum_i m_i z_i^2 (the quantity the
#: authors name), which equals the molality for a 1:1 salt.
MAX_IONIC_STRENGTH = 4.3

#: ion charges in bench.core.base.IONS order (Na, Cl, K, Ca, Mg, SO4)
_ION_CHARGES = (1, -1, 1, 2, 2, -2)


def ionic_strength(mi) -> float:
    """I = 1/2 sum_i m_i z_i^2 [mol/kg-water] for the 6-ion vector."""
    return 0.5 * sum(float(m) * z * z
                     for m, z in zip(mi, _ION_CHARGES))

# Non-iterative fugacity coefficient, Duan et al. (2006) Table 1.
# phi = c1 + (c2 + c3 T + c4/T + c5/(T-150)) P + (c6 + c7 T + c8/T) P^2
#       + (c9 + c10 T + c11/T) lnP + (c12 + c13 T)/P + c14/T + c15 T^2
# One row of 15 coefficients per T-P range (ranges defined in _phi_range).
_PHI_TABLE = (
    # Range 1: 273 K < T < 573 K, P < P1
    (1.0, 4.7586835e-3, -3.3569963e-6, 0.0, -1.3179396,
     -3.8389101e-6, 0.0, 2.2815104e-3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    # Range 2: 273 K < T < 340 K, P1 <= P < 1000 bar
    (-7.1734882e-1, 1.5985379e-4, -4.9286471e-7, 0.0, 0.0,
     -2.7855285e-7, 1.1877015e-9, 0.0, 0.0, 0.0, 0.0,
     -96.539512, 4.4774938e-1, 101.81078, 5.3783879e-6),
    # Range 3: 273 K < T < 340 K, P >= 1000 bar
    (-6.5129019e-2, -2.1429977e-4, -1.1444930e-6, 0.0, 0.0,
     -1.1558081e-7, 1.1952370e-9, 0.0, 0.0, 0.0, 0.0,
     -221.34306, 0.0, 71.820393, 6.6089246e-6),
    # Range 4: 340 K <= T < 435 K, P1 <= P <= 1000 bar
    (5.0383896, -4.4257744e-3, 0.0, 1.9572733, 0.0,
     2.4223436e-6, 0.0, -9.3796135e-4, -1.5026030, 3.0272240e-3,
     -31.377342, -12.847063, 0.0, 0.0, -1.5056648e-5),
    # Range 5: 340 K <= T < 435 K, P > 1000 bar
    (-16.063152, -2.7057990e-3, 0.0, 1.4119239e-1, 0.0,
     8.1132965e-7, 0.0, -1.1453082e-4, 2.3895671, 5.0527457e-4,
     -17.763460, 985.92232, 0.0, 0.0, -5.4965256e-7),
    # Range 6: T >= 435 K, P > P1
    (-1.5693490e-1, 4.4621407e-4, -9.1080591e-7, 0.0, 0.0,
     1.0647399e-7, 2.4273357e-10, 0.0, 3.5874255e-1, 6.3319710e-5,
     -249.89661, 0.0, 0.0, 888.76800, -6.6348003e-7),
)

# Water psat correlation, Duan & Sun (2003):
# P = (Pc T/Tc) [1 + c1 (-t)^1.9 + c2 t + c3 t^2 + c4 t^3 + c5 t^4],
# t = (T - Tc)/Tc; Tc = 647.29 K, Pc = 220.85 bar.
_PSAT_C = (-38.640844, 5.8948420, 59.876516, 26.654627, 10.637097)
_TC_H2O = 647.29     # K
_PC_H2O = 220.85     # bar

# CO2 vapor-pressure auxiliary equation, Span & Wagner (1996) eq. (3.13),
# used only to set the range-1/range-2 boundary P1 for T < Tc(CO2)
# (Duan et al. 2006 Table 1: "P1 = Ps of CO2 for T < 305 K").
_SW_A = (-7.0602087, 1.9391218, -1.6463597, -3.2995634)
_SW_T = (1.0, 1.5, 2.0, 4.0)
_TC_CO2 = 304.1282   # K
_PC_CO2 = 73.773     # bar  (7.3773 MPa)


def _par(T_K: float, P_bar: float, c) -> float:
    """Duan & Sun (2003) eq. (7) T-P interaction-parameter function."""
    return (c[0] + c[1] * T_K + c[2] / T_K + c[3] * T_K * T_K
            + c[4] / (630.0 - T_K) + c[5] * P_bar
            + c[6] * P_bar * math.log(T_K) + c[7] * P_bar / T_K
            + c[8] * P_bar / (630.0 - T_K)
            + c[9] * P_bar * P_bar / (630.0 - T_K) ** 2
            + c[10] * T_K * math.log(P_bar))


def psat_h2o_duan2003(T_K: float) -> float:
    """Water saturation pressure [bar], Duan & Sun (2003) formula."""
    t = (T_K - _TC_H2O) / _TC_H2O
    return (_PC_H2O * T_K / _TC_H2O) * (
        1.0 + _PSAT_C[0] * (-t) ** 1.9 + _PSAT_C[1] * t
        + _PSAT_C[2] * t ** 2 + _PSAT_C[3] * t ** 3 + _PSAT_C[4] * t ** 4)


def _psat_co2(T_K: float) -> float:
    """CO2 saturation pressure [bar], Span & Wagner (1996) eq. (3.13)."""
    s = sum(a * (1.0 - T_K / _TC_CO2) ** t for a, t in zip(_SW_A, _SW_T))
    return _PC_CO2 * math.exp(_TC_CO2 / T_K * s)


def _phi_range(T_K: float, P_bar: float) -> int:
    """T-P range index (0-5) for the Duan et al. (2006) Table 1 rows."""
    if T_K < _TC_CO2:
        P1 = _psat_co2(T_K)          # Table 1: P1 = Ps(CO2) below ~305 K
    elif T_K < 405.0:
        P1 = 75.0 + (T_K - 305.0) * 1.25
    else:
        P1 = 200.0
    if 273.0 < T_K < 573.0 and P_bar < P1:
        return 0                     # Range 1
    if 273.0 < T_K < 340.0:
        return 1 if P_bar < 1000.0 else 2   # Ranges 2, 3
    if 340.0 <= T_K < 435.0:
        return 3 if P_bar <= 1000.0 else 4  # Ranges 4, 5
    if T_K >= 435.0:
        return 5                     # Range 6
    raise Unsupported(f"phi_CO2 undefined at T={T_K} K, P={P_bar} bar")


def phi_co2_duan2006(T_K: float, P_bar: float) -> float:
    """Non-iterative CO2 fugacity coefficient, Duan et al. (2006) eq. (2)."""
    c = _PHI_TABLE[_phi_range(T_K, P_bar)]
    return (c[0]
            + (c[1] + c[2] * T_K + c[3] / T_K + c[4] / (T_K - 150.0)) * P_bar
            + (c[5] + c[6] * T_K + c[7] / T_K) * P_bar ** 2
            + (c[8] + c[9] * T_K + c[10] / T_K) * math.log(P_bar)
            + (c[11] + c[12] * T_K) / P_bar
            + c[13] / T_K + c[14] * T_K ** 2)


class DuanSun2006CO2(BrineGasModel):
    """Duan-Sun 2003/2006 CO2-brine solubility correlation."""

    name = "duan_sun_2006_co2"
    engine = "python"
    references = [
        "Duan, Z., Sun, R. (2003). Chem. Geol. 193, 257-271.",
        "Duan, Z., Sun, R., Zhu, C., Chou, I.-M. (2006). "
        "Marine Chemistry 98, 131-139.",
        "Coefficients cross-checked against Reaktoro "
        "ActivityModelDuanSun.cpp and ljalil/CarbonexML DuanSun2006.py.",
    ]

    # parameter keys -> (table, index) for set_params
    _PARAM_KEYS = (
        [f"mu_c{i+1}" for i in range(11)]
        + [f"lam_c{i+1}" for i in range(11)]
        + [f"zeta_c{i+1}" for i in range(11)]
        + ["so4_coeff"]
    )

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): set after
    #: every solubility() call.  The Duan-Sun 2006 working equation is
    #: fully closed-form (non-iterative phi_CO2, eq. (2) + Table 1), so
    #: all counters are legitimately zero.
    last_stats = None

    #: stress-mode flag (bench/core/scoring.py convention).  Set by the
    #: harness before evaluation; consulted ONLY by the POLICY
    #: ionic-strength guard in :meth:`_check_brine`.
    #:
    #: The negative-molality rejection is STRUCTURAL and stays in force
    #: under stress.  The 273-533 K / 0-2000 bar checks in
    #: :meth:`_check_range` are left unconditional as they were before
    #: the salinity guard existed -- they are stated-domain limits too,
    #: so they could equally be made stress-releasable, but changing
    #: them would silently move the published stress numbers and is a
    #: separate decision; the guard that was missing, and that this
    #: flag governs, is the salinity one.  (The six-window T-P guard
    #: inside :func:`phi_co2_duan2006` IS structural: Duan et al. 2006
    #: Table 1 has no coefficients outside those windows.)
    stress = False

    def __init__(self):
        self._mu = list(_MU_L0_RT)
        self._lam = list(_LAMBDA_CO2_NA)
        self._zeta = list(_ZETA_CO2_NA_CL)
        self._so4 = _SO4_COEFF

    # ---------------------------------------------------- parameters
    def published_params(self) -> dict:
        p = {}
        for i in range(11):
            p[f"mu_c{i+1}"] = _MU_L0_RT[i]
            p[f"lam_c{i+1}"] = _LAMBDA_CO2_NA[i]
            p[f"zeta_c{i+1}"] = _ZETA_CO2_NA_CL[i]
        p["so4_coeff"] = _SO4_COEFF
        return p

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            if k not in self._PARAM_KEYS:
                raise KeyError(f"{self.name}: unknown parameter {k!r}")
            if k == "so4_coeff":
                self._so4 = float(v)
            else:
                fam, idx = k.split("_c")
                i = int(idx) - 1
                {"mu": self._mu, "lam": self._lam,
                 "zeta": self._zeta}[fam][i] = float(v)

    def free_param_spec(self) -> list:
        # Only the CO2-ion interaction coefficients are declared
        # refittable (the assignment's lambda/zeta axis); mu_l0/RT is
        # the pure-water anchor and stays fixed.  Brackets: published
        # value +/- 2x a per-coefficient scale chosen as
        # max(|published|, typical magnitude of the nonzero entries in
        # the same slot of the 2003 Table 2 column).
        spec = []
        scales_lam = {0: 0.5, 1: 1e-3, 2: 100.0, 7: 0.05, 8: 0.05,
                      10: 1e-4}
        scales_zeta = {0: 1e-3, 1: 2e-5, 7: 5e-3, 8: 1e-2}
        for i, s in scales_lam.items():
            v = _LAMBDA_CO2_NA[i]
            w = 2.0 * max(abs(v), s)
            spec.append(FreeParam(f"lam_c{i+1}", v, v - w, v + w,
                                  note="lambda_CO2-Na, DS2003 Table 2"))
        for i, s in scales_zeta.items():
            v = _ZETA_CO2_NA_CL[i]
            w = 2.0 * max(abs(v), s)
            spec.append(FreeParam(f"zeta_c{i+1}", v, v - w, v + w,
                                  note="zeta_CO2-Na-Cl, DS2003 Table 2"))
        spec.append(FreeParam("so4_coeff", _SO4_COEFF, -0.2, 0.3,
                              note="+0.07 mSO4 term, Duan 2006 eq. (9)"))
        return spec

    # ---------------------------------------------------- properties
    def _check_range(self, T_K: float, P_bar: float) -> None:
        if not (273.0 <= T_K <= 533.0):
            raise Unsupported(
                f"{self.name}: T={T_K} K outside 273-533 K validity")
        if not (0.0 < P_bar <= 2000.0):
            raise Unsupported(
                f"{self.name}: P={P_bar} bar outside 0-2000 bar validity")

    def _check_brine(self, mi) -> None:
        """Composition guards: one STRUCTURAL, one POLICY.

        * A negative molality is not a state, it is a caller error.
          The correlation happily evaluates one -- eq. (9) is a
          polynomial in the molalities and returns a larger-than-pure-
          water "solubility" for a negative salt content -- so the
          check has to be explicit.  Rejected in EVERY mode, stress
          included (:mod:`bench.core.scoring`, STRUCTURAL vs POLICY).
        * The ionic-strength ceiling (:data:`MAX_IONIC_STRENGTH`) is a
          POLICY guard in the sense of the scoring harness: the
          correlation computes perfectly well above it, so
          ``--stress`` bypasses the guard and the out-of-domain
          prediction is scored, exactly as for e-PR-CPA's
          ``MS_MAX_GAS`` cap.  It matters: extrapolated far enough the
          predicted \\ce{CO2} molality passes through a minimum and
          then RISES with salinity -- salting-IN, which no measurement
          supports (module docstring for the measured turning points,
          6.9-18.6 mol/kg \\ce{NaCl} depending on T and P).  Scoring
          that region and calling the result the model's accuracy
          would misreport the model.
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
                f"Duan & Sun (2003) (score with --stress to evaluate "
                f"out of domain)")

    def solubility(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        if gas != "co2":
            raise Unsupported(f"{self.name} is a CO2-only correlation")
        self._check_range(T_K, P_bar)
        self._check_brine(mi)
        mNa, mCl, mK, mCa, mMg, mSO4 = (float(m) for m in mi)
        # y_CO2 = (P - P_H2O)/P, Duan & Sun (2003) eq. (2) convention
        p_w = psat_h2o_duan2003(T_K)
        y_co2 = (P_bar - p_w) / P_bar
        if y_co2 <= 0.0:
            raise Unsupported(
                f"{self.name}: P={P_bar} bar below water psat at T={T_K} K")
        phi = phi_co2_duan2006(T_K, P_bar)
        mu = _par(T_K, P_bar, self._mu)
        lam = _par(T_K, P_bar, self._lam)
        zeta = _par(T_K, P_bar, self._zeta)
        # Duan et al. (2006) eq. (9)
        ln_m = (math.log(y_co2 * phi * P_bar) - mu
                - 2.0 * lam * (mNa + mK + 2.0 * mCa + 2.0 * mMg)
                - zeta * mCl * (mNa + mK + mCa + mMg)
                + self._so4 * mSO4)
        # cost instrumentation: closed-form evaluation -- no outer loop,
        # no nested solve, no Helmholtz/fugacity kernel (phi_CO2 is the
        # non-iterative Duan 2006 correlation).
        self.last_stats = {"outer_iters": 0, "inner_iters": 0,
                           "helmholtz_evals": 0}
        return math.exp(ln_m)

    def y_h2o(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        """Model's own gas-phase water content: y_H2O = psat(T)/P
        (the approximation underlying eq. (2) of Duan & Sun 2003)."""
        if gas != "co2":
            raise Unsupported(f"{self.name} is a CO2-only correlation")
        self._check_range(T_K, P_bar)
        # Same domain guards as solubility even though this particular
        # expression carries no salinity: the validity envelope belongs
        # to the entrant, and a model that declines a brine for
        # solubility must not answer for the same brine's water content.
        self._check_brine(mi)
        return min(psat_h2o_duan2003(T_K) / P_bar, 1.0)
