"""Soreide-Whitson (1992) Peng-Robinson gas-brine model, three kij variants.

Model
-----
Symmetric phi-phi flash on the (water + gas) binary with the
Peng-Robinson EoS (PR-78: Soreide & Whitson cite Robinson & Peng
1978; for every gas here omega < 0.49, where the PR-78 and PR-76
m(omega) branches coincide) and the two Soreide-Whitson (SW)
modifications of SW 1992:

* a salinity-dependent alpha function for the WATER/BRINE component
  only -- their eq. (9), fitted to water and NaCl-brine VAPOUR
  PRESSURES (Schmidt 1979; Haas 1976, 0-5 molal):
      sqrt(alpha_w) = 1 + 0.4530 [1 - Tr (1 - 0.0103 Csw^1.1)]
                        + 0.0034 (Tr^-3 - 1),   Tr = T/Tc_water
  Tr is the PURE-WATER reduced temperature and Csw the NaCl molality.
  The gas keeps the standard PR alpha.
* two different binary interaction parameters in the classical
  (van der Waals one-fluid) mixing rule for the mixture a -- their
  eqs. (10a)/(10b) -- kij_AQ used for the aqueous-phase fugacities
  and kij_NA for the gas-rich phase.  NaCl enters only through the
  molality Csw: the salt is not a component of the EoS.
* NO volume translation and no modification of b anywhere in the
  paper; the liquid volume is the raw PR cubic root (see DENSITY).

The dissolved-gas mole fraction produced by the flash is on the
salt-free basis (Liu et al. 2022 eq. 12; Chabab et al. 2019 Table 2
convention); it is converted to molality for the benchmark interface.

STRESS MODE (benchmark harness convention, bench/core/scoring.py):
this model defines the harness-settable ``stress`` flag but has no
POLICY validity guard that consults it -- every Unsupported raised
here is STRUCTURAL (missing salt or gas parameterization: only NaCl
brines, and only the gases each kij variant carries), so stress mode
changes nothing for Soreide-Whitson.

DENSITY (rho_brine): the PR EoS yields a liquid molar volume for the
SW pseudo-water component (brine-dependent alpha, eq. 9), so a brine
density is computable, but Soreide & Whitson 1992 never mention
density -- the string "densit" occurs exactly once in the whole
paper, inside the title of a cited reference (Ludecke & Prausnitz
1985, "density-dependent mixing rules"), the paper applies no volume
translation, and the brine alpha was fitted to vapour pressure only
(their "Vapor pressure" subsection).  The later kij papers (Chabab
2019, Liu 2022) do not validate density either.  Hence
``rho_validated_by_authors = False``; the benchmark labels the
capability "model-capable, never author-validated".  No volume
translation is applied, and untranslated PR is ~15-20% light for
liquid water near ambient conditions (v_PR ~ 21-22 cm3/mol vs 18.07
at 298 K/1 bar) -- documented, deliberately not fudged: the benchmark
scores what the EoS actually predicts.

Variants (kij_AQ / kij_NA provenance)
-------------------------------------
* ``original``  -- Soreide & Whitson (1992), FPE 77:217-240, read from
  the primary source (2026-09 audit; the model had previously been
  reconstructed second-hand and two coefficient blocks were wrong --
  see LITERATURE DEFECTS / AUDIT below).  Aqueous kij: eq. (11)/(12) +
  Table 2 for the hydrocarbons (C1, C2, C3, n-C4; "may also be
  extrapolated ... for pentane and heavier"), eq. (13) for N2, eq. (14)
  for CO2, eq. (15) for H2S.  Non-aqueous kij: Table 5 (constant per
  gas), eq. (17) for H2S.  Critical constants: their Table 3.
  Gases wired up here = the intersection with the benchmark gas
  vocabulary: CO2, CH4, C2H6, C3H8, N2.  H2 and O2 have no SW
  parameterization and raise Unsupported; H2S and n-C4 are carried by
  the paper but are not benchmark gases.
* ``msw``       -- modified SW of Chabab et al. (2019): their eq. 5
  (kij_NA linear in T) and eq. 6 + Table 3 (kij_AQ(T, ms)); CO2 only.
* ``liu2022``   -- improved aqueous kij of Liu et al. (2022),
  Geothermics 105:102544, eq. 9 + Table 2, kij_NA = 0.1896; CO2 only.

AUDIT AGAINST THE PRIMARY SOURCE (2026-09).  Reading SW 1992 itself
changed three things in the ``original`` variant, all documented at
their definitions below:

1. eq. (12) salinity coefficients.  The second-hand reconstruction
   used the Whitson & Brule / neqsim triple (0.017407, 0.033516,
   0.011478).  SW 1992 Table 2 prints alpha0 = 4.7863e-13 w^4 (~0),
   alpha1 = 1.4380e-2, alpha2 = 2.1547e-3.  The printed set is also
   the better one against data: on the 308 CH4/NaCl solubility rows
   of the benchmark it gives AAD 7.97 % (bias +4.5 %) against 9.22 %
   (bias -8.5 %) for the neqsim triple.  Printed set adopted.
2. critical constants.  The correlations were regressed with the
   paper's own Table 3, not with modern reference-EoS values; the
   difference is large where eq. (11) reads w^-0.1 (CH4 AAD
   9.88 % -> 7.97 %, N2 5.33 % -> 3.84 %).  Table 3 adopted for this
   variant.
3. gas coverage.  Ethane and propane have published coefficients
   (eq. 12 is generic in the hydrocarbon's w and Tri; Table 5 gives
   kij_NA = 0.4920 and 0.5525) and are now wired up.

LITERATURE DEFECT in SW 1992 itself: eq. (13)'s leading salinity
coefficient is printed as 0.25587 and must be 0.025587 -- see the
comment on ``sw_n2_s1``; arbitrated against the paper's own Fig. 6.

KNOWN LITERATURE DEFECT (documented by the regression tests): the
printed Liu et al. (2022) Table 2 coefficients do NOT reproduce the
'cal' columns of their own appendix Tables A1-A10 (AAD vs their
experimental column is ~17.5 % instead of the claimed 3.77 %).  The
functional form of eq. 9 is correct: refitting its 10 coefficients to
their calculated values reproduces their appendix nearly point-by-
point.  The reverse-engineered coefficient set is shipped as
``LIU2022_COEFS_AS_COMPUTED`` (used by the ``liu2022_ascomputed``
variant); the published set stays the default of ``liu2022``.

References
----------
* Soreide, I., Whitson, C.H., 1992. Fluid Phase Equilib. 77:217-240.
* Chabab, S. et al., 2019. Int. J. Greenh. Gas Control 91:102825.
* Liu, Z. et al., 2022. Geothermics 105:102544.
* Whitson, C.H., Brule, M.R., 2000. Phase Behavior, SPE Monograph 20
  (secondary presentation of the SW aqueous kij correlations,
  reproduced at manual.whitson.com/methods/water-bot and in
  equinor/neqsim EosMixingRuleHandler.java; its eq.-12 salinity
  coefficients differ from the 1992 print -- see the audit note).
"""
from __future__ import annotations

import math

from bench.core.base import BrineGasModel, FreeParam, NotAvailable, Unsupported
from bench.core.conventions import M_W

# ------------------------------------------------------------------ constants
R = 8.314                # J/mol/K ("constant value of 8.314", Liu 2022 sec. 2.1)
OMEGA_A = 0.457235529    # PR a-coefficient, Chabab 2019 eq. A-2 / eq. 16
OMEGA_B = 0.0777960739   # PR b-coefficient, Chabab 2019 eq. A-4 / eq. 17
SQRT2 = math.sqrt(2.0)

# Overflow guards on the _flash successive-substitution map.  They bound
# the iterate; they are NOT physics and an iterate sitting on one of them
# is a convergence failure, never an answer (see _flash).
_X_LO, _X_HI = 1e-14, 0.5      # dissolved-gas mole fraction, aqueous side
_Y_LO, _Y_HI = 1e-14, 0.95     # water mole fraction, gas-rich side

M_NACL = 0.05844277      # kg/mol NaCl (IUPAC 2021 standard atomic
#   weights, Na 22.98977 + Cl 35.453); used only for the rho_brine
#   mass bookkeeping (salt mass rides in the aqueous phase; salt is
#   not an EoS component and contributes no volume -- see rho_brine)

# ------------------------------------------------------ critical constants
# TWO SETS, and which one a variant uses is part of its provenance.
#
# * ``original`` uses Soreide & Whitson 1992 TABLE 3 ("Physical properties
#   of components"), the constants their eqs. (9), (11), (12), (13) and
#   (14) were regressed WITH.  This matters: eq. (11)/(12) read the
#   acentric factor directly (A0 = 1.1120 - 1.7369 w^-0.1 is very
#   sensitive to w for the light gases), and Tri is formed with the
#   Table 3 Tc.  Scoring the correlation with modern reference-EoS
#   constants is an off-by-a-parameterization error, not an upgrade.
# * the kij-refit variants (m-SW of Chabab 2019, Liu 2022) keep the modern
#   values their own papers use; the m-SW reproduction test (Chabab
#   Table 2 to <0.2 %) pins them.
TC_H2O, PC_H2O = 647.096, 220.64e5    # IAPWS-95 (Wagner & Pruss 2002);
#   only Tc,Pc of water enter (b_w and alpha_w); validated by reproducing
#   Chabab 2019 Table 2 m-SW calculations to <0.2 % (test file).
TC_CO2, PC_CO2, OM_CO2 = 304.13, 73.773e5, 0.22394  # Chabab 2019 App. A
TC_CH4, PC_CH4, OM_CH4 = 190.564, 45.992e5, 0.01142  # NIST WebBook (Setzmann
#   & Wagner 1991 reference EoS values)
TC_N2, PC_N2, OM_N2 = 126.192, 33.958e5, 0.0372      # Span et al. 2000
#   reference EoS values (NIST WebBook)

_GAS_CONST = {
    "co2": (TC_CO2, PC_CO2, OM_CO2),
    "ch4": (TC_CH4, PC_CH4, OM_CH4),
    "n2": (TC_N2, PC_N2, OM_N2),
}

#: Soreide & Whitson 1992 Table 3, verbatim (Tc [K], Pc [Pa], omega).
H2O_SW1992 = (647.3, 221.2e5)
GAS_CONST_SW1992 = {
    "co2": (304.2, 73.8e5, 0.2273),
    "ch4": (190.6, 46.0e5, 0.0108),
    "c2h6": (305.4, 48.8e5, 0.0998),
    "c3h8": (369.8, 42.5e5, 0.1517),
    "n2": (126.1, 34.0e5, 0.0403),
}
#   Table 3 also lists H2S (373.2 K, 89.4 bar, 0.1081), i-C4, n-C4,
#   i-C5, n-C5 and n-C6; SW 1992 carries kij correlations for H2S
#   (eqs. 15 + 17) and for n-C4, but neither gas is in the benchmark
#   interface vocabulary (bench.core.base.GASES), so neither is wired up.

#: gases whose aqueous kij follows the generic hydrocarbon correlation,
#: SW 1992 eqs. (11)/(12) + Table 2 (developed for C1, C2, C3 and n-C4;
#: the paper states it "may also be extrapolated ... for pentane and
#: heavier components").
_SW_HYDROCARBONS = ("ch4", "c2h6", "c3h8")

# Liu et al. 2022 Table 2 (coefficients a..j of their eq. 9), as printed.
LIU2022_COEFS_PUBLISHED = {
    "liu_a": -3.949, "liu_b": 7.886, "liu_c": -0.3949,
    "liu_d": -0.3082, "liu_e": -0.003317, "liu_f": 0.02271,
    "liu_g": 6.596, "liu_h": -3.489, "liu_i": 1.114, "liu_j": -0.06896,
}

# Reverse-engineered eq.-9 coefficients: least-squares fit of the eq. 9
# functional form (through the full flash) to the 206 'cal' values of
# Liu et al. 2022 Tables A1-A10.  Reproduces their appendix with
# AAD(cal) ~1.6 % and their experimental AAD at 3.98 % (claimed 3.77 %),
# whereas the printed Table 2 set gives ~17.5 % (see module docstring).
LIU2022_COEFS_AS_COMPUTED = {
    "liu_a": -2.8573473, "liu_b": 6.3293053, "liu_c": -0.34160434,
    "liu_d": -0.28335336, "liu_e": -0.0025718601, "liu_f": 0.020490231,
    "liu_g": 5.2902404, "liu_h": -2.9811106, "liu_i": 1.0899517,
    "liu_j": -0.073218006,
}

# Chabab et al. 2019 Table 3 (coefficients of their eq. 6, kij_AQ) and
# eq. 5 (kij_NA linear in T).
MSW_PARAMS = {
    "msw_a": 0.43575155, "msw_b": -5.766906744e-2, "msw_c": 8.26464849e-3,
    "msw_d": 1.29539193e-3, "msw_e": -1.6698848e-3, "msw_f": -0.47866096,
    "msw_kna_slope": 0.68208385571e-3,      # eq. 5
    "msw_kna_intercept": -2.066623464504e-2,  # eq. 5
}

# Original SW 1992 parameter set (aqueous correlations + NA constants).
# EVERY value below is now read off the primary source, Soreide & Whitson
# 1992, FPE 77:217-240; the equation/table number is given per block.
ORIGINAL_PARAMS = {
    # CO2 aqueous kij -- their eq. (14), verbatim (also reprinted as
    # Liu et al. 2022 eq. 6, which agrees digit for digit)
    "sw_co2_a1": -0.31092, "sw_co2_s1": 0.15587, "sw_co2_e1": 0.7505,
    "sw_co2_a2": 0.23580, "sw_co2_s2": 0.17837, "sw_co2_e2": 0.979,
    "sw_co2_a3": -21.2566, "sw_co2_b3": -6.7222,
    # hydrocarbon aqueous kij -- their eqs. (11)/(12) + TABLE 2, verbatim.
    # alpha0 is printed as 4.7863e-13 * w^4, i.e. a term that is ~1e-20
    # for every hydrocarbon in the paper: eq. (12)'s A0 group carries no
    # salinity dependence at all.  We ship the printed expression rather
    # than a hard zero so the print is auditable.
    "sw_hc_alpha0_c": 4.7863e-13,                   # alpha0 = c * w^4
    "sw_hc_alpha1": 1.4380e-2, "sw_hc_alpha2": 2.1547e-3,
    "sw_hc_A0_c0": 1.1120, "sw_hc_A0_c1": -1.7369,  # A0 = c0 + c1 w^-0.1
    "sw_hc_A1_c0": 1.1001, "sw_hc_A1_c1": 0.8360,   # A1 = c0 + c1 w
    "sw_hc_A2_c0": -0.15742, "sw_hc_A2_c1": -1.0988,  # A2 = c0 + c1 w
    # N2 aqueous kij -- their eq. (13).  PRINTED DEFECT: eq. (13) reads
    # -1.70235(1 + 0.25587 csw^0.75) + 0.44338(1 + 0.08126 csw^0.75) Tri.
    # The leading salinity coefficient must be 0.025587, not 0.25587: as
    # printed, the 4 m curve lands at kij = -1.62 at 25 C and -1.21 at
    # 125 C, whereas the paper's OWN Fig. 6 plots it at -0.55 and -0.10
    # on an axis that only runs down to -0.7.  With 0.025587 the same two
    # points come out at -0.536 and -0.104, i.e. the figure is reproduced
    # to line width at every salinity and temperature (digitized check).
    # A dropped zero; the value below is the one the paper's figure and
    # the Whitson & Brule / neqsim lineage both carry.
    "sw_n2_a1": -1.70235, "sw_n2_s1": 0.025587,
    "sw_n2_a2": 0.44338, "sw_n2_s2": 0.08126, "sw_n2_e": 0.75,
    # non-aqueous-phase kij -- their TABLE 5, verbatim (C1 0.4850,
    # C2 0.4920, C3 0.5525, n-C4 0.5091, N2 0.4778, CO2 0.1896; H2S by
    # their eq. 17).  Constant in T and salinity by construction: "it is
    # recommended that the effect of salinity be modeled using the
    # water/brine alpha(csw)-term (eqn. (9)) ... and a non-aqueous phase
    # BIP value, kij_NA, independent of salinity" (p. 229).
    "kna_co2": 0.1896, "kna_ch4": 0.4850, "kna_c2h6": 0.4920,
    "kna_c3h8": 0.5525, "kna_n2": 0.4778,
}


# --------------------------------------------------------- refit brackets
#: Coefficients that appear as an EXPONENT of the molality, csw**e
#: (SW 1992 eqs. 13-14).  Their brackets are floored at a small
#: positive number rather than at ``published - 2|published|``: the
#: database contains salt-free rows, and ``0.0 ** e`` with e <= 0 is
#: singular (Python raises ZeroDivisionError at e < 0 and returns 1
#: at e = 0, i.e. a salinity term that does not vanish in pure water).
#: A nonpositive salinity exponent is not a candidate parameter set,
#: it is a hole in the correlation, so the optimizer is kept out of it
#: by the bracket rather than by a penalty wall.
_SW_EXPONENTS = frozenset(("sw_co2_e1", "sw_co2_e2", "sw_n2_e"))
_EXPONENT_LO = 0.05


def _wide_bracket(v, name=""):
    """Generous symmetric bracket around a published coefficient.

    Half-width ``2 * |v|`` -- the convention the Liu-2022 block has
    used since the refit axis was built -- with two guards:

    * a floor of ``1e-6`` on the half-width, so a published value of
      exactly zero (or, here, the ~1e-20 eq.-12 ``alpha0`` group)
      still yields a nondegenerate bracket instead of tripping the
      driver's degenerate-bracket check;
    * molality exponents are kept strictly positive (:data:`_SW_EXPONENTS`).
    """
    hw = max(2.0 * abs(float(v)), 1e-6)
    lo, hi = v - hw, v + hw
    if name in _SW_EXPONENTS:
        lo = max(lo, _EXPONENT_LO)
        hi = max(hi, lo + 1e-6)
    return lo, hi


# ------------------------------------------------------------------ PR pieces
def _alpha_soave_pr(T, Tc, om):
    """Standard PR alpha (Chabab 2019 eq. A-3; their eq. 18 prints the
    same expression with a misplaced parenthesis -- typo noted)."""
    m = 0.37464 + 1.54226 * om - 0.26992 * om * om
    s = 1.0 + m * (1.0 - math.sqrt(T / Tc))
    return s * s


def _alpha_water_sw(T, csw, tc_w=TC_H2O):
    """SW brine alpha -- Soreide & Whitson 1992 eq. (9), verbatim:

        alpha^(1/2) = 1 + 0.4530 [1 - Tr (1 - 0.0103 csw^1.1)]
                        + 0.0034 (Tr^-3 - 1)

    with Tr the PURE-WATER reduced temperature (their wording: "a
    function of pure water reduced temperature, Tr, and salinity, csw")
    and csw the NaCl molality.  Reprinted as Chabab 2019 eq. 19 /
    Liu 2022 eq. 5, both identical to the 1992 print.
    """
    tr = T / tc_w
    s = (1.0 + 0.4530 * (1.0 - tr * (1.0 - 0.0103 * csw ** 1.1))
         + 0.0034 * (tr ** -3 - 1.0))
    return s * s


def _cubic_real_roots(c2, c1, c0):
    """Real roots of z^3 + c2 z^2 + c1 z + c0 = 0 (Cardano)."""
    p = c1 - c2 * c2 / 3.0
    q = 2.0 * c2 ** 3 / 27.0 - c2 * c1 / 3.0 + c0
    disc = (q / 2.0) ** 2 + (p / 3.0) ** 3
    off = -c2 / 3.0
    if disc > 0.0:
        s = math.sqrt(disc)
        u = math.copysign(abs(-q / 2.0 + s) ** (1.0 / 3.0), -q / 2.0 + s)
        v = math.copysign(abs(-q / 2.0 - s) ** (1.0 / 3.0), -q / 2.0 - s)
        return [off + u + v]
    if p == 0.0:
        return [off]
    m = 2.0 * math.sqrt(-p / 3.0)
    theta = math.acos(max(-1.0, min(1.0, 3.0 * q / (p * m)))) / 3.0
    return [off + m * math.cos(theta - 2.0 * math.pi * k / 3.0)
            for k in range(3)]


class _PRBinary:
    """PR fugacity coefficients for the (water, gas) pair with one kij."""

    def __init__(self, T, P, csw, gas, gc=None, h2o=None):
        Tc_g, Pc_g, om_g = (gc or _GAS_CONST)[gas]
        tc_w, pc_w = h2o or (TC_H2O, PC_H2O)
        self.T, self.P = T, P
        a_w = OMEGA_A * (R * tc_w) ** 2 / pc_w * _alpha_water_sw(T, csw, tc_w)
        a_g = OMEGA_A * (R * Tc_g) ** 2 / Pc_g * _alpha_soave_pr(T, Tc_g, om_g)
        self.a = (a_w, a_g)
        self.b = (OMEGA_B * R * tc_w / pc_w, OMEGA_B * R * Tc_g / Pc_g)
        self.sqag = math.sqrt(a_w * a_g)

    def lnphi(self, z, kij):
        """ln(phi) 2-vector for composition z=(z_w, z_g); min-Gibbs root."""
        a, b = self.a, self.b
        a01 = self.sqag * (1.0 - kij)
        am = z[0] * z[0] * a[0] + 2.0 * z[0] * z[1] * a01 + z[1] * z[1] * a[1]
        bm = z[0] * b[0] + z[1] * b[1]
        rt = R * self.T
        A = am * self.P / (rt * rt)
        B = bm * self.P / rt
        roots = _cubic_real_roots(-(1.0 - B), A - 3.0 * B * B - 2.0 * B,
                                  -(A * B - B * B - B ** 3))
        zs = [r for r in roots if r > B]
        if not zs:                      # pathological; keep the largest root
            zs = [max(roots)]
        sa = (2.0 * (z[0] * a[0] + z[1] * a01) / am,
              2.0 * (z[0] * a01 + z[1] * a[1]) / am)

        def one(Z):
            lt = math.log((Z + (1.0 + SQRT2) * B) / (Z + (1.0 - SQRT2) * B))
            f = A / (2.0 * SQRT2 * B) * lt
            return [b[i] / bm * (Z - 1.0) - math.log(Z - B)
                    - f * (sa[i] - b[i] / bm) for i in range(2)]

        best, gbest = None, None
        for Z in zs:
            lp = one(Z)
            g = z[0] * lp[0] + z[1] * lp[1]
            if gbest is None or g < gbest:
                gbest, best = g, lp
        return best


# ------------------------------------------------------------------ the model
class SoreideWhitson(BrineGasModel):
    """Soreide-Whitson PR EoS with variant-selectable kij correlations."""

    name = "soreide_whitson"
    engine = "python"
    references = [
        "Soreide & Whitson 1992, Fluid Phase Equilib. 77:217-240",
        "Chabab et al. 2019, Int. J. Greenh. Gas Control 91:102825 "
        "(Appendix A framework; m-SW eqs. 5-6 + Table 3)",
        "Liu et al. 2022, Geothermics 105:102544 (eq. 9 + Table 2)",
        "Whitson & Brule 2000, Phase Behavior, SPE Monograph 20 "
        "(SW hydrocarbon/N2 aqueous kij; via manual.whitson.com and "
        "equinor/neqsim cross-check)",
    ]

    _VARIANTS = ("original", "msw", "liu2022", "liu2022_ascomputed")

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): dict set
    #: after every successful solubility()/y_h2o() flash, or None.
    last_stats = None

    #: stress-mode flag (bench/core/scoring.py convention).  Present
    #: for harness-convention completeness only: Soreide-Whitson has
    #: no POLICY validity guard; all its Unsupported raises are
    #: STRUCTURAL (missing salt/gas parameterization) and stay in
    #: force under stress (STRESS MODE note in the module docstring).
    stress = False

    #: no source paper validates density (DENSITY note in the module
    #: docstring); the benchmark labels rho_brine "model-capable,
    #: never author-validated".
    rho_validated_by_authors = False

    def __init__(self, variant="original"):
        if variant not in self._VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self._p = dict(self.published_params())
        # critical constants: the 1992 correlations get the 1992 Table 3
        # set they were regressed with; the kij-refit variants keep the
        # modern set their own papers use (see the constants block).
        if variant == "original":
            self._gc, self._h2o = GAS_CONST_SW1992, H2O_SW1992
        else:
            self._gc, self._h2o = _GAS_CONST, (TC_H2O, PC_H2O)

    # ------------------------------------------------------------ parameters
    def published_params(self):
        if self.variant == "original":
            return dict(ORIGINAL_PARAMS)
        if self.variant == "msw":
            return dict(MSW_PARAMS)
        if self.variant == "liu2022":
            return {**LIU2022_COEFS_PUBLISHED, "kna_co2": 0.1896}
        # liu2022_ascomputed: our reconstruction (see module docstring) --
        # "published" here means the shipped default of this variant.
        return {**LIU2022_COEFS_AS_COMPUTED, "kna_co2": 0.1896}

    def set_params(self, params):
        unknown = set(params) - set(self._p)
        if unknown:
            raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
        self._p.update(params)

    def free_param_spec(self):
        """Adjustable coefficients of THIS variant's kij correlations.

        Every variant's aqueous-kij coefficients are adjustable
        numbers in the same sense: they were regressed by their
        authors against solubility data and carry no structural
        constraint.  Until 2026-09-14 only the Liu-2022 variants
        declared a free set, which left the 1992 original and the
        Chabab m-SW out of the re-optimization table for a
        mechanical reason rather than a scientific one -- and the
        published-only reading of those two rows ("the parameter set
        IS the variant") is an argument about how to LABEL the refit,
        not a reason to be unable to compute it.  All four variants
        now declare one.

        A variant exposes only the coefficients it actually uses, so
        the free set is never padded with dead parameters: ``msw``
        and the two ``liu2022`` variants are \\ce{CO2}-only, while
        ``original`` also carries the hydrocarbon (eq. 12) and
        \\ce{N2} (eq. 13) correlations and the Table-5 gas-rich-phase
        constants for all five of its gases.

        Brackets follow the convention already used for the Liu-2022
        coefficients: a half-width of ``2 * |published|`` around the
        published value (:func:`_wide_bracket`), floored so a
        published value at or near zero still gets a live bracket.
        The gas-rich-phase kij constants keep the fixed [-0.2, 0.6]
        bracket the Liu-2022 entry has always used -- a kij range, not
        a multiple of a particular number.
        """
        spec = []
        if self.variant in ("liu2022", "liu2022_ascomputed"):
            for k, v in self.published_params().items():
                if not k.startswith("liu_"):
                    continue
                lo, hi = _wide_bracket(v, k)
                spec.append(FreeParam(k, v, lo, hi,
                                      note="Liu 2022 eq. 9 coefficient"))
            spec.append(FreeParam("kna_co2", self._p.get("kna_co2", 0.1896),
                                  -0.2, 0.6,
                                  note="gas-rich-phase kij (SW 1992 value)"))
            return spec

        if self.variant == "msw":
            notes = {
                "msw_a": "Chabab 2019 eq. 6 / Table 3 coefficient",
                "msw_b": "Chabab 2019 eq. 6 / Table 3 coefficient",
                "msw_c": "Chabab 2019 eq. 6 / Table 3 coefficient",
                "msw_d": "Chabab 2019 eq. 6 / Table 3 coefficient",
                "msw_e": "Chabab 2019 eq. 6 / Table 3 coefficient",
                "msw_f": "Chabab 2019 eq. 6 / Table 3 coefficient",
                "msw_kna_slope": "Chabab 2019 eq. 5 kij_NA(T) slope",
                "msw_kna_intercept": "Chabab 2019 eq. 5 kij_NA(T) "
                                     "intercept",
            }
            for k in MSW_PARAMS:
                v = float(self._p[k])
                lo, hi = _wide_bracket(v, k)
                spec.append(FreeParam(k, v, lo, hi, note=notes[k]))
            return spec

        # ---------------------------------------------- original SW 1992
        notes = {
            "sw_co2_a1": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_s1": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_e1": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_a2": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_s2": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_e2": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_a3": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_co2_b3": "SW 1992 eq. (14) CO2 aqueous kij",
            "sw_hc_alpha0_c": "SW 1992 eq. (12) / Table 2 (hydrocarbons)",
            "sw_hc_alpha1": "SW 1992 eq. (12) / Table 2 (hydrocarbons)",
            "sw_hc_alpha2": "SW 1992 eq. (12) / Table 2 (hydrocarbons)",
            "sw_hc_A0_c0": "SW 1992 eq. (11) A0(omega)",
            "sw_hc_A0_c1": "SW 1992 eq. (11) A0(omega)",
            "sw_hc_A1_c0": "SW 1992 eq. (11) A1(omega)",
            "sw_hc_A1_c1": "SW 1992 eq. (11) A1(omega)",
            "sw_hc_A2_c0": "SW 1992 eq. (11) A2(omega)",
            "sw_hc_A2_c1": "SW 1992 eq. (11) A2(omega)",
            "sw_n2_a1": "SW 1992 eq. (13) N2 aqueous kij",
            "sw_n2_s1": "SW 1992 eq. (13) N2 aqueous kij "
                        "(printed-defect correction 0.025587)",
            "sw_n2_a2": "SW 1992 eq. (13) N2 aqueous kij",
            "sw_n2_s2": "SW 1992 eq. (13) N2 aqueous kij",
            "sw_n2_e": "SW 1992 eq. (13) N2 aqueous kij",
        }
        for k, n in notes.items():
            v = float(self._p[k])
            lo, hi = _wide_bracket(v, k)
            spec.append(FreeParam(k, v, lo, hi, note=n))
        for gas in ("co2", "ch4", "c2h6", "c3h8", "n2"):
            k = f"kna_{gas}"
            spec.append(FreeParam(k, float(self._p[k]), -0.2, 0.8,
                                  note=f"SW 1992 Table 5 gas-rich-phase "
                                       f"kij ({gas})"))
        return spec

    # ------------------------------------------------------------ kij logic
    def _csw(self, mi):
        mi = list(mi)
        if len(mi) != 6:
            raise Unsupported("mi must be the 6-ion vector")
        na, cl, k, ca, mg, so4 = mi
        if any(abs(v) > 1e-12 for v in (k, ca, mg, so4)):
            raise Unsupported("Soreide-Whitson is parameterized for NaCl only")
        if abs(na - cl) > 1e-8 * max(1.0, abs(na), abs(cl)):
            raise Unsupported("mi must be charge-balanced NaCl (Na == Cl)")
        if na < 0.0:
            raise Unsupported("negative molality")
        return na

    def _kij_aq(self, gas, T, csw):
        p = self._p
        if self.variant in ("liu2022", "liu2022_ascomputed"):
            if gas != "co2":
                raise Unsupported("Liu 2022 kij correlation is CO2-only")
            trc = T / TC_CO2
            # Liu 2022 eq. 9; the printed Csw^2 (d/Csw + e + f Trc) group
            # is expanded to d*Csw + e*Csw^2 + f*Trc*Csw^2 (removes the
            # 0/0 at csw=0; identical algebra for csw>0)
            return (trc * (p["liu_a"] + p["liu_b"] * trc
                           + p["liu_c"] * trc * csw)
                    + p["liu_d"] * csw + p["liu_e"] * csw * csw
                    + p["liu_f"] * trc * csw * csw
                    + p["liu_g"]
                    + p["liu_h"] * math.exp(p["liu_i"] * trc
                                            + p["liu_j"] * csw))
        if self.variant == "msw":
            if gas != "co2":
                raise Unsupported("Chabab 2019 m-SW is CO2-only")
            trc = T / TC_CO2
            # Chabab 2019 eq. 6 with Table 3 coefficients
            return (trc * (p["msw_a"] + p["msw_b"] * trc
                           + p["msw_c"] * trc * csw)
                    + csw * csw * (p["msw_d"] + p["msw_e"] * trc)
                    + p["msw_f"])
        # original SW 1992 -- correlations read from the primary source
        if gas == "co2":
            trc = T / self._gc["co2"][0]        # eq. (14)
            return (p["sw_co2_a1"] * (1.0 + p["sw_co2_s1"]
                                      * csw ** p["sw_co2_e1"])
                    + p["sw_co2_a2"] * (1.0 + p["sw_co2_s2"]
                                        * csw ** p["sw_co2_e2"]) * trc
                    + p["sw_co2_a3"] * math.exp(p["sw_co2_b3"] * trc - csw))
        if gas in _SW_HYDROCARBONS:
            # eqs. (11)/(12) with Table 2.  Generic in the hydrocarbon's
            # own acentric factor and reduced temperature: the paper
            # develops it "for methane, ethane, propane and n-butane in
            # 0 to 5 molal NaCl brine".
            Tc_i, _, om = self._gc[gas]
            tri = T / Tc_i
            a0 = p["sw_hc_alpha0_c"] * om ** 4
            A0 = p["sw_hc_A0_c0"] + p["sw_hc_A0_c1"] * om ** -0.1
            A1 = p["sw_hc_A1_c0"] + p["sw_hc_A1_c1"] * om
            A2 = p["sw_hc_A2_c0"] + p["sw_hc_A2_c1"] * om
            return (A0 * (1.0 + a0 * csw)
                    + A1 * tri * (1.0 + p["sw_hc_alpha1"] * csw)
                    + A2 * tri * tri * (1.0 + p["sw_hc_alpha2"] * csw))
        if gas == "n2":
            tri = T / self._gc["n2"][0]         # eq. (13)
            return (p["sw_n2_a1"] * (1.0 + p["sw_n2_s1"]
                                     * csw ** p["sw_n2_e"])
                    + p["sw_n2_a2"] * (1.0 + p["sw_n2_s2"]
                                       * csw ** p["sw_n2_e"]) * tri)
        raise Unsupported(f"no original-SW kij correlation for {gas!r}")

    def _kij_na(self, gas, T):
        p = self._p
        if self.variant == "msw":
            if gas != "co2":
                raise Unsupported("Chabab 2019 m-SW is CO2-only")
            return p["msw_kna_slope"] * T + p["msw_kna_intercept"]
        key = f"kna_{gas}"
        if key not in p:
            raise Unsupported(f"no NA-phase kij for {gas!r}")
        return p[key]

    # ------------------------------------------------------------ flash
    def _flash(self, gas, T_K, P_bar, mi):
        if gas not in self._gc:
            raise Unsupported(f"gas {gas!r} not carried by Soreide-Whitson")
        csw = self._csw(mi)
        T, P = float(T_K), float(P_bar) * 1e5
        kaq = self._kij_aq(gas, T, csw)
        kna = self._kij_na(gas, T)
        pr = _PRBinary(T, P, csw, gas, self._gc, self._h2o)
        x_g, y_w = 0.005, 0.05         # dilute-gas / dry-gas initial guess
        for it in range(800):
            lpx = pr.lnphi((1.0 - x_g, x_g), kaq)
            lpy = pr.lnphi((y_w, 1.0 - y_w), kna)
            x_raw = (1.0 - y_w) * math.exp(
                min(50.0, max(-50.0, lpy[1] - lpx[1])))
            y_raw = (1.0 - x_g) * math.exp(
                min(50.0, max(-50.0, lpx[0] - lpy[0])))
            x_new = min(max(x_raw, _X_LO), _X_HI)
            y_new = min(max(y_raw, _Y_LO), _Y_HI)
            # CONVERGENCE MUST BE JUDGED ON THE UNCLAMPED UPDATE.  The
            # clamps above are overflow guards on the substitution map,
            # not part of the physics: once an iterate saturates a bound
            # the clamped value repeats exactly, abs(x_new - x_g) is 0.0,
            # and testing the CLAMPED update declares convergence at an
            # artificial fixed point of the clamp.  That is not a
            # solution -- the gas-side isofugacity residual at such a
            # state can be off by tens of percent, and x_g pinned at
            # _X_HI = 0.5 returns exactly 1/M_W = 55.5 mol/kg as a
            # plausible-looking solubility.  A saturated iterate is a
            # convergence FAILURE and is raised as one below.
            on_bound = not (_X_LO < x_raw < _X_HI
                            and _Y_LO < y_raw < _Y_HI)
            if it > 250:               # damp late-stage limit cycles
                x_new = math.sqrt(x_new * x_g)
                y_new = math.sqrt(y_new * y_w)
            done = (not on_bound
                    and abs(x_new - x_g) < 1e-11 * max(x_g, 1e-30)
                    and abs(y_new - y_w) < 1e-11 * max(y_w, 1e-30))
            x_g, y_w = x_new, y_new
            if done:
                break
        else:
            raise RuntimeError(
                f"SW flash did not converge at T={T_K} K, P={P_bar} bar "
                f"(800 substitutions; last x_g={x_g:.6g}, y_w={y_w:.6g})")
        # ---- cost instrumentation (bench/run_cost_sweep.py) ----------
        # outer_iters:     SSI substitutions of the two-sided
        #                  isofugacity loop above (it counts the pass
        #                  on which convergence was detected).
        # helmholtz_evals: PR fugacity-kernel calls (_PRBinary.lnphi),
        #                  exactly 2 per SSI pass (one per phase); the
        #                  kernel is this model's single hot entry point.
        # inner_iters:     cubic EoS root solves -- exactly one Cardano
        #                  (non-iterative) solve per kernel call, so the
        #                  count equals helmholtz_evals by construction.
        n_ssi = it + 1
        self.last_stats = {"outer_iters": n_ssi,
                           "inner_iters": 2 * n_ssi,
                           "helmholtz_evals": 2 * n_ssi}
        return x_g, y_w

    # ------------------------------------------------------------ interface
    def solubility(self, gas, T_K, P_bar, mi):
        x_g, _ = self._flash(gas, T_K, P_bar, mi)
        # salt-free mole fraction -> molality (Liu 2022 eq. 12 inverted)
        return x_g / (1.0 - x_g) / M_W

    def y_h2o(self, gas, T_K, P_bar, mi):
        _, y_w = self._flash(gas, T_K, P_bar, mi)
        return y_w

    def psat_brine(self, T_K, mi):
        """Pure-water/brine saturation pressure [bar] from the PR EoS
        with the SW brine alpha (the property SW eq. 19 was fitted to)."""
        csw = self._csw(mi)
        T = float(T_K)
        tc_w, pc_w = self._h2o
        if T >= tc_w:
            raise NotAvailable
        a_w = OMEGA_A * (R * tc_w) ** 2 / pc_w * _alpha_water_sw(T, csw, tc_w)
        b_w = OMEGA_B * R * tc_w / pc_w

        def dlnf(P):        # ln f_liq - ln f_vap of pure water at P [Pa]
            rt = R * T
            A = a_w * P / (rt * rt)
            B = b_w * P / rt
            roots = [r for r in _cubic_real_roots(
                -(1.0 - B), A - 3.0 * B * B - 2.0 * B,
                -(A * B - B * B - B ** 3)) if r > B]
            if len(roots) < 2:
                return None
            zl, zv = min(roots), max(roots)

            def lnphi(Z):
                return (Z - 1.0 - math.log(Z - B)
                        - A / (2.0 * SQRT2 * B)
                        * math.log((Z + (1.0 + SQRT2) * B)
                                   / (Z + (1.0 - SQRT2) * B)))
            return lnphi(zl) - lnphi(zv)

        # bracket seed: Antoine estimate for water, log10(P/bar) =
        # 4.6543 - 1435.264/(T - 64.848) (Stull 1947 via NIST WebBook;
        # only used to seed the sign-change scan)
        p_est = 1e5 * 10.0 ** (4.6543 - 1435.264 / (T - 64.848))
        # geometric scan for a sign change of dlnf (dlnf > 0 below Psat)
        grid = [p_est * 10.0 ** (k / 8.0) for k in range(-16, 17)]
        grid = [p for p in grid if p < 0.999 * pc_w]
        lo = flo = None
        hi = None
        for p_try in grid:
            f = dlnf(p_try)
            if f is None:
                continue
            if f > 0.0:
                lo, flo = p_try, f
            elif lo is not None:
                hi = p_try
                break
        if lo is None or hi is None:
            raise NotAvailable
        for _ in range(80):
            mid = math.sqrt(lo * hi)
            fm = dlnf(mid)
            if fm is None or fm > 0.0:
                lo = mid
            else:
                hi = mid
        return math.sqrt(lo * hi) / 1e5

    def rho_brine(self, T_K, P_bar, mi):
        """Gas-free NaCl-brine density [kg/m3] from the PR liquid
        molar volume of the SW pseudo-water component at (T, P), with
        the salinity-dependent water alpha (eq. 19).  No volume
        translation.

        NEVER AUTHOR-VALIDATED: neither SW 1992 nor the kij papers
        report density (``rho_validated_by_authors = False``; DENSITY
        note in the module docstring) -- expect the classic untranslated
        PR liquid-water bias, ~15-20% light near ambient conditions.
        Basis: the EoS phase is 1/M_W mol of pseudo-water per kg water;
        the dissolved salt's mass (ms * M_NaCl) is physically in that
        phase and is included in the mass, but salt is not an EoS
        component and contributes no volume -- both choices documented,
        part of what stress-testing this capability exposes.  The
        liquid root is the smallest cubic root Z > B; below the EoS's
        own saturation pressure only a vapor root exists and a
        RuntimeError is raised (scored 'failed': there is no liquid
        volume to report, and vapor-as-liquid would be a fake value)."""
        csw = self._csw(mi)
        T, P = float(T_K), float(P_bar) * 1e5
        tc_w, pc_w = self._h2o
        if T >= tc_w:
            raise NotAvailable
        a_w = OMEGA_A * (R * tc_w) ** 2 / pc_w * _alpha_water_sw(T, csw, tc_w)
        b_w = OMEGA_B * R * tc_w / pc_w
        rt = R * T
        A = a_w * P / (rt * rt)
        B = b_w * P / rt
        roots = [z for z in _cubic_real_roots(
            -(1.0 - B), A - 3.0 * B * B - 2.0 * B,
            -(A * B - B * B - B ** 3)) if z > B]
        if not roots:
            raise RuntimeError(
                f"no PR volume root at T={T_K} K, P={P_bar} bar")
        z_liq = min(roots)
        v = z_liq * rt / P                    # m3/mol pseudo-water
        # liquid-root sanity: a lone vapor root (P below the EoS psat)
        # is not a liquid volume; fail loudly, never vapor-as-liquid
        if len(roots) == 1 and v > 1e-4:      # > ~100 cm3/mol
            raise RuntimeError(
                f"no PR liquid root at T={T_K} K, P={P_bar} bar "
                f"(below the EoS saturation pressure; lone vapor root "
                f"v={v:.3e} m3/mol)")
        return M_W * (1.0 + csw * M_NACL) / v


class SoreideWhitsonOriginal(SoreideWhitson):
    """Original SW 1992 correlations (CO2, CH4, C2H6, C3H8, N2 + NaCl)."""
    name = "soreide_whitson"

    def __init__(self):
        super().__init__("original")


class SoreideWhitsonMSW(SoreideWhitson):
    """Chabab et al. 2019 m-SW (CO2 + NaCl)."""
    name = "soreide_whitson_msw"

    def __init__(self):
        super().__init__("msw")


class SoreideWhitsonLiu2022(SoreideWhitson):
    """Liu et al. 2022 improved aqueous kij, coefficients as printed."""
    name = "soreide_whitson_liu2022"

    def __init__(self):
        super().__init__("liu2022")


class SoreideWhitsonLiu2022AsComputed(SoreideWhitson):
    """Liu et al. 2022 with our reverse-engineered eq. 9 coefficients
    (reproduces their appendix; see module docstring)."""
    name = "soreide_whitson_liu2022_ascomputed"

    def __init__(self):
        super().__init__("liu2022_ascomputed")
