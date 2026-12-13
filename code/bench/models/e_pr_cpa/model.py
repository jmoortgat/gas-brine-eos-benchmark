"""e-PR-CPA of the Mines ParisTech / CTP group (Chabab et al.).

Implements the electrolyte Peng-Robinson Cubic-Plus-Association EoS of
Chabab et al. 2019 (Int. J. Greenhouse Gas Control 91:102825), Appendix B
Eqs. (22)-(43), with the gas extensions of

- Chabab et al. 2020 (Int. J. Hydrogen Energy 45:32206), Eqs. (9)-(11): H2
- Chabab et al. 2021 (J. Chem. Eng. Data 66:609), Eqs. (1)-(3): O2 and
  Eqs. (6)-(8): CH4.

Residual Helmholtz energy (2019 Eq. 7):

    A_res/RT = A^PR/RT + A^Association/RT + A^MSA/RT + A^Born/RT

* A^PR      : PR-1978 cubic (2019 Eq. 22); a0, b of gases from Tc, Pc
              (2019 Eqs. 16-17), Soave-type alpha (Eq. 18); water's five
              parameters fitted (Table 4); ions use the reference
              temperature 298.15 K instead of Tc in the alpha function
              (Eq. 24) and the Furst-Renon covolume b = NA*pi*sigma^3/6
              (Eq. 25); classical van der Waals one-fluid mixing rules
              (Eqs. 26-27).
* A^Assoc   : Wertheim (Eqs. 28-32); water is 4C (2 electron donor + 2
              electron acceptor sites); CO2 carries a single electron-
              acceptor site solvated by water with the m-CR1 rule
              (Eqs. 35-36): eps_cross = eps_water/2, beta_cross fitted as
              beta(T) (2019 Eq. 12).  H2/O2/CH4 are inert.
* A^MSA     : simplified non-restricted primitive MSA of Ball et al. 1985
              (Eqs. 37-39) with iteratively solved screening length Gamma.
* A^Born    : Born solvation term (Eq. 40) with the same ion diameters.
* D         : dielectric constant of the solution = Uematsu-Franck 1980
              pure-water correlation (Eq. 42) evaluated at the WATER
              PARTIAL density rho_w = n_w*M_H2O/V (Eq. 43, Myers-style),
              reduced by Simonin's salinity decrement
              D = D_s/(1 + alpha*sum_i x_ions,i) with alpha = 5.08
              (Inchekel value for NaCl; 2019 Eq. 41).

All fugacity coefficients come from ln(phi_i) = dF/dn_i|_{T,V} - ln Z with
F = A_res(T,V,n)/RT (2021 Eq. A-11); the derivatives are complex-step
(machine precision), so the composition/volume dependence of D, Gamma and
the association fractions is propagated exactly.

Unit note (2019 Tables 4-5 header typo): the table headers print a0 in
"Pa.m2/mol2" but the nomenclature and dimensional analysis require
Pa.m6/mol2 (the fitted water a0 = 0.1323 matches the magnitude of the
classic CPA water value 0.12277 Pa.m6/mol2).  a0 here is Pa.m6/mol2.

Gas-ion kij magnitudes of order 4-8 (e.g. k_CO2-Na = -0.564*ms - 4.353)
are literal published values, applied as printed inside (1 - kij) of the
mixing rule; they are far outside the conventional [-1, 1] band on
purpose (2019 Eqs. 13-14; 2020 Eqs. 10-11; 2021 Eqs. 2-3, 7-8).

Only Na+/Cl- are parameterized (NaCl brine); any other ion raises
Unsupported.  Engine: pure Python + numpy.

REPRODUCTION STATUS (2026-09, this implementation vs the papers'
printed model values; all derivatives verified against real finite
differences to machine precision, so the gaps below are equation-
reading/parameter-provenance differences, not numerics):

* pure water: Psat -1.3..-2.3% vs NIST (paper AAD 1.12%), sat. liquid
  density within 1.4% (paper 1.51%).
* gas + pure water: matches the papers' own model values to ~1%
  (2020 Table 8 x_H2 -0.6%; 2020 Table 6 y_H2O -0.5..-1.5%;
  CO2 binary within ~1% of experiment at 323-373 K).
* ~1 m NaCl: CO2 matches the 2019 Table 2 e-PR-CPA column to
  0.2-0.9% at 372-373 K and -4.4..-4.7% at 323 K (12-point AAD 2.0%).
* >= 3 m NaCl: salting-out is systematically WEAKER here than in the
  authors' own results (CO2 +22..+33% at 3 m vs their Table 2 column;
  H2 +18..+26% at 3 m and +90..+114% at 5 m vs their Table 8; brine
  phi_osm AAD ~10% vs their claimed 2.02%, Haas Psat AAD ~5% vs their
  1.87%).  The electrolyte terms cancel at the +-5 level in ln(a_w) to
  produce an O(1) result, so an undocumented implementation detail in
  the original code (never released) plausibly explains the gap; the
  structural alternatives probed (MSA/Born dielectric choice, Simonin
  molarity basis, sigma/a0 misprint hypotheses, gas-free ion fraction)
  all fit WORSE at <= 1 m and are kept as diagnostic switches below.

HIGH-MOLALITY VALIDITY GUARD (2026-09 investigation).  Above ~3 m the
printed convention does not merely drift -- it INVERTS to salting-in:
m_CO2(ms) at 313-372 K / ~100 bar has a spurious minimum at 2.5-3.0 m
(H2 3.25 m, CH4 3.25 m, O2 3.5 m) and rises steeply beyond it (CO2 at
6 m: +230..+380% vs Rumpf 1994 / Messabeb 2016, versus the authors'
own Fig. 12 / Table 7 which track the 4-6 m data).  Numeric forensics
at 313.15 K / 95.9 bar: with the gas-ion kij zeroed the electrolyte
background over-salts-out enormously (m_CO2 = 0.79/0.27/0.039 mol/kgw
at 1/3/6 m vs exp ~0.85/0.65/0.6); the printed kij (Eqs. 13-14) is a
compensation term whose contribution to d(A_res/RT)/dn_CO2 is -0.17
at 1 m but -3.47 at 6 m (a x32 fugacity-coefficient reduction), so it
restores 1 m exactly and overshoots ever harder beyond ~3 m.  The
correlations were evidently regressed against the authors' own
(unreleased) electrolyte background, which reproduces their brine
Psat/phi_osm claims at 6 m; the printed Appendix-B formulation does
not (gas-free gaps above), and no reading tested reconciles both:

* Eqs. 13-14 / Fig. 11 are unambiguous (literal coefficients, ms =
  NaCl molality in mol/kgw on the Fig. 11 axis, 0-6 m range, fit
  includes Rumpf 4 m and 6 m); 2020 Eqs. 10-11 and 2021 Eqs. 2-3, 7-8
  restate the identical convention.  No cap is printed.
* Appendix B Eq. 26 is unambiguous ("i and j can be either ions or
  molecules"), and ion a0 (Table 5: 1.15/0.94 Pa.m6/mol2, ~8x water)
  make the cross terms O(1), so |kij| ~ 4-8 gives O(10) modifications
  -- no combining-rule reading keeps them small.
* kij(ms) on mol/kg-solution instead of mol/kgw: 6 m improves to
  +56..+122% (still broken) and contradicts the Fig. 11 axis label.
* Simonin x_ions on a gas-free basis (or detached from composition
  derivatives): halves the 6 m excess (+233% -> +108% at Messabeb
  323 K) but degrades the 1 m Table-2-column match (-0.2/-4.4% ->
  -3.3/-7.4%) and still inverts (~4 m).
* MSA alpha^2 on pure-water Ds + gas-free x_ions: lands 6 m at
  +2..+20% but contradicts the explicit Appendix-B statement that the
  Simonin-decremented D enters BOTH MSA and Born, and degrades the
  1 m column to -5..-9%.

Because the literal reading is the only one that reproduces the
papers' own printed model values at <= 1 m, it is kept as the default
and gas-brine equilibrium calls (solubility, y_h2o) raise Unsupported
above MS_MAX_GAS = 3.5 mol/kgw, past which the inversion is
established for all four gases and deviations exceed ~+40%.  Brine-
only properties (psat_brine, phi_osm, rho_brine) carry no gas-ion kij
and remain available to 6 m with the documented ~5-10% gap.

STRESS MODE (benchmark harness convention, bench/core/scoring.py):
the MS_MAX_GAS cap above is a POLICY guard -- the model computes fine
beyond it, the printed convention just inverts to salting-in.  When
the scoring harness sets ``self.stress = True`` the cap is bypassed
and the honest out-of-domain prediction is returned (at 6 m NaCl the
CO2 deviation is +230..+380% vs Rumpf 1994 / Messabeb 2016 -- that
inversion showing up as a large deviation is the point of stress
scoring).  Structural Unsupported raises (non-NaCl ions, gases other
than co2/h2/o2/ch4) are NOT affected by the flag.

DENSITY (rho_brine): the EoS yields an aqueous liquid volume (PR
covolumes of water and ions + association + electrolyte terms), so a
brine density is computable, but the Chabab papers never validate
mixture density (only pure-water saturated liquid density enters
their water-parameter fit, 2019 Table 4, AAD 1.51%); hence
``rho_validated_by_authors = False`` and the benchmark labels this
capability "model-capable, never author-validated".  No volume
translation is applied; the benchmark scores what the EoS actually
predicts.
"""
from __future__ import annotations

import cmath
import math

import numpy as np

from bench.core.base import BrineGasModel, FreeParam, NotAvailable, Unsupported

# ----------------------------------------------------------------- constants
R = 8.314462618          # J/mol/K   (CODATA)
NAV = 6.02214076e23      # 1/mol     (CODATA)
E_CHG = 1.602176634e-19  # C         (CODATA)
EPS0 = 8.8541878128e-12  # C^2/J/m   (CODATA)
M_W = 0.01801528         # kg/mol water (bench convention)
M_NA = 0.02298977        # kg/mol Na (IUPAC 2021 standard atomic weight)
M_CL = 0.035453          # kg/mol Cl (IUPAC 2021 standard atomic weight)

# PR constants, Chabab 2019 Eqs. (16)-(17)
OMEGA_A = 0.457235529
OMEGA_B = 0.0777960739

# Simonin dielectric decrement, alpha for NaCl (Inchekel et al.),
# Chabab 2019 Eq. (41)
ALPHA_SIMONIN = 5.08

# Validity cap [mol/kgw] for gas-brine equilibrium: above this the
# printed gas-ion kij convention inverts to salting-in on the printed
# Appendix-B formulation (see the HIGH-MOLALITY VALIDITY GUARD note in
# the module docstring).  Brine-only properties are NOT capped.
MS_MAX_GAS = 3.5

# Inner fixed-point solves inside the Helmholtz kernel.  Both loops feed
# their result straight into the fugacities, so hitting the cap is a
# failure of the whole evaluation and is raised as one -- never passed
# on as the last iterate (see _F).
ASSOC_MAXITER = 2000     # water/CO2 site fractions (Chabab 2019 Eq. 29)
ASSOC_TOL = 1e-15        # absolute, summed over the three site fractions
MSA_MAXITER = 500        # MSA screening length Gamma (Eq. 39)
MSA_RTOL = 1e-9          # relative on Gamma

# Trivial-solution guard on the flash: reject a "split" whose K-values
# are BOTH within exp(+-TRIVIAL_LNK) of 1, i.e. the two phases are the
# same fluid.  0.05 = 5 % in K.  Measured margin: over a 273-423 K,
# 10-600 bar, 0-3 mol/kg CO2 sweep the smallest min(|ln K_H2O|,
# |ln K_CO2|) at a genuine split is 0.709 (K_H2O = 0.492 at 423 K /
# 10 bar) -- 14x above the threshold.  The rejected states sit at
# |ln K| < 1e-3.
TRIVIAL_LNK = 0.05

# Uematsu & Franck 1980 pure-water dielectric-constant correlation,
# coefficients exactly as printed in Chabab 2019 Eq. (42);
# T* = T/298.15 K, rho* = rho_w/(1000 kg/m3).
UF_T0 = 298.15
UF_RHO0 = 1000.0


def _uematsu_franck(Ts, rs):
    """D_s(T*, rho*), Chabab 2019 Eq. (42) [Uematsu-Franck 1980]."""
    return (1.0
            + (7.62571 / Ts) * rs
            + (244.003 / Ts - 140.569 + 27.7841 * Ts) * rs**2
            + (-96.2805 / Ts + 41.7909 * Ts - 10.2099 * Ts**2) * rs**3
            + (-45.2059 / Ts**2 + 84.6395 / Ts - 35.8644) * rs**4)


# --------------------------------------------------------- species constants
# Water: e-PR-CPA fitted 4C parameters, Chabab 2019 Table 4 ("This work").
WATER = dict(
    m=0.6755,            # [-]        Table 4
    a0=0.1323,           # Pa.m6/mol2 Table 4 (header unit typo, see module doc)
    b=1.45e-5,           # m3/mol     Table 4
    eps_assoc=16823.0,   # Pa.m3/mol = J/mol, Table 4
    beta_assoc=6.91e-2,  # [-]        Table 4
    Tc=647.096,          # K, water critical T (NIST); used in Eq. (23) alpha
)

# Ions: Chabab 2019 Table 5 (a0 header unit typo as above).
IONS_PRM = {
    "Na": dict(m=-1.5684, a0=1.15236, sigma=1.0945e-10),  # sigma 1.0945 A
    "Cl": dict(m=0.2489, a0=0.93705, sigma=3.6391e-10),   # sigma 3.6391 A
}

# Gas critical constants.
# CO2: printed in Chabab 2019 (below Eq. 18).
# O2 : Tc printed in Chabab 2021 Table 4 (154.581 K); Pc, omega REFPROP 10.
# H2 : Tc printed in Chabab 2020 (Sec. C, 33.145 K, REFPROP 10); Pc, omega
#      REFPROP 10 (normal hydrogen).
# CH4: REFPROP 10 (paper uses REFPROP-sourced constants).
GASES_PRM = {
    "co2": dict(Tc=304.13, Pc=73.773e5, omega=0.22394),
    "h2": dict(Tc=33.145, Pc=12.964e5, omega=-0.219),
    "o2": dict(Tc=154.581, Pc=50.43e5, omega=0.0222),
    "ch4": dict(Tc=190.564, Pc=45.992e5, omega=0.01142),
}

# Gas-water kij(T) polynomials k = c2*T^2 + c1*T + c0  (T in K)
# co2: Chabab 2019 Eq. (11); h2: 2020 Eq. (9); o2: 2021 Eq. (1);
# ch4: 2021 Eq. (6).
KIJ_GAS_WATER = {
    "co2": (-0.339526533, 1.522403212e-3, 0.0),
    "h2": (-4.44, 2.24e-2, -2.51e-5),
    "o2": (-0.726309790, 3.22791135e-3, 9.51493975e-11),
    "ch4": (-1.543212, 8.012843e-3, -8.270968e-6),
}

# CO2-water cross-association volume beta(T), Chabab 2019 Eq. (12)
# beta = b2*T^2 + b1*T + b0
BETA_CROSS_CO2 = (0.849767346, -4.334449524e-3, 6.982115486e-6)

# Gas-ion kij(ms) = slope*ms + intercept   (ms = NaCl molality, mol/kgw)
# co2: 2019 Eqs. (13)-(14); h2: 2020 Eqs. (10)-(11); o2: 2021 Eqs. (2)-(3);
# ch4: 2021 Eqs. (7)-(8).  Magnitudes ~4-8 are literal (see module doc).
KIJ_GAS_ION = {
    ("co2", "Na"): (-0.563937723, -4.352740149),
    ("co2", "Cl"): (0.347571193, 4.762185508),
    ("h2", "Na"): (-1.58, -5.7),
    ("h2", "Cl"): (0.96, 4.87),
    ("o2", "Na"): (-1.49034322, 0.10603754),
    ("o2", "Cl"): (1.286649425, -0.62173576),
    ("ch4", "Na"): (-0.93612817, -2.78121097),
    ("ch4", "Cl"): (0.66659884, 2.46759704),
}

# IAPWS-95 auxiliary saturation-pressure equation (Wagner-Pruss 1993),
# used ONLY as an initial guess for the water bubble pressure.
_IAPWS_A = (-7.85951783, 1.84408259, -11.7866497,
            22.6807411, -15.9618719, 1.80122502)
_TC_W, _PC_W = 647.096, 22.064e6


def _psat_water_guess(T):
    th = 1.0 - T / _TC_W
    a = _IAPWS_A
    s = (a[0] * th + a[1] * th**1.5 + a[2] * th**3 + a[3] * th**3.5
         + a[4] * th**4 + a[5] * th**7.5)
    return _PC_W * math.exp(_TC_W / T * s)   # Pa


def _soave_m(omega):
    """PR-1978 m(omega); all species here have omega <= 0.491 so the
    1976 branch applies (Chabab 2019 Eq. 18)."""
    if omega <= 0.491:
        return 0.37464 + 1.54226 * omega - 0.26992 * omega**2
    return (0.379642 + 1.48503 * omega - 0.164423 * omega**2
            + 0.016666 * omega**3)


class _Species:
    """Internal per-species parameter carrier."""

    __slots__ = ("name", "a0", "b", "m", "Tref", "Z", "sigma",
                 "n_ea", "n_ed")

    def __init__(self, name, a0, b, m, Tref, Z=0, sigma=0.0,
                 n_ea=0, n_ed=0):
        self.name = name
        self.a0 = a0
        self.b = b
        self.m = m
        self.Tref = Tref
        self.Z = Z
        self.sigma = sigma
        self.n_ea = n_ea
        self.n_ed = n_ed


class EPRCPA(BrineGasModel):
    """Chabab et al. e-PR-CPA for gas + H2O + NaCl."""

    name = "e_pr_cpa"
    engine = "python"
    references = [
        "Chabab, Theveneau, Corvisier, Coquelet, Paricaud, Houriez, "
        "El Ahmar, Int. J. Greenhouse Gas Control 91 (2019) 102825 "
        "(model: Appendix B Eqs. 22-43; params: Tables 4-5, Eqs. 11-14)",
        "Chabab, Theveneau, Coquelet, Corvisier, Paricaud, Int. J. "
        "Hydrogen Energy 45 (2020) 32206 (H2: Eqs. 9-11)",
        "Chabab, Ahmadi, Theveneau, Coquelet, Chapoy, Corvisier, "
        "Paricaud, J. Chem. Eng. Data 66 (2021) 609 (O2: Eqs. 1-3; "
        "CH4: Eqs. 6-8)",
        "Uematsu, Franck, J. Phys. Chem. Ref. Data 9 (1980) 1291 "
        "(pure-water dielectric correlation)",
        "Ball, Planche, Furst, Renon, AIChE J. 31 (1985) 1233 "
        "(simplified nRP-MSA)",
    ]

    #: association strength as printed in 2019 Eq. (30):
    #: Delta = g * exp(eps/RT) * b_ij * beta   (NO "-1"; the standard CPA
    #: form has exp(eps/RT)-1 -- numerically <0.5% different here).
    delta_minus_one = False

    #: dielectric-constant differentiation mode (diagnostic):
    #: "full"       - D(T,V,n) differentiated exactly (default)
    #: "detached"   - D treated as a state-point constant (no V/n derivs)
    #: "detach_rho" - only the rho_w (Eq. 43) dependence detached
    #: "detach_x"   - only the Simonin x_ions dependence detached
    dielectric_mode = "full"

    #: diagnostic knobs for equation-reading experiments (defaults =
    #: literal Appendix-B reading): which dielectric constant enters the
    #: MSA alpha^2 (Eq. 38) and the Born (1 - 1/D) (Eq. 40): "D"
    #: (Simonin-decremented solution value) or "Ds" (pure-water value at
    #: the water partial density); and a scale on the Simonin ion
    #: mole-fraction sum.
    msa_uses = "D"
    born_uses = "D"
    x_ion_scale = 1.0
    #: Simonin-decrement basis: "x_ions" (2019 Eq. 41 as printed,
    #: alpha=5.08 on the ion mole-fraction sum) or "molarity"
    #: (Simonin 1996 original: alpha' = alpha/100 L/mol on the SALT
    #: molar concentration C_s = n_salt/V)
    simonin_basis = "x_ions"
    #: denominator of the Simonin ion mole fraction: "total" (all
    #: species incl. dissolved gas) or "saltwater" (water + ions only,
    #: i.e. gas-free basis)
    x_ion_denominator = "total"

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): dict set
    #: after every successful solubility()/y_h2o() flash, or None.
    last_stats = None

    #: stress-mode flag (bench/core/scoring.py convention): set by the
    #: scoring harness; when True the MS_MAX_GAS POLICY guard in
    #: _flash is bypassed (see STRESS MODE in the module docstring).
    #: Structural Unsupported raises are unaffected.
    stress = False

    #: the Chabab papers never validate brine density (see DENSITY in
    #: the module docstring); the benchmark labels rho_brine
    #: "model-capable, never author-validated".
    rho_validated_by_authors = False

    def __init__(self):
        self._params = self.published_params()
        self._reset_counters()

    # ------------------------------------------- cost instrumentation
    def _reset_counters(self):
        """Zero the per-call cost counters (integer increments only;
        overhead is negligible against one _F evaluation)."""
        self._n_F = 0            # residual-Helmholtz kernel (_F) evals
        self._n_assoc_inner = 0  # association site-fraction SSI sweeps
        self._n_msa_inner = 0    # MSA screening-length Gamma fixed-point
        #                          iterations (both summed over the call)

    # ------------------------------------------------------------ parameters
    def published_params(self) -> dict:
        p = {
            # water, 2019 Table 4 ("This work")
            "H2O.m": WATER["m"],
            "H2O.a0": WATER["a0"],
            "H2O.b": WATER["b"],
            "H2O.eps_assoc": WATER["eps_assoc"],
            "H2O.beta_assoc": WATER["beta_assoc"],
            # ions, 2019 Table 5
            "Na.m": IONS_PRM["Na"]["m"],
            "Na.a0": IONS_PRM["Na"]["a0"],
            "Na.sigma_A": IONS_PRM["Na"]["sigma"] * 1e10,
            "Cl.m": IONS_PRM["Cl"]["m"],
            "Cl.a0": IONS_PRM["Cl"]["a0"],
            "Cl.sigma_A": IONS_PRM["Cl"]["sigma"] * 1e10,
            # dielectric decrement, 2019 Eq. (41)
            "alpha_simonin": ALPHA_SIMONIN,
        }
        for gas, (c0, c1, c2) in KIJ_GAS_WATER.items():
            p[f"kij.{gas}_H2O.c0"] = c0
            p[f"kij.{gas}_H2O.c1"] = c1
            p[f"kij.{gas}_H2O.c2"] = c2
        b0, b1, b2 = BETA_CROSS_CO2
        p["beta_cross.co2.b0"] = b0
        p["beta_cross.co2.b1"] = b1
        p["beta_cross.co2.b2"] = b2
        for (gas, ion), (slope, intc) in KIJ_GAS_ION.items():
            p[f"kij.{gas}_{ion}.slope"] = slope
            p[f"kij.{gas}_{ion}.intercept"] = intc
        return p

    def set_params(self, params: dict) -> None:
        known = self.published_params()
        for k, v in params.items():
            if k not in known:
                raise KeyError(f"unknown e-PR-CPA parameter '{k}'")
            self._params[k] = float(v)

    def free_param_spec(self) -> list:
        """Refit degrees of freedom: the ion triplets (m, a0, sigma) and
        the gas-ion kij correlation coefficients (assignment spec)."""
        pp = self.published_params()
        spec = [
            # ion triplets, published values from 2019 Table 5
            FreeParam("Na.m", pp["Na.m"], -5.0, 2.0),
            FreeParam("Na.a0", pp["Na.a0"], 0.05, 5.0, "Pa.m6/mol2"),
            FreeParam("Na.sigma_A", pp["Na.sigma_A"], 0.5, 6.0, "Angstrom"),
            FreeParam("Cl.m", pp["Cl.m"], -3.0, 3.0),
            FreeParam("Cl.a0", pp["Cl.a0"], 0.05, 5.0, "Pa.m6/mol2"),
            FreeParam("Cl.sigma_A", pp["Cl.sigma_A"], 0.5, 6.0, "Angstrom"),
        ]
        for (gas, ion) in KIJ_GAS_ION:
            s = pp[f"kij.{gas}_{ion}.slope"]
            c = pp[f"kij.{gas}_{ion}.intercept"]
            spec.append(FreeParam(f"kij.{gas}_{ion}.slope", s,
                                  s - 2.0 - abs(s), s + 2.0 + abs(s),
                                  "1/(mol/kgw)"))
            spec.append(FreeParam(f"kij.{gas}_{ion}.intercept", c,
                                  c - 2.0 - abs(c), c + 2.0 + abs(c)))
        return spec

    # ------------------------------------------------------- species builder
    def _water_species(self):
        p = self._params
        return _Species("H2O", p["H2O.a0"], p["H2O.b"], p["H2O.m"],
                        WATER["Tc"], n_ea=2, n_ed=2)

    def _gas_species(self, gas):
        if gas not in GASES_PRM:
            raise Unsupported(f"e-PR-CPA has no parameters for gas "
                              f"'{gas}' (co2/h2/o2/ch4 only)")
        g = GASES_PRM[gas]
        a0 = OMEGA_A * R**2 * g["Tc"]**2 / g["Pc"]   # 2019 Eq. (16)
        b = OMEGA_B * R * g["Tc"] / g["Pc"]          # 2019 Eq. (17)
        m = _soave_m(g["omega"])                     # 2019 Eq. (18)
        # CO2 has one electron-acceptor site (2019 Fig. 6); others inert
        n_ea = 1 if gas == "co2" else 0
        return _Species(gas, a0, b, m, g["Tc"], n_ea=n_ea)

    def _ion_species(self, ion):
        p = self._params
        sig = p[f"{ion}.sigma_A"] * 1e-10
        b = NAV * math.pi * sig**3 / 6.0             # 2019 Eq. (25)
        Z = 1 if ion == "Na" else -1
        # ions use the 298.15 K reference temperature, 2019 Eq. (24)
        return _Species(ion, p[f"{ion}.a0"], b, p[f"{ion}.m"], 298.15,
                        Z=Z, sigma=sig)

    def _kij_matrix(self, species, gas, T, ms):
        """Symmetric kij matrix; gas-water kij(T), gas-ion kij(ms);
        water-ion and ion-ion kij = 0 (2019 parameterization)."""
        p = self._params
        nsp = len(species)
        K = np.zeros((nsp, nsp))
        idx = {s.name: i for i, s in enumerate(species)}
        if gas is not None and gas in idx:
            ig = idx[gas]
            c0 = p[f"kij.{gas}_H2O.c0"]
            c1 = p[f"kij.{gas}_H2O.c1"]
            c2 = p[f"kij.{gas}_H2O.c2"]
            kgw = c2 * T**2 + c1 * T + c0
            iw = idx["H2O"]
            K[ig, iw] = K[iw, ig] = kgw
            for ion in ("Na", "Cl"):
                if ion in idx:
                    s = p[f"kij.{gas}_{ion}.slope"]
                    c = p[f"kij.{gas}_{ion}.intercept"]
                    kgi = s * ms + c
                    ii = idx[ion]
                    K[ig, ii] = K[ii, ig] = kgi
        return K

    def _beta_cross(self, T):
        p = self._params
        return (p["beta_cross.co2.b2"] * T**2 + p["beta_cross.co2.b1"] * T
                + p["beta_cross.co2.b0"])            # 2019 Eq. (12)

    def _assoc_ssi(self, T, cw, cc, d_ww, d_wc):
        """Site fractions (Xa, Xd, Xc) of the water/CO2 association by damped successive
        substitution, 2019 Eq. (29).  Complex-safe.  Returns (Xa, Xd, Xc, sweeps).  Factored out
        of _F so that a faster implementation can replace exactly this loop
        (see model_nb.EPRCPANumba); the algorithm and its convergence test are unchanged."""
        Xa = Xd = Xc = 0.2
        err = float("inf")
        for _it_as in range(ASSOC_MAXITER):
            Xa_n = 1.0 / (1.0 + 2.0 * cw * Xd * d_ww)
            Xd_n = 1.0 / (1.0 + 2.0 * cw * Xa * d_ww + cc * Xc * d_wc)
            Xc_n = 1.0 / (1.0 + 2.0 * cw * Xd * d_wc)
            err = (abs(Xa_n - Xa) + abs(Xd_n - Xd) + abs(Xc_n - Xc))
            Xa = 0.5 * (Xa + Xa_n)
            Xd = 0.5 * (Xd + Xd_n)
            Xc = 0.5 * (Xc + Xc_n)
            if err < ASSOC_TOL:
                break
        else:
            # Falling out of this loop used to be silent: the last
            # iterate went straight into F_as and on into the
            # fugacities, so an unconverged site-fraction solve was
            # indistinguishable from a converged one downstream.
            # The margin is thinner than it looks -- 1123 sweeps at
            # the database's coldest row (273.15 K), 2000 by
            # 233 K, and a 20 % increase in the water association
            # energy (well inside a refit bracket) caps it at
            # 273.15 K.  Raise instead: the flash classifies it as
            # a failure, which is what it is.
            raise RuntimeError(
                f"e-PR-CPA association site fractions did not "
                f"converge at T={T} K ({ASSOC_MAXITER} sweeps, "
                f"residual {abs(err):.3e} > {ASSOC_TOL:g})")
        return Xa, Xd, Xc, _it_as + 1

    # ------------------------------------------------- reduced Helmholtz F
    def _F(self, T, V, n, species, K):
        """F = A_res(T,V,n)/RT [mol].  Complex-step safe in V and n."""
        self._n_F += 1   # cost instrumentation: single hot kernel entry
        p = self._params
        nsp = len(species)
        ntot = sum(n)
        # --- cubic (PR-1978), 2019 Eqs. (22)-(27), extensive form
        a_i = []
        for s in species:
            # 2019 Eq. (23) / Eq. (24) (ions: Tref = 298.15 K)
            t = 1.0 + s.m * (1.0 - np.sqrt(T / s.Tref))
            a_i.append(s.a0 * t * t)
        nb = sum(n[i] * species[i].b for i in range(nsp))
        n2a = 0.0
        for i in range(nsp):
            for j in range(nsp):
                n2a = n2a + (n[i] * n[j] * np.sqrt(a_i[i] * a_i[j])
                             * (1.0 - K[i, j]))
        sq2 = math.sqrt(2.0)
        F_pr = (-ntot * np.log(1.0 - nb / V)
                - n2a / (2.0 * sq2 * R * T * nb)
                * np.log((V + (1.0 + sq2) * nb) / (V + (1.0 - sq2) * nb)))

        # --- association (Wertheim), 2019 Eqs. (28)-(36)
        F_as = 0.0
        iw = next((i for i, s in enumerate(species) if s.name == "H2O"),
                  None)
        ic = next((i for i, s in enumerate(species) if s.name == "co2"),
                  None)
        if iw is not None:
            bmix = nb / ntot
            rho = ntot / V                       # mol/m3
            eta = bmix * rho / 4.0               # 2019 Eq. (32)
            g = 1.0 / (1.0 - 1.9 * eta)          # 2019 Eq. (32)
            eps_w = p["H2O.eps_assoc"]
            beta_w = p["H2O.beta_assoc"]
            ex_w = np.exp(eps_w / (R * T))
            ex_c = np.exp(eps_w / (2.0 * R * T))  # m-CR1, 2019 Eq. (35)
            if self.delta_minus_one:
                ex_w = ex_w - 1.0
                ex_c = ex_c - 1.0
            b_ww = species[iw].b
            d_ww = g * ex_w * b_ww * beta_w      # 2019 Eq. (30)
            d_wc = 0.0
            if ic is not None:
                b_wc = 0.5 * (species[iw].b + species[ic].b)  # Eq. (31)
                d_wc = g * ex_c * b_wc * self._beta_cross(T)  # Eqs. 30/36
            # site fractions: Xa = water ea, Xd = water ed, Xc = CO2 ea
            # 2019 Eq. (29), successive substitution (complex-safe)
            cw = n[iw] / V
            cc = n[ic] / V if ic is not None else 0.0
            Xa, Xd, Xc, _nsw = self._assoc_ssi(T, cw, cc, d_ww, d_wc)
            # cost instrumentation: association SSI sweeps of this call
            self._n_assoc_inner += _nsw
            # 2019 Eq. (28)
            F_as = n[iw] * (2.0 * (np.log(Xa) + (1.0 - Xa) / 2.0)
                            + 2.0 * (np.log(Xd) + (1.0 - Xd) / 2.0))
            if ic is not None and d_wc != 0.0:
                F_as = F_as + n[ic] * (np.log(Xc) + (1.0 - Xc) / 2.0)

        # --- electrolyte terms (MSA + Born), 2019 Eqs. (37)-(43)
        ion_idx = [i for i, s in enumerate(species) if s.Z != 0]
        F_msa = 0.0
        F_born = 0.0
        if ion_idx and iw is not None:
            # dielectric constant, Eqs. (41)-(43)
            rho_w = n[iw] * M_W / V              # kg/m3, Eq. (43)
            if self.x_ion_denominator == "saltwater":
                x_ions = (sum(n[i] for i in ion_idx)
                          / (n[iw] + sum(n[i] for i in ion_idx)))
            else:
                x_ions = sum(n[i] for i in ion_idx) / ntot
            mode = self.dielectric_mode
            if mode in ("detached", "detach_rho"):
                rho_w = rho_w.real if isinstance(rho_w, complex) else rho_w
            if mode in ("detached", "detach_x"):
                x_ions = (x_ions.real if isinstance(x_ions, complex)
                          else x_ions)
            Ds = _uematsu_franck(T / UF_T0, rho_w / UF_RHO0)  # Eq. (42)
            if self.simonin_basis == "molarity":
                # Simonin 1996 form: D = Ds/(1 + alpha'*C_salt),
                # alpha' = 0.0508 L/mol for NaCl; C_salt in mol/L
                c_salt = (sum(n[i] for i in ion_idx) / 2.0) / V / 1000.0
                if self.dielectric_mode in ("detached", "detach_x"):
                    c_salt = (c_salt.real if isinstance(c_salt, complex)
                              else c_salt)
                D = Ds / (1.0 + (p["alpha_simonin"] / 100.0) * c_salt)
            else:
                D = Ds / (1.0 + p["alpha_simonin"]
                          * self.x_ion_scale * x_ions)        # Eq. (41)
            D_msa = D if self.msa_uses == "D" else Ds
            D_born = D if self.born_uses == "D" else Ds
            # alpha_MSA^2 [m], Eq. (38)
            a2 = NAV * E_CHG**2 / (EPS0 * D_msa * R * T)
            # screening length Gamma [1/m], Eq. (39), fixed point from
            # the Debye limit Gamma = kappa/2
            kap2 = a2 * NAV * sum(n[i] * species[i].Z**2
                                  for i in ion_idx) / V
            gam = 0.5 * np.sqrt(kap2)
            for _it_g in range(MSA_MAXITER):
                s2 = 0.0
                for i in ion_idx:
                    s2 = s2 + (n[i] / V) * (species[i].Z
                                            / (1.0 + gam
                                               * species[i].sigma))**2
                gam_n = 0.5 * np.sqrt(a2 * NAV * s2)
                if abs(gam_n - gam) < MSA_RTOL * abs(gam_n):
                    gam = gam_n
                    break
                gam = gam_n
            else:
                # Same discipline as the association loop above: never
                # let the cap pass an unconverged screening length into
                # the MSA free energy.  Observed worst case is 18
                # sweeps to 6 mol/kg, so this is a guard, not a
                # constraint.
                raise RuntimeError(
                    f"e-PR-CPA MSA screening length did not converge at "
                    f"T={T} K ({MSA_MAXITER} iterations)")
            # cost instrumentation: MSA Gamma fixed-point iterations
            self._n_msa_inner += _it_g + 1
            # Eq. (37)
            s1 = 0.0
            for i in ion_idx:
                s1 = s1 + (n[i] * species[i].Z**2 * gam
                           / (1.0 + gam * species[i].sigma))
            F_msa = (-(a2 / (4.0 * math.pi)) * s1
                     + V * gam**3 / (3.0 * math.pi * NAV))
            # Born, Eq. (40)
            sb = sum(n[i] * species[i].Z**2 / species[i].sigma
                     for i in ion_idx)
            F_born = (-(NAV * E_CHG**2 / (4.0 * math.pi * EPS0 * R * T))
                      * (1.0 - 1.0 / D_born) * sb)

        return F_pr + F_as + F_msa + F_born

    # ------------------------------------------------------------- pressure
    def _pressure(self, T, V, n, species, K):
        """P = nRT/V - RT dF/dV, complex-step derivative."""
        h = 1e-40 * V
        dF = self._F(T, complex(V, h), n, species, K).imag / h
        return sum(n) * R * T / V - R * T * dF

    def _volume(self, T, P, n, species, K, root):
        """Solve P(V) = P for the requested root ('liquid'/'vapor')."""
        nb = sum(n[i] * species[i].b for i in range(len(species)))
        ntot = sum(n)
        if root == "liquid":
            # march outward from the covolume until P drops below target
            Vlo = 1.001 * nb
            Plo = self._pressure(T, Vlo, n, species, K)
            if Plo < P:   # extremely unusual; fall back to vapor branch
                return self._volume(T, P, n, species, K, "vapor")
            V = Vlo
            for _ in range(300):
                Vhi = V * 1.12
                Phi = self._pressure(T, Vhi, n, species, K)
                if Phi < P:
                    break
                V = Vhi
            else:
                raise RuntimeError("liquid volume bracket failed")
            # bisection
            a_, b_ = V, Vhi
            for _ in range(80):
                mid = 0.5 * (a_ + b_)
                if self._pressure(T, mid, n, species, K) > P:
                    a_ = mid
                else:
                    b_ = mid
            return 0.5 * (a_ + b_)
        # vapor: start from ideal gas, expand bracket if needed
        Vig = ntot * R * T / P
        b_hi = Vig * 10.0
        a_lo = max(1.05 * nb, Vig * 1e-3)
        # find the outermost crossing: scan downward from large V
        Vs = np.geomspace(b_hi, a_lo, 120)
        prev_V, prev_f = None, None
        for Vk in Vs:
            f = self._pressure(T, float(Vk), n, species, K) - P
            if prev_f is not None and f * prev_f < 0:
                a_, b_ = float(Vk), prev_V
                for _ in range(80):
                    mid = 0.5 * (a_ + b_)
                    fm = self._pressure(T, mid, n, species, K) - P
                    if fm * f < 0:
                        b_ = mid
                    else:
                        a_ = mid
                return 0.5 * (a_ + b_)
            prev_V, prev_f = float(Vk), f
        raise RuntimeError("vapor volume root not found")

    # ------------------------------------------------------------- fugacity
    def _lnphi(self, T, P, n, species, K, root):
        """ln(phi_i) vector at (T, P, n) for the chosen volume root
        (2021 Eq. A-11), complex-step dF/dn_i at fixed T, V."""
        V = self._volume(T, P, n, species, K, root)
        ntot = sum(n)
        Z = P * V / (ntot * R * T)
        out = []
        scale = ntot
        for i in range(len(n)):
            h = 1e-40 * scale
            nn = list(n)
            nn[i] = complex(n[i], h)
            dF = self._F(T, V, nn, species, K).imag / h
            out.append(dF - math.log(Z))
        return np.array(out), V

    def _lnphi_stable(self, T, P, n, species, K):
        """ln(phi_i) on the STABLE volume root at (T, P, n), chosen by
        minimum Gibbs energy.

        Naming a root ('liquid' / 'vapor') is a guess about which phase
        is stable, not a thermodynamic statement.  Below CO2's critical
        temperature (304.13 K) and above its saturation pressure the
        stable CO2-rich phase is liquid CO2, and the cubic still carries
        a vapor root there over a finite pressure window; taking that
        root returns a metastable state.  The standard criterion
        resolves it: at fixed (T, P, n) the stable root minimizes the
        Gibbs energy, and the ideal and composition contributions are
        identical between roots, so the comparison reduces to
        ``sum_i n_i ln(phi_i)``.

        A root the volume solver cannot bracket is simply not a
        candidate; if neither can be bracketed the solver's own error
        propagates.

        Cost note: both roots are solved, so this roughly doubles the
        residual-Helmholtz work per fugacity evaluation relative to
        naming one root (Section "Computational cost" of the paper).
        """
        best, last_exc = None, None
        for root in ("vapor", "liquid"):
            try:
                lnphi, V = self._lnphi(T, P, n, species, K, root)
            except (RuntimeError, ValueError, OverflowError) as exc:
                last_exc = exc
                continue
            if not np.all(np.isfinite(lnphi)):
                continue
            g = float(np.dot(np.asarray(n, dtype=float), lnphi))
            if not math.isfinite(g):
                continue
            if best is None or g < best[0]:
                best = (g, lnphi, V)
        if best is None:
            raise last_exc if last_exc is not None else \
                RuntimeError("no bracketable volume root")
        return best[1], best[2]

    # ------------------------------------------------------- system builder
    @staticmethod
    def _check_ions(mi):
        mi = list(mi)
        if len(mi) != 6:
            raise ValueError("mi must be the 6-vector (Na,Cl,K,Ca,Mg,SO4)")
        na, cl, k, ca, mg, so4 = mi
        if any(abs(v) > 1e-12 for v in (k, ca, mg, so4)):
            raise Unsupported("e-PR-CPA is parameterized for NaCl only")
        if abs(na - cl) > 1e-9 * max(1.0, abs(na)):
            raise Unsupported("e-PR-CPA requires a neutral NaCl brine "
                              "(m_Na = m_Cl)")
        if na < -1e-12:
            raise ValueError("negative molality")
        return max(na, 0.0)

    def _aqueous(self, gas, ms, m_gas):
        """Species list + mole vector (per kg water) for the aqueous
        phase; ions omitted when ms == 0."""
        species = [self._water_species()]
        n = [1.0 / M_W]
        if gas is not None:
            species.append(self._gas_species(gas))
            n.append(m_gas)
        if ms > 0:
            species.append(self._ion_species("Na"))
            species.append(self._ion_species("Cl"))
            n.extend([ms, ms])
        return species, n

    #: the gas-brine guard depends on the parameter values (published set only), so a
    #: re-fit must screen rows at its start point, not at the published parameters
    #: (bench.core.refit, prescreen)
    support_depends_on_params = True

    def _gas_cap_active(self):
        """The MS_MAX_GAS guard applies to the PUBLISHED parameter set only.

        It exists because, with the published ion parameters and gas-ion kij, this
        implementation does not reproduce the authors' own brine results (their osmotic
        coefficients, 2019 Fig. 5, are missed by 7-13 % at 0.5-3 m; their CO2 salting-out
        above ~3 m), and the published kij then invert to salting-in near 3.5 m.  A
        parameter set fitted with this implementation (the benchmark re-optimization)
        does not have that defect: re-fitted, the model stays physical to 6 m (osmotic
        coefficient within ~3 %, CO2 solubility monotone in salinity).  Decided
        2026-10-07: the published scores keep the guard, the re-optimized ones do not."""
        return self._params == self.published_params()

    # ---------------------------------------------------------- flash solve
    def _flash(self, gas, T_K, P_bar, ms):
        """Two-phase (aqueous liquid + gas-rich vapor) equilibrium.
        Returns (m_gas [mol/kgw], y_h2o)."""
        if ms > MS_MAX_GAS + 1e-9 and not self.stress and self._gas_cap_active():
            # POLICY guard, bypassed under stress mode (self.stress
            # set by the scoring harness; module docstring) and for any
            # parameter set other than the published one (see
            # _gas_cap_active)
            raise Unsupported(
                f"e-PR-CPA gas-brine equilibrium is limited to NaCl "
                f"molality <= {MS_MAX_GAS} mol/kgw in this "
                f"implementation (got {ms:g}): the printed gas-ion "
                f"kij correlations (2019 Eqs. 13-14 and successors) "
                f"applied to the printed Appendix-B formulation "
                f"invert to salting-in above ~3 m; see the "
                f"high-molality validity-guard note in the module "
                f"docstring")
        P = P_bar * 1e5
        self._reset_counters()   # cost instrumentation: per-call reset
        # vapor phase: water + gas (ions nonvolatile)
        sp_v = [self._water_species(), self._gas_species(gas)]
        K_v = self._kij_matrix(sp_v, gas, T_K, ms)
        sp_l, _ = self._aqueous(gas, ms, 0.0)
        K_l = self._kij_matrix(sp_l, gas, T_K, ms)

        psat = _psat_water_guess(T_K)
        if P <= psat:
            raise RuntimeError(f"P = {P_bar} bar is at/below the water "
                               f"saturation pressure at {T_K} K")
        y_w = min(0.98, psat / P)
        m_g = max(P_bar * (0.012 if gas == "co2" else 0.0015), 1e-5)

        def resid(m_g, y_w):
            _, n_l = self._aqueous(gas, ms, m_g)
            lnphi_l, _ = self._lnphi(T_K, P, n_l, sp_l, K_l, "liquid")
            ntot_l = sum(n_l)
            x_w = n_l[0] / ntot_l
            x_g = n_l[1] / ntot_l
            n_v = [y_w, 1.0 - y_w]
            # gas-rich phase: root selected by minimum Gibbs energy, not
            # named -- below CO2's critical temperature and above its
            # saturation pressure the stable phase is liquid CO2
            lnphi_v, _ = self._lnphi_stable(T_K, P, n_v, sp_v, K_v)
            r1 = (math.log(x_g) + lnphi_l[1]
                  - math.log(1.0 - y_w) - lnphi_v[1])
            r2 = (math.log(x_w) + lnphi_l[0]
                  - math.log(y_w) - lnphi_v[0])
            return np.array([r1, r2])

        # a few successive substitutions to get into the Newton basin
        for _ in range(6):
            _, n_l = self._aqueous(gas, ms, m_g)
            lnphi_l, _ = self._lnphi(T_K, P, n_l, sp_l, K_l, "liquid")
            ntot_l = sum(n_l)
            x_w = n_l[0] / ntot_l
            x_g = n_l[1] / ntot_l
            n_v = [y_w, 1.0 - y_w]
            lnphi_v, _ = self._lnphi_stable(T_K, P, n_v, sp_v, K_v)
            f_ratio_g = math.exp(math.log(x_g) + lnphi_l[1]
                                 - math.log(1.0 - y_w) - lnphi_v[1])
            f_ratio_w = math.exp(math.log(x_w) + lnphi_l[0]
                                 - math.log(y_w) - lnphi_v[0])
            m_g = m_g / max(min(f_ratio_g, 5.0), 0.2)
            y_w = min(0.999, y_w * max(min(f_ratio_w, 5.0), 0.2))

        # Newton on u = (ln m_g, ln y_w)
        u = np.array([math.log(m_g), math.log(y_w)])
        r = resid(math.exp(u[0]), math.exp(u[1]))
        for it in range(60):
            if np.max(np.abs(r)) < 1e-10:
                break
            J = np.zeros((2, 2))
            du = 1e-6
            for j in range(2):
                up = u.copy()
                up[j] += du
                rp = resid(math.exp(up[0]), math.exp(up[1]))
                J[:, j] = (rp - r) / du
            try:
                step = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                raise RuntimeError("singular Jacobian in e-PR-CPA flash")
            step = np.clip(step, -1.5, 1.5)
            lam = 1.0
            for _ in range(8):
                ut = u + lam * step
                if ut[1] > -1e-8:      # keep y_w < 1
                    ut[1] = min(ut[1], -1e-8)
                try:
                    rt = resid(math.exp(ut[0]), math.exp(ut[1]))
                except RuntimeError:
                    lam *= 0.5
                    continue
                if np.linalg.norm(rt) < np.linalg.norm(r) or lam < 0.2:
                    u, r = ut, rt
                    break
                lam *= 0.5
            else:
                u = u + 0.1 * step
                r = resid(math.exp(u[0]), math.exp(u[1]))
        else:
            raise RuntimeError("e-PR-CPA flash did not converge")
        if np.max(np.abs(r)) > 1e-6:
            raise RuntimeError("e-PR-CPA flash converged poorly "
                               f"(|r| = {np.max(np.abs(r)):.2e})")
        # ---- trivial-solution guard ---------------------------------
        # A converged isofugacity residual is NOT a phase-equilibrium
        # validity test: K_i = 1 with both "phases" sitting on the same
        # volume root satisfies it exactly.  Without this check the
        # model returned 77.3 mol CO2/kg water at 473.15 K / 1379 bar
        # (x_CO2 = 0.58 on both sides, K_CO2 = 1.0007, |r| = 7e-11) as a
        # solubility, with a 16x discontinuity against 1300 bar.  Require
        # the two compositions to be genuinely distinct.
        m_g_f, y_w_f = math.exp(u[0]), math.exp(u[1])
        _, n_l_f = self._aqueous(gas, ms, m_g_f)
        ntot_f = sum(n_l_f)
        x_w_f, x_g_f = n_l_f[0] / ntot_f, n_l_f[1] / ntot_f
        K_w = y_w_f / x_w_f
        K_g = (1.0 - y_w_f) / x_g_f
        if abs(math.log(K_w)) < TRIVIAL_LNK and abs(math.log(K_g)) < TRIVIAL_LNK:
            raise RuntimeError(
                f"e-PR-CPA flash collapsed to the trivial solution at "
                f"T={T_K} K, P={P_bar} bar (K_H2O={K_w:.6g}, "
                f"K_{gas}={K_g:.6g}; the two phases are the same fluid)")
        # ---- cost instrumentation (bench/run_cost_sweep.py) ----------
        # outer_iters:     6 fixed successive-substitution presteps + the
        #                  Newton steps actually taken on (ln m_g, ln y_w)
        #                  ('it' counts completed steps before the
        #                  convergence check that broke the loop).
        # inner_iters:     nested-solve iterations summed over the call =
        #                  association site-fraction SSI sweeps + MSA
        #                  Gamma fixed-point iterations (both inside _F).
        # helmholtz_evals: _F kernel evaluations -- includes every
        #                  complex-step derivative, volume-root bisection
        #                  and FD-Jacobian residual evaluation, and both
        #                  volume roots of the gas-rich phase (the
        #                  minimum-Gibbs root selection of
        #                  _lnphi_stable, which roughly doubles this
        #                  count relative to naming one root).
        self.last_stats = {
            "outer_iters": 6 + it,
            "inner_iters": self._n_assoc_inner + self._n_msa_inner,
            "helmholtz_evals": self._n_F,
            "outer_ssi_iters": 6,
            "outer_newton_iters": it,
            "inner_assoc_iters": self._n_assoc_inner,
            "inner_msa_iters": self._n_msa_inner,
        }
        return math.exp(u[0]), math.exp(u[1])

    # ---------------------------------------------------------- public API
    def solubility(self, gas, T_K, P_bar, mi) -> float:
        ms = self._check_ions(mi)
        m_g, _ = self._flash(gas, float(T_K), float(P_bar), ms)
        return m_g

    def y_h2o(self, gas, T_K, P_bar, mi) -> float:
        ms = self._check_ions(mi)
        _, y_w = self._flash(gas, float(T_K), float(P_bar), ms)
        return y_w

    def psat_brine(self, T_K, mi) -> float:
        """Bubble pressure [bar] of the gas-free brine (vapor = pure
        water; ions nonvolatile)."""
        ms = self._check_ions(mi)
        T = float(T_K)
        sp_l, n_l = self._aqueous(None, ms, 0.0)
        K_l = self._kij_matrix(sp_l, None, T, ms)
        sp_v = [self._water_species()]
        K_v = np.zeros((1, 1))
        ntot_l = sum(n_l)
        x_w = n_l[0] / ntot_l

        def resid(lnP):
            P = math.exp(lnP)
            lnphi_l, _ = self._lnphi(T, P, n_l, sp_l, K_l, "liquid")
            lnphi_v, _ = self._lnphi(T, P, [1.0], sp_v, K_v, "vapor")
            return math.log(x_w) + lnphi_l[0] - lnphi_v[0]

        lnP = math.log(_psat_water_guess(T))
        f = resid(lnP)
        for _ in range(60):
            if abs(f) < 1e-10:
                break
            df = (resid(lnP + 1e-6) - f) / 1e-6
            step = -f / df
            step = max(min(step, 1.0), -1.0)
            lnP += step
            f = resid(lnP)
        else:
            raise RuntimeError("psat_brine did not converge")
        return math.exp(lnP) / 1e5

    def phi_osm(self, T_K, P_bar, mi) -> float:
        """Osmotic coefficient of the gas-free NaCl brine at (T, P):
        phi = -ln(a_w) / (M_w * 2 * ms), a_w = x_w*phi_w(brine)/
        phi_w(pure water) at the same T, P (both liquid roots)."""
        ms = self._check_ions(mi)
        if ms <= 0:
            raise ValueError("phi_osm needs ms > 0")
        T, P = float(T_K), float(P_bar) * 1e5
        sp_b, n_b = self._aqueous(None, ms, 0.0)
        K_b = self._kij_matrix(sp_b, None, T, ms)
        lnphi_b, _ = self._lnphi(T, P, n_b, sp_b, K_b, "liquid")
        sp_w = [self._water_species()]
        lnphi_w, _ = self._lnphi(T, P, [1.0 / M_W], sp_w,
                                 np.zeros((1, 1)), "liquid")
        ntot = sum(n_b)
        x_w = n_b[0] / ntot
        ln_aw = math.log(x_w) + lnphi_b[0] - lnphi_w[0]
        return -ln_aw / (M_W * 2.0 * ms)

    def rho_brine(self, T_K, P_bar, mi) -> float:
        """Gas-free NaCl-brine density [kg/m3] from the e-PR-CPA
        liquid volume root at (T, P).

        NEVER AUTHOR-VALIDATED for mixtures: the Chabab papers fit
        water's five parameters to pure-water Psat and saturated
        liquid density (2019 Table 4) but publish no brine-density
        comparison (``rho_validated_by_authors = False``; DENSITY note
        in the module docstring).  Basis: per kg of water the phase
        holds 1/M_W mol water + ms mol Na+ + ms mol Cl- (mass
        1 + ms*(M_Na + M_Cl) kg); the volume is the full e-PR-CPA
        liquid root (PR + association + MSA + Born), ion covolumes
        b_i = NA*pi*sigma_i^3/6 included.  No volume translation.
        This is a brine-only property (no gas-ion kij), so like
        psat_brine/phi_osm it carries no MS_MAX_GAS cap."""
        ms = self._check_ions(mi)
        T, P = float(T_K), float(P_bar) * 1e5
        sp, n = self._aqueous(None, ms, 0.0)
        K = self._kij_matrix(sp, None, T, ms)
        V = self._volume(T, P, n, sp, K, "liquid")   # m3 per kg water
        mass = 1.0 + ms * (M_NA + M_CL)              # kg per kg water
        return mass / V
