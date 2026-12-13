"""Regression tests for the ePC-SAFT revised (Held-line) model.

Anchors (published tables/figures encoded, tolerance stated per test):

1. Held 2020 (JCED 65:5768) p.5772: modeled CO2 critical kink at
   310.227 K / 80.69 bar -- reproduces the pure-CO2 parameterization.
2. Held 2020 Table 5/Fig 1-2 conditions (CO2+H2O, sources Tong 2013 /
   Yan 2011 / Liu 2011): AARD class 3.86% (Table 7).
3. Held 2020 Tables 8/10 (CO2+NaCl, AARD 7.73%; KCl 8.82%; CaCl2
   9.18%): experimental points from Yan et al. 2011 (IJGGC 5:1460),
   Zhao et al. 2015 (AIChE J 61:2286), Prutton & Savage 1945 (JACS
   67:1550), values as transcribed in the benchmark database v0
   (bench/data/solubility.csv).
4. The Na+/K+ parameter row-shift discrimination: Held 2020 Table 3
   prints Na+ (2.8449 A, 360 K) / K+ (3.3417 A, 230 K), while Buelow
   2021 Table 2 and Schick 2023 Table 1 (same Held-2014 source) print
   Na+ (2.8232, 230) / K+ (3.3417, 200) with (2.8449, 360) belonging
   to Li+.  The set fitted to osmotic coefficients/densities must
   reproduce them; the shifted set must not.
5. Brine-side checks: NaCl/KCl osmotic coefficients at 298.15 K
   (Pitzer & Mayorga 1973 correlation values as tabulated in
   bench/data/phi_osm.csv), NaCl brine density (Al Ghafri et al. 2012),
   NaCl vapor-pressure ratio (Haas 1976, USGS 1421-A).

Run:
    cd code && python3 -m pytest tests/test_epcsaft.py -x -q
with PYTHONPATH=code and the project venv
(requirements-saft.txt) providing `pcsaft`, numpy, scipy.
"""
import math

import numpy as np
import pytest

pytest.importorskip("pcsaft", reason="ePC-SAFT tests need the SAFT interpreter (requirements-saft.txt)")

from bench.core.base import Unsupported  # noqa: E402
from bench.models.epcsaft import EpcSaftHeld, eps_r_water

# Held 2020 Table 3 Na+/K+ rows as printed (the suspect set)
HELD2020_T3_NA_K = {"Na.sigma": 2.8449, "Na.u": 360.0,
                    "K.sigma": 3.3417, "K.u": 230.0}


@pytest.fixture()
def model():
    return EpcSaftHeld()


# ------------------------------------------------------------------ 1
def test_dielectric_constant_bradley_pitzer(model):
    """Held 2020 eqs 10-14/Table 1 give the Bradley-Pitzer eps_r;
    at 298.15 K / 1 bar the accepted value is 78.38 (Bradley & Pitzer
    1979). Tolerance 0.1."""
    assert abs(eps_r_water(298.15, 1.0) - 78.38) < 0.1


def test_co2_critical_kink(model):
    """Held 2020 p.5772: 'ePC-SAFT modeling result: 310.227 K and
    80.69 bar' for the pure-CO2 critical point that causes the
    solubility-isotherm kink.  Tolerance 0.15 K / 0.15 bar
    (finite-difference criticality solve)."""
    import pcsaft
    from scipy import optimize
    x = np.array([1.0])

    def pfun(rho, T):
        return pcsaft.pcsaft_p(T, rho, x, model._build_params(["co2"], T, 80.0))

    def crit(u):
        T, rho = u
        h = rho * 1e-4
        p0, p1, p2 = pfun(rho - h, T), pfun(rho, T), pfun(rho + h, T)
        return [(p2 - p0) / (2 * h), (p2 - 2 * p1 + p0) / h ** 2]

    sol = optimize.root(crit, [310.0, 10000.0], method="hybr")
    assert sol.success
    T_c, rho_c = sol.x
    P_c_bar = pfun(rho_c, T_c) / 1e5
    assert abs(T_c - 310.227) < 0.15
    assert abs(P_c_bar - 80.69) < 0.15


# ------------------------------------------------------------------ 2
def test_co2_water_binary(model):
    """CO2+H2O solubility, Held 2020 Fig 1 (323 K, Liu/Yan data) and
    Fig 2 (373 K).  x_CO2 targets read from the figures (+-8%,
    generous because figure-derived); the model's own AARD class for
    the binary is 3.86% (Table 7)."""
    pts = [  # (T_K, P_bar, x_CO2 target, source)
        (323.15, 100.0, 0.0207),   # Held 2020 Fig 1 @ 100 bar
        (323.15, 400.0, 0.0280),   # Held 2020 Fig 1 @ 400 bar
        (373.15, 150.0, 0.0185),   # Held 2020 Fig 2, 373 K isotherm
    ]
    for T, P, x_target in pts:
        mc = model.solubility("co2", T, P, [0.0] * 6)
        x = mc / (mc + 1.0 / 0.01801528)
        assert abs(x / x_target - 1.0) < 0.08, (T, P, x, x_target)


# ------------------------------------------------------------------ 3
# Yan et al. 2011 (IJGGC 5:1460-1477), CO2 molality [mol/kg water] in
# NaCl brine; values as transcribed in bench/data/solubility.csv
# (benchmark DB v0).  One of Held 2020's three NaCl fit sources
# (Table 8); published NaCl AARD 7.73% over 47 pts (Table 10).
YAN2011_NACL = [
    # (T_K, P_bar, m_NaCl, m_CO2_exp)
    (323.0, 50.0, 1.0, 0.6664),
    (323.0, 100.0, 1.0, 0.9602),
    (323.0, 400.0, 1.0, 1.2260),
    (323.0, 100.0, 5.0, 0.4896),
    (323.0, 400.0, 5.0, 0.6534),
    (373.0, 50.0, 1.0, 0.4276),
    (373.0, 200.0, 1.0, 0.9662),
    (373.0, 400.0, 5.0, 0.6355),
]


def _yan_aard(model):
    errs = []
    for T, P, ms, mexp in YAN2011_NACL:
        mc = model.solubility("co2", T, P, [ms, ms, 0, 0, 0, 0])
        errs.append(abs(mc / mexp - 1.0) * 100.0)
    return float(np.mean(errs))


def test_co2_nacl_solubility_aard(model):
    """8 Yan-2011 points spanning 323-373 K, 50-400 bar, 1-5 mol/kg.
    Published class: 7.73% AARD (Held 2020 Table 10); accept < 12%
    on this harder-than-average subset (400 bar / 5 mol/kg included).
    Measured on implementation day: 9.7%."""
    assert _yan_aard(model) < 12.0


def test_co2_kcl_cacl2_class(model):
    """KCl (Zhao et al. 2015) and CaCl2 (Prutton & Savage 1945) spot
    points; published classes 8.82% / 9.18% (Held 2020 Table 10).
    Values transcribed in bench/data/solubility.csv."""
    pts = [
        # (T_K, P_bar, mi(Na,Cl,K,Ca,Mg,SO4), m_CO2_exp, tol_frac)
        (323.0, 150.0, [0, 1, 1, 0, 0, 0], 1.1111, 0.10),   # Zhao 1m KCl
        (323.0, 150.0, [0, 4, 4, 0, 0, 0], 0.8793, 0.10),   # Zhao 4m KCl
        (373.0, 120.0, [0, 2, 0, 1, 0, 0], 0.6401, 0.12),   # Prutton 1m CaCl2
        (373.0, 286.0, [0, 2, 0, 1, 0, 0], 0.9014, 0.12),   # Prutton 1m CaCl2
    ]
    for T, P, mi, mexp, tol in pts:
        mc = model.solubility("co2", T, P, mi)
        assert abs(mc / mexp - 1.0) < tol, (T, P, mi, mc, mexp)


# ------------------------------------------------------------------ 4
# NaCl osmotic coefficients at 298.15 K, 1 bar (Pitzer & Mayorga 1973
# correlation, as tabulated in bench/data/phi_osm.csv); Held 2014 fitted
# the ion parameters to exactly this kind of ambient data.
PHI_NACL_298 = [(0.5, 0.9210), (1.0, 0.9356), (2.0, 0.9833),
                (3.0, 1.0453), (4.0, 1.1158), (6.0, 1.2712)]


def _phi_aard(model):
    errs = []
    for ms, phi_exp in PHI_NACL_298:
        phi = model.phi_osm(298.15, 1.0, [ms, ms, 0, 0, 0, 0])
        errs.append(abs(phi / phi_exp - 1.0) * 100.0)
    return float(np.mean(errs))


def test_na_k_row_shift_discrimination(model):
    """The documented literature defect: Held 2020 Table 3's Na+/K+
    rows vs the Buelow-2021/Schick-2023 reprints of the same Held-2014
    source.  The corrected set must reproduce the ambient osmotic
    coefficients the ions were fitted to (AARD < 2.5%); the printed
    Held-2020 rows must be visibly worse (> 3.5%), resolving the
    row-shift question numerically.  Measured on implementation day:
    1.39% vs 4.70%."""
    aard_corrected = _phi_aard(model)
    model.set_params(HELD2020_T3_NA_K)
    aard_shifted = _phi_aard(model)
    model.reset()
    assert aard_corrected < 2.5
    assert aard_shifted > 3.5
    assert aard_corrected < aard_shifted


def test_na_k_row_shift_on_co2_solubility(model):
    """Same discrimination on Held 2020's own headline observable:
    CO2 solubility in 1 m NaCl at 323 K / 100 bar (Yan 2011:
    0.9602 mol/kg).  The corrected set lands within the binary-class
    3% of the datum; the row-shifted set misses by > 5% (measured:
    -1.0% vs -7.7%).  The full 8-point Yan AARD also orders correctly
    (9.7% vs 10.8%)."""
    mc_corr = model.solubility("co2", 323.0, 100.0, [1, 1, 0, 0, 0, 0])
    model.set_params(HELD2020_T3_NA_K)
    mc_shift = model.solubility("co2", 323.0, 100.0, [1, 1, 0, 0, 0, 0])
    model.reset()
    exp = 0.9602
    assert abs(mc_corr / exp - 1.0) < 0.03
    assert abs(mc_shift / exp - 1.0) > 0.05


# ------------------------------------------------------------------ 5
def test_phi_osm_kcl(model):
    """KCl osmotic coefficient at 298.15 K (Pitzer-Mayorga values from
    bench/data/phi_osm.csv): 1 m -> 0.8980, 4 m -> 0.9649.  Tol 2%."""
    for mk, phi_exp in [(1.0, 0.8980), (4.0, 0.9649)]:
        phi = model.phi_osm(298.15, 1.0, [0, mk, mk, 0, 0, 0])
        assert abs(phi / phi_exp - 1.0) < 0.02


def test_rho_brine_alghafri(model):
    """NaCl brine density, Al Ghafri et al. 2012 (as transcribed in
    bench/data/rho.csv): 298 K, 9 bar, 1.06 mol/kg -> 1038.78 kg/m3.
    Held 2014 fitted ion parameters to ambient densities; tol 1.5%
    (measured -0.5%)."""
    rho = model.rho_brine(298.0, 9.0, [1.06, 1.06, 0, 0, 0, 0])
    assert abs(rho / 1038.78 - 1.0) < 0.015


def test_psat_brine_haas_ratio(model):
    """Vapor-pressure lowering of 1 m NaCl at 373.15 K: Haas 1976
    (USGS 1421-A, as transcribed in bench/data/psat_ratio.csv) gives
    p_brine/p_water = 0.96644 +- 0.002.  Tol 1% on the ratio, and the
    pure-water psat must be within 1% of IAPWS 1.0142 bar (measured:
    ratio 0.96617, psat 1.0140 bar)."""
    p0 = model.psat_brine(373.15, [0.0] * 6)
    p1 = model.psat_brine(373.15, [1, 1, 0, 0, 0, 0])
    assert abs(p0 / 1.0142 - 1.0) < 0.01
    assert abs((p1 / p0) / 0.96644 - 1.0) < 0.01


def test_y_h2o_sane(model):
    """Water content of the CO2-rich phase (Held 2020 Fig 3 shows
    y_H2O of a few 1e-3 at 298-318 K up to ~80 bar).  Order-of-
    magnitude check at 308 K / 80 bar."""
    y = model.y_h2o("co2", 308.15, 80.0, [0.0] * 6)
    assert 1e-3 < y < 2e-2


# --------------------------------------------------------- interface
def test_unsupported_and_params(model):
    with pytest.raises(Unsupported):
        model.solubility("ch4", 323.0, 100.0, [0.0] * 6)
    with pytest.raises(Unsupported):
        model.solubility("co2", 323.0, 100.0, [0, 0, 0, 0, 0, 1.0])
    pub = model.published_params()
    # Held 2020's fitted parameters are all exposed for the refit harness
    for fp in model.free_param_spec():
        assert fp.name in pub
        assert fp.lo <= fp.published <= fp.hi
    # set/reset roundtrip
    model.set_params({"kco2_Na.a": 0.2})
    assert model._p["kco2_Na.a"] == 0.2
    model.reset()
    assert model._p["kco2_Na.a"] == pub["kco2_Na.a"]
    with pytest.raises(KeyError):
        model.set_params({"not_a_param": 1.0})
