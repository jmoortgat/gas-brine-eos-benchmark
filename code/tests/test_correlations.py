"""Regression tests for the gamma-phi correlation baselines.

Anchors (all values transcribed from the cited printed tables):

1. Duan-Sun CO2: the DUAN-model columns of Chabab et al. (2019),
   Int. J. Greenh. Gas Control 88, 447-461, Table 2 (21 points,
   "salt-free" CO2 mole fractions calculated with Duan et al. 2006
   for CO2 + H2O + NaCl at 1.00/1.13/3.01 mol/kg).
2. Duan-Sun CO2 vs experiment: dos Santos et al. (2021), Chem. Geol.
   582:120442, Table 7 — their new 6 m NaCl / 303.15 K data (a
   "Table 5 source": row "This study", AAD 3.24 % for their own
   model) and their new mixed 3 m NaCl + 1 m Na2SO4 data.
3. Duan-Mao CH4: Duan & Mao (2006), Geochim. Cosmochim. Acta 70,
   3369-3386, Tables 4-8 (calculated m_CH4 grids in pure water and
   1/2/4/6 m NaCl).

Run:
    cd code && python3 -m pytest tests/test_correlations.py -q
"""
import math

import pytest

from bench.core.base import Unsupported
from bench.core.conventions import molality_to_xc_saltfree
from bench.models.correlations import DuanSun2006CO2, DuanMao2006CH4


def mi_nacl(m):
    """6-ion vector (Na, Cl, K, Ca, Mg, SO4) for NaCl at molality m."""
    return [m, m, 0.0, 0.0, 0.0, 0.0]


# =====================================================================
# 1. Duan-Sun CO2 vs the published DUAN column of Chabab 2019 Table 2
# =====================================================================
# (m_NaCl [mol/kg], T [K], P [bar], x_exp, x_DUAN) — salt-free mole
# fractions exactly as printed (calculated values by the Duan et al.
# 2006 model as run by Chabab et al.).
CHABAB_TABLE2 = [
    (1.13, 372.33,  31.148, 0.00390, 0.00445),
    (1.13, 372.31,  60.500, 0.00750, 0.00784),
    (1.13, 372.29, 108.840, 0.01130, 0.01183),
    (1.13, 372.29, 151.920, 0.01360, 0.01411),
    (1.13, 372.25, 191.980, 0.01570, 0.01550),
    (1.13, 323.02,  53.450, 0.01030, 0.01145),
    (1.13, 322.97,  75.550, 0.01290, 0.01418),
    (1.13, 323.03, 100.350, 0.01510, 0.01618),
    (1.13, 323.04, 145.080, 0.01700, 0.01709),
    (1.00, 373.38,  16.983, 0.00237, 0.00254),
    (1.00, 373.37,  32.527, 0.00426, 0.00470),
    (1.00, 373.41,  68.182, 0.00833, 0.00874),
    (3.01, 342.82,  30.391, 0.00441, 0.00419),
    (3.01, 342.81,  72.559, 0.00880, 0.00811),
    (3.01, 342.82, 100.910, 0.01057, 0.00978),
    (3.01, 372.39,  25.556, 0.00292, 0.00277),
    (3.01, 372.42,  71.417, 0.00707, 0.00654),
    (3.01, 372.41, 100.517, 0.00878, 0.00826),
    (3.01, 372.43, 152.433, 0.01141, 0.01034),
    (3.01, 372.45, 199.597, 0.01258, 0.01152),
    (3.01, 372.45, 229.817, 0.01337, 0.01215),
]


@pytest.fixture(scope="module")
def co2():
    return DuanSun2006CO2()


@pytest.fixture(scope="module")
def ch4():
    return DuanMao2006CH4()


@pytest.fixture(scope="module")
def co2_oos():
    """Duan-Sun with its POLICY salinity guard released.

    Since 2026-09-14 the model declines brines above the 4.3 mol/kg
    ionic strength \\citet{DuanSun2003} state (their abstract and
    conclusions).  Three of the checks below deliberately probe the
    EXTRAPOLATION -- 6 m \\ce{NaCl}, and a 3 m \\ce{NaCl} + 1 m
    \\ce{Na2SO4} mixture, both I = 6 -- because how far the
    correlation degrades past its own limit is exactly what they
    were written to pin.  They therefore run in stress mode, which
    is the harness's name for "score this out of domain on purpose"
    (bench/core/scoring.py).  Using the guarded fixture for them
    would test the guard, which
    tests/test_validity_and_refit_axis.py already does.
    """
    m = DuanSun2006CO2()
    m.stress = True
    return m


@pytest.mark.parametrize("ms,T,P,x_exp,x_duan", CHABAB_TABLE2)
def test_duan_sun_vs_chabab2019_table2_points(co2, ms, T, P, x_exp,
                                              x_duan):
    """Reproduce the printed DUAN-column values to <0.6 % (observed
    max transcription-implementation deviation: 0.28 %; the printed
    values carry 3 significant digits)."""
    m = co2.solubility("co2", T, P, mi_nacl(ms))
    x = molality_to_xc_saltfree(m)
    assert x == pytest.approx(x_duan, rel=6e-3)


def test_duan_sun_vs_chabab2019_table2_aad(co2):
    """Chabab 2019 Table 2 prints AAD = 6.92 % for the DUAN model vs
    their measurements; reproduce to +/- 0.5 percentage points."""
    ads = []
    for ms, T, P, x_exp, _ in CHABAB_TABLE2:
        x = molality_to_xc_saltfree(co2.solubility("co2", T, P,
                                                   mi_nacl(ms)))
        ads.append(abs(x - x_exp) / x_exp * 100.0)
    aad = sum(ads) / len(ads)
    assert aad == pytest.approx(6.92, abs=0.5)


# =====================================================================
# 2. Duan-Sun CO2 vs dos Santos 2021 Table 7 experimental data
# =====================================================================
# 6 m NaCl at 303.15 K (P in MPa, m_CO2 in mol/kg water).
DOSSANTOS_NACL6M_303 = [
    (1.55, 0.148), (3.02, 0.270), (5.02, 0.401),
    (10.02, 0.500), (15.06, 0.525), (20.18, 0.543),
]
# Mixed brine 3 m NaCl + 1 m Na2SO4 (ionic strength 6 mol/kg):
# mi = (Na=5, Cl=3, K=0, Ca=0, Mg=0, SO4=1).
DOSSANTOS_MIXED = {
    303.15: [(1.53, 0.140), (3.04, 0.259), (5.03, 0.375),
             (10.02, 0.466), (15.03, 0.483), (20.12, 0.514)],
    323.15: [(1.56, 0.102), (3.04, 0.186), (5.03, 0.284),
             (10.04, 0.416), (15.08, 0.454), (20.07, 0.495)],
    373.15: [(1.54, 0.063), (3.07, 0.123), (5.03, 0.191),
             (10.16, 0.330), (15.10, 0.421), (20.12, 0.476)],
    423.15: [(1.54, 0.044), (3.03, 0.096), (5.04, 0.164),
             (10.01, 0.299), (15.02, 0.405), (20.05, 0.482)],
}
MI_MIXED = [5.0, 3.0, 0.0, 0.0, 0.0, 1.0]


def test_duan_sun_vs_dossantos_nacl_6m(co2_oos):
    """Cross-check vs 6 experimental points from a dos Santos Table 5
    source (their own new 6 m NaCl / 303.15 K measurements).  Duan-Sun
    extrapolated to 6 m: expected deviation ~5-10 % (observed AARE
    7.3 %, max point 10.4 %)."""
    devs = []
    for P_MPa, m_exp in DOSSANTOS_NACL6M_303:
        m = co2_oos.solubility("co2", 303.15, P_MPa * 10.0, mi_nacl(6.0))
        devs.append(abs(m / m_exp - 1.0) * 100.0)
    aare = sum(devs) / len(devs)
    assert aare < 11.0, f"6m NaCl AARE {aare:.2f}% unexpectedly large"
    assert aare > 3.0, (f"6m NaCl AARE {aare:.2f}% suspiciously small "
                        "— check anchors")
    assert max(devs) < 15.0


def test_duan_sun_sulfate_weakness(co2_oos):
    """Qualitative encoding of the documented Duan SO4 deficiency
    (dos Santos 2021 quote, via Sun et al. 2021: AAD 27.33 % for
    CO2 + Na2SO4 over 215 points, from the missing lambda_CO2-SO4).

    dos Santos's Table 6 sources print no individual Na2SO4 points in
    the available PDF, so the check uses the printed SO4-bearing
    points that ARE in the paper: the new mixed 3 m NaCl + 1 m Na2SO4
    data of Table 7.  Duan-Sun systematically over-predicts there
    (observed: +8 to +23 % at 303-323 K; overall AARE 10.2 % vs
    3.1-3.6 % for the dos Santos model)."""
    over_15 = 0
    all_devs = []
    for T, pts in DOSSANTOS_MIXED.items():
        for P_MPa, m_exp in pts:
            m = co2_oos.solubility("co2", T, P_MPa * 10.0, MI_MIXED)
            dev = (m / m_exp - 1.0) * 100.0
            all_devs.append(abs(dev))
            if dev > 15.0:
                over_15 += 1
    # at least a couple of SO4-bearing points off by >15 % (observed 4)
    assert over_15 >= 2
    # and the overall miss is far worse than the ~3.5 % of the
    # SO4-parameterized dos Santos model (observed 10.2 %)
    aare = sum(all_devs) / len(all_devs)
    assert aare > 8.0


def test_duan_sun_mixed_brine_low_T_overprediction(co2_oos):
    """The low-T isotherms of the mixed brine show the largest SO4
    error: every 303.15 K point is over-predicted (observed +12 to
    +21 %)."""
    for P_MPa, m_exp in DOSSANTOS_MIXED[303.15]:
        m = co2_oos.solubility("co2", 303.15, P_MPa * 10.0, MI_MIXED)
        assert m > m_exp


# =====================================================================
# 3. Duan-Mao CH4 vs the paper's own calculated Tables 4-8
# =====================================================================
# (m_NaCl, T [K], P [bar], m_CH4 [mol/kg], rel tol)
# Tolerances: 0.5 % for 5-digit entries (transcription-level), wider
# for entries with only 2 significant digits (P = 1 bar rows) and for
# the 6 m / 423 K point (observed -0.36 %, from the x_H2O/psat
# auxiliary-correlation details of eq. (5)).
DUANMAO_TABLES = [
    # Table 4, pure water
    (0.0, 273.15,    1.0, 0.00247, 0.02),
    (0.0, 303.15,    1.0, 0.00126, 0.02),
    (0.0, 333.15,    1.0, 0.00076, 0.02),
    (0.0, 303.15,  100.0, 0.09719, 0.005),
    (0.0, 333.15,   50.0, 0.04215, 0.005),
    (0.0, 363.15,  200.0, 0.11901, 0.005),
    (0.0, 393.15,   50.0, 0.03972, 0.005),
    (0.0, 423.15,  400.0, 0.25828, 0.005),
    (0.0, 453.15,  500.0, 0.39281, 0.005),
    (0.0, 483.15, 1000.0, 0.81115, 0.005),
    (0.0, 513.15, 1000.0, 1.16823, 0.005),
    (0.0, 573.15,  800.0, 2.10333, 0.005),
    # Table 5, 1 m NaCl
    (1.0, 303.15,  100.0, 0.07402, 0.005),
    (1.0, 393.15,  200.0, 0.10883, 0.005),
    (1.0, 423.15,  200.0, 0.13137, 0.005),
    (1.0, 483.15,  600.0, 0.49233, 0.005),
    # Table 6, 2 m NaCl
    (2.0, 303.15,  100.0, 0.05670, 0.005),
    (2.0, 423.15,  300.0, 0.14722, 0.005),
    # Table 7, 4 m NaCl
    (4.0, 273.15,   50.0, 0.02694, 0.005),
    (4.0, 363.15,  400.0, 0.08053, 0.005),
    # Table 8, 6 m NaCl
    (6.0, 273.15,  100.0, 0.02288, 0.005),
    (6.0, 303.15,  100.0, 0.02074, 0.005),
    (6.0, 363.15,  150.0, 0.03234, 0.005),
    (6.0, 423.15,  400.0, 0.08860, 0.0075),
]


@pytest.mark.parametrize("ms,T,P,m_ref,tol", DUANMAO_TABLES)
def test_duan_mao_vs_paper_tables(ch4, ms, T, P, m_ref, tol):
    m = ch4.solubility("ch4", T, P, mi_nacl(ms))
    assert m == pytest.approx(m_ref, rel=tol)


def test_duan_mao_so4_term_salts_out(ch4):
    """Eq. (15): a Na2SO4 brine must salt out CH4 vs pure water, and
    more than the lambda-only cation count would (the -4*0.0332*mSO4
    term)."""
    T, P = 323.15, 200.0
    m_w = ch4.solubility("ch4", T, P, [0] * 6)
    # 1 m Na2SO4: Na=2, SO4=1
    m_s = ch4.solubility("ch4", T, P, [2.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    assert m_s < m_w
    ratio = m_s / m_w
    # Setschenow-like magnitude: between 0.4 and 0.9 at 1 m Na2SO4
    assert 0.4 < ratio < 0.9


def test_duan_mao_multi_ion_extension(ch4):
    """Sec. 5.1 ion equivalences: a CaCl2 brine at molality m must
    salt out like a 2m-Na (cation-charge-doubled) solution; check the
    exact eq. (15) identity lam-term(Ca, m) == lam-term(Na, 2m) with
    matched Cl."""
    T, P = 353.15, 300.0
    m_ca = ch4.solubility("ch4", T, P, [0.0, 2.0, 0.0, 1.0, 0.0, 0.0])
    m_na = ch4.solubility("ch4", T, P, [2.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    # identical cation factor (2*mCa = mNa = 2) and identical mCl —
    # eq. (15) gives the same activity correction; only the tiny
    # x_H2O difference in y_H2O (eq. 5) separates them.
    assert m_ca == pytest.approx(m_na, rel=2e-3)


# =====================================================================
# 4. Interface contract
# =====================================================================
def test_wrong_gas_raises(co2, ch4):
    with pytest.raises(Unsupported):
        co2.solubility("ch4", 323.15, 100.0, [0] * 6)
    with pytest.raises(Unsupported):
        ch4.solubility("co2", 323.15, 100.0, [0] * 6)
    with pytest.raises(Unsupported):
        co2.solubility("h2", 323.15, 100.0, [0] * 6)


def test_out_of_range_raises(co2, ch4):
    with pytest.raises(Unsupported):
        co2.solubility("co2", 250.0, 100.0, [0] * 6)   # T < 273 K
    with pytest.raises(Unsupported):
        co2.solubility("co2", 373.15, 2500.0, [0] * 6)  # P > 2000 bar
    with pytest.raises(Unsupported):
        ch4.solubility("ch4", 600.0, 100.0, [0] * 6)
    with pytest.raises(Unsupported):
        ch4.solubility("ch4", 323.15, 0.5, [0] * 6)     # P < 1 bar


def test_y_h2o_capability(co2, ch4):
    y1 = co2.y_h2o("co2", 373.15, 100.0, [0] * 6)
    y2 = ch4.y_h2o("ch4", 373.15, 100.0, [0] * 6)
    # water psat(373.15 K) ~ 1.0 bar -> y_H2O ~ 0.01 at 100 bar
    assert 0.005 < y1 < 0.03
    assert 0.005 < y2 < 0.03
    # salt lowers the water content (eq. 5 x_H2O factor)
    y2s = ch4.y_h2o("ch4", 373.15, 100.0, mi_nacl(6.0))
    assert y2s < y2


def test_set_params_reset_roundtrip(co2, ch4):
    for model, key in ((co2, "lam_c1"), (ch4, "lam_c1")):
        pub = model.published_params()
        base = model.solubility(
            "co2" if model is co2 else "ch4", 353.15, 150.0,
            mi_nacl(2.0))
        model.set_params({key: pub[key] * 1.10})
        pert = model.solubility(
            "co2" if model is co2 else "ch4", 353.15, 150.0,
            mi_nacl(2.0))
        assert pert != pytest.approx(base, rel=1e-6)
        model.reset()
        back = model.solubility(
            "co2" if model is co2 else "ch4", 353.15, 150.0,
            mi_nacl(2.0))
        assert back == pytest.approx(base, rel=1e-12)


def test_unknown_param_key_rejected(co2):
    with pytest.raises(KeyError):
        co2.set_params({"nonsense": 1.0})


def test_free_param_spec_consistency(co2, ch4):
    for model in (co2, ch4):
        pub = model.published_params()
        spec = model.free_param_spec()
        assert len(spec) > 0
        for fp in spec:
            assert fp.name in pub
            assert fp.lo <= fp.published <= fp.hi
            assert fp.published == pub[fp.name]


def test_pure_water_sanity(co2):
    """Order-of-magnitude anchor: CO2 in pure water at 323.15 K and
    100 bar is ~1.3 mol/kg (Duan-Sun; cf. Duan & Sun 2003 Fig. 4)."""
    m = co2.solubility("co2", 323.15, 100.0, [0] * 6)
    assert 1.1 < m < 1.5


def test_salting_out_monotone_in_all_cations(co2):
    """Each supported cation salts out CO2 (with its Cl- counterion)."""
    T, P = 353.15, 150.0
    m_w = co2.solubility("co2", T, P, [0] * 6)
    salts = {
        "NaCl":  [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        "KCl":   [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "CaCl2": [0.0, 2.0, 0.0, 1.0, 0.0, 0.0],
        "MgCl2": [0.0, 2.0, 0.0, 0.0, 1.0, 0.0],
    }
    for name, mi in salts.items():
        m_s = co2.solubility("co2", T, P, mi)
        assert m_s < m_w, f"{name} fails to salt out"


# ======================================================= silent-failure guard
class TestCH4VolumeRootRobustness:
    """The DMW-1992b volume solve must cover the correlation's own
    stated validity box, and a solver failure must never masquerade as
    a domain limit.

    Adversarial audit 2026-09-13.  Successive substitution
    ``V <- Z(V) R T / P`` is unconditionally divergent on the dense-gas
    branch: it failed over 38 % of the 273-523 K x 10-2000 bar box
    documented at the top of the module, and the failure was raised as
    ``Unsupported`` -- which ``bench.core.scoring`` records as "outside
    the model's parameterization".  Duan & Mao tabulate m_CH4 at those
    conditions, so the boundary was ours, not the correlation's, and 49
    real database rows were dropped because of it.
    """

    BOX_T = tuple(range(273, 524, 25))
    BOX_P = (10.0, 100.0, 440.0, 689.5, 1034.2, 1379.0, 1785.0, 2000.0)

    def test_validity_box_fully_covered(self):
        from bench.models.correlations.duan_mao_ch4 import (
            _phi_ch4_duan1992_iters)
        failures = []
        for T in self.BOX_T:
            for P in self.BOX_P:
                try:
                    phi, _ = _phi_ch4_duan1992_iters(float(T), P)
                except Exception as exc:
                    failures.append((T, P, type(exc).__name__))
                    continue
                assert math.isfinite(phi) and phi > 0.0, (T, P, phi)
        assert not failures, f"{len(failures)} states uncovered: {failures[:8]}"

    def test_volume_failure_is_never_unsupported(self):
        """A diverging solve is a solver failure (RuntimeError ->
        scoring status 'failed'), never Unsupported ('outside the
        model's parameterization')."""
        from bench.models.correlations import duan_mao_ch4 as dm
        # force the bracket scan to find nothing by handing it a
        # residual with no sign change
        with pytest.raises(RuntimeError):
            dm._volume_root_bisect(300.0, 100.0, lambda vr: 1e9, 1.0)
        with pytest.raises(RuntimeError):
            dm._volume_root_bisect(300.0, 100.0, lambda vr: -1e9, 1.0)

    def test_bisection_agrees_with_successive_substitution(self):
        """Where BOTH paths work they must find the same root, so the
        fallback cannot introduce a discontinuity in the scored surface.
        """
        from bench.models.correlations import duan_mao_ch4 as dm
        checked = 0
        for T in (298.15, 373.15, 423.15, 523.15):
            for P in (50.0, 200.0, 400.0):
                phi_ss, n = dm._phi_ch4_duan1992_iters(T, P)
                if n >= 300:
                    continue                  # SS did not converge here
                a = dm._EOS_A
                alpha, beta, gamma = a[12], a[13], a[14]
                Tr = T / dm._TC_CH4
                Vc = dm._R * dm._TC_CH4 / dm._PC_CH4
                B = a[0] + a[1] / Tr ** 2 + a[2] / Tr ** 3
                C = a[3] + a[4] / Tr ** 2 + a[5] / Tr ** 3
                D = a[6] + a[7] / Tr ** 2 + a[8] / Tr ** 3
                E = a[9] + a[10] / Tr ** 2 + a[11] / Tr ** 3
                F = alpha / Tr ** 3

                def z_of_vr(Vr):
                    return (1.0 + B / Vr + C / Vr ** 2 + D / Vr ** 4
                            + E / Vr ** 5 + F / Vr ** 2
                            * (beta + gamma / Vr ** 2)
                            * math.exp(-gamma / Vr ** 2))

                V_bis = dm._volume_root_bisect(T, P, z_of_vr, Vc)
                # residual of the bisected root
                r = z_of_vr(V_bis / Vc) * dm._R * T / P - V_bis
                assert abs(r) < 1e-9 * V_bis, (T, P, r)
                checked += 1
        assert checked >= 8, f"only {checked} states exercised"

    def test_high_pressure_database_rows_now_evaluate(self):
        """The 689.5 / 1034.2 / 1379 bar CH4 block (Susak 1980) used to
        be reported as outside the model's parameterization."""
        model = DuanMao2006CH4()
        mi = [0.0] * 6
        for T in (298.15, 318.15, 333.15, 348.15, 373.15, 398.15):
            for P in (689.5, 1034.2, 1379.0):
                m = model.solubility("ch4", T, P, mi)
                assert math.isfinite(m) and 0.0 < m < 5.0, (T, P, m)
