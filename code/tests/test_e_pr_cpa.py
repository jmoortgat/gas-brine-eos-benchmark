"""Regression tests for the Mines ParisTech e-PR-CPA implementation.

Every reference number below is transcribed from a published source
(cited inline).  Tolerances are stated per test; where this
implementation is known to deviate from the papers' own claimed
quality (the high-molality salting-out gap documented in the model
docstring), the observed deviation band is encoded explicitly so a
future fix is detected.

Run:
    cd code && python3 -m pytest tests/test_e_pr_cpa.py -q
"""
import math

import pytest

from bench.core.base import NotAvailable, Unsupported
from bench.core.conventions import molality_to_xc_saltfree
from bench.models.e_pr_cpa import EPRCPA

M_W = 0.01801528
N_W = 1.0 / M_W


def mi_nacl(ms):
    return [ms, ms, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def model():
    return EPRCPA()


# ---------------------------------------------------------------------------
# 1. Pure water: Psat and saturated liquid density vs NIST
#    (Chabab 2019 Table 4 reports AAD 1.12% / 1.51% for Tr 0.43-0.99)
# ---------------------------------------------------------------------------
# NIST/IAPWS-95 saturation pressures [bar]
NIST_PSAT = [(323.15, 0.12352), (373.15, 1.0142), (473.15, 15.549),
             (573.15, 85.879)]
# NIST/IAPWS-95 saturated liquid densities [kg/m3]
NIST_RHOL = [(298.15, 997.0), (373.15, 958.4), (473.15, 864.7),
             (573.15, 712.1)]


def test_pure_water_psat(model):
    devs = []
    for T, ref in NIST_PSAT:
        p = model.psat_brine(T, mi_nacl(0.0))
        devs.append(abs(p / ref - 1.0) * 100.0)
    aad = sum(devs) / len(devs)
    # paper claims 1.12%; this implementation lands ~1.3-2.3% low
    # (exp vs exp-1 ambiguity in printed Eq. 30 contributes)
    assert aad < 2.5, f"pure-water Psat AAD {aad:.2f}% (paper: 1.12%)"
    assert max(devs) < 3.0


def test_pure_water_density(model):
    import numpy as np
    from bench.models.e_pr_cpa.model import M_W as MW
    devs = []
    sp = [model._water_species()]
    K = np.zeros((1, 1))
    for T, ref in NIST_RHOL:
        P = model.psat_brine(T, mi_nacl(0.0)) * 1e5 + 1e4
        V = model._volume(T, P, [1.0], sp, K, "liquid")
        devs.append(abs((MW / V) / ref - 1.0) * 100.0)
    aad = sum(devs) / len(devs)
    assert aad < 2.0, f"sat. liquid density AAD {aad:.2f}% (paper: 1.51%)"


# ---------------------------------------------------------------------------
# 2. H2O + NaCl vapor pressure vs Haas (1976), USGS Bulletin 1421-A
#    (values transcribed from the ms-eCPA data file haas1976_vpsat.csv, verified
#    there against the bulletin page images; 0 m column checks against
#    IAPWS-95 to <0.1%).  Chabab 2019 Table 6 claims AAD 1.87% over
#    448 Hubert+Haas points; this implementation: ~2.2% (1 m), ~4.8%
#    (3 m), ~9% (6 m) -- the documented high-molality gap.
# ---------------------------------------------------------------------------
HAAS = {  # molality -> [(T_C, P_bar)]
    1.0: [(100, 0.979), (125, 2.241), (150, 4.597), (175, 8.620),
          (200, 15.019), (225, 24.630), (250, 38.405)],
    3.0: [(100, 0.906), (125, 2.075), (150, 4.257), (175, 7.983),
          (200, 13.907), (225, 22.799), (250, 35.535)],
    6.0: [(100, 0.783), (125, 1.804), (150, 3.719), (175, 7.003),
          (200, 12.242), (225, 20.129), (250, 31.448)],
}


@pytest.mark.parametrize("ms,tol_aad", [(1.0, 3.5), (3.0, 6.0),
                                        (6.0, 12.0)])
def test_psat_brine_haas(model, ms, tol_aad):
    devs = []
    for T_C, ref in HAAS[ms]:
        p = model.psat_brine(T_C + 273.15, mi_nacl(ms))
        devs.append(abs(p / ref - 1.0) * 100.0)
    aad = sum(devs) / len(devs)
    assert aad < tol_aad, (f"Psat AAD at {ms} m: {aad:.2f}% "
                           f"(paper overall claim: 1.87%)")


def test_psat_brine_ordering(model):
    """Vapor-pressure lowering must be monotone in molality."""
    T = 473.15
    p = [model.psat_brine(T, mi_nacl(ms)) for ms in (0.0, 1.0, 3.0, 6.0)]
    assert p[0] > p[1] > p[2] > p[3]


# ---------------------------------------------------------------------------
# 3. Osmotic coefficient of NaCl(aq) at 298.15 K vs Pitzer-Mayorga
#    (J. Phys. Chem. 77 (1973) 2300: beta0=0.0765, beta1=0.2664,
#    Cphi=0.00127, Aphi=0.392; the same source family as Chabab 2019
#    Table 6, which claims AAD 2.02% up to 573 K / 6.24 m).
#    This implementation: AAD ~10% with the documented shape deviation
#    (+12..15% at 1-3 m, -4% at 6 m).
# ---------------------------------------------------------------------------
def pitzer_phi_nacl(ms):
    """Pitzer-Mayorga 1973 osmotic coefficient, NaCl, 25 C."""
    sq = math.sqrt(ms)
    return (1.0 - 0.392 * sq / (1.0 + 1.2 * sq)
            + ms * (0.0765 + 0.2664 * math.exp(-2.0 * sq))
            + ms * ms * 0.00127)


def test_phi_osm_vs_pitzer(model):
    devs = []
    for ms in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
        ph = model.phi_osm(298.15, 1.01325, mi_nacl(ms))
        ref = pitzer_phi_nacl(ms)
        devs.append(abs(ph / ref - 1.0) * 100.0)
    aad = sum(devs) / len(devs)
    # paper claims 2.02%; documented implementation gap ~10%
    assert aad < 12.0, f"phi_osm AAD {aad:.2f}% (paper claim: 2.02%)"
    # dilute limit must follow Debye-Hueckel: phi < 1 and within 2% at
    # 0.01 m (Pitzer: 0.9685)
    ph = model.phi_osm(298.15, 1.01325, mi_nacl(0.01))
    assert abs(ph / pitzer_phi_nacl(0.01) - 1.0) < 0.02


# ---------------------------------------------------------------------------
# 4. CO2 solubility: Chabab 2019 Table 2, e-PR-CPA model column
#    (salt-free mole fraction).  Strictest test: we must match THEIR
#    model, not the data.  The ~1 m subset (12 of 21 points)
#    reproduces to AAD ~2.0% here (0.2-0.9% at 372-373 K; -4.4..-4.7%
#    at 323 K).  The 3.01 m rows carry the documented high-molality
#    gap and are asserted in their observed band separately.
# ---------------------------------------------------------------------------
TABLE2_1M = [  # T_K, P_bar, ms, x_calc(e-PR-CPA), x_exp
    (372.33, 31.148, 1.13, 0.00418, 0.00390),
    (372.31, 60.500, 1.13, 0.00755, 0.00750),
    (372.29, 108.840, 1.13, 0.01174, 0.01130),
    (372.29, 151.920, 1.13, 0.01428, 0.01360),
    (372.25, 191.980, 1.13, 0.01595, 0.01570),
    (323.02, 53.450, 1.13, 0.01122, 0.01030),
    (322.97, 75.550, 1.13, 0.01414, 0.01290),
    (323.03, 100.350, 1.13, 0.01611, 0.01510),
    (323.04, 145.080, 1.13, 0.01761, 0.01700),
    (373.38, 16.983, 1.00, 0.00233, 0.00237),
    (373.37, 32.527, 1.00, 0.00440, 0.00426),
    (373.41, 68.182, 1.00, 0.00843, 0.00833),
]
TABLE2_3M = [  # T_K, P_bar, ms, x_calc(e-PR-CPA)
    (342.82, 30.391, 3.01, 0.00421),
    (342.81, 72.559, 3.01, 0.00840),
    (342.82, 100.910, 3.01, 0.01023),
    (372.39, 25.556, 3.01, 0.00276),
    (372.41, 100.517, 3.01, 0.00864),
    (372.45, 229.817, 3.01, 0.01312),
]


@pytest.fixture(scope="module")
def table2_1m_calc(model):
    out = []
    for T, P, ms, x_cal, x_exp in TABLE2_1M:
        mg = model.solubility("co2", T, P, mi_nacl(ms))
        out.append(molality_to_xc_saltfree(mg))
    return out


def test_co2_table2_model_column(model, table2_1m_calc):
    devs = [abs(x / row[3] - 1.0) * 100.0
            for x, row in zip(table2_1m_calc, TABLE2_1M)]
    aad = sum(devs) / len(devs)
    assert aad < 2.5, (f"AAD vs published e-PR-CPA column {aad:.2f}% "
                       f"(12 pts at ~1 m)")
    # the 372-373 K points individually reproduce to better than 1.5%
    for x, row, d in zip(table2_1m_calc, TABLE2_1M, devs):
        if row[0] > 350.0:
            assert d < 1.5, f"point {row}: {d:.2f}%"


def test_co2_table2_vs_experiment(model, table2_1m_calc):
    """Same 12 points vs the measured values; the paper's model scores
    AAD 4.0% on the full 21-point table."""
    devs = [abs(x / row[4] - 1.0) * 100.0
            for x, row in zip(table2_1m_calc, TABLE2_1M)]
    aad = sum(devs) / len(devs)
    assert aad < 8.0, f"AAD vs Table 2 experiment {aad:.2f}%"


def test_co2_high_molality_documented_gap(model):
    """3.01 m rows: this implementation dissolves 20-35% MORE CO2 than
    the authors' printed model values (documented gap).  Encoded so a
    future resolution of the discrepancy flips this test."""
    devs = []
    for T, P, ms, x_cal in TABLE2_3M:
        mg = model.solubility("co2", T, P, mi_nacl(ms))
        devs.append((molality_to_xc_saltfree(mg) / x_cal - 1.0) * 100.0)
    assert all(d > 5.0 for d in devs), (
        "high-molality gap has shrunk below +5% -- update the model "
        f"docstring and tighten this test (devs: {devs})")
    assert all(d < 40.0 for d in devs), f"gap grew beyond +40%: {devs}"


# ---------------------------------------------------------------------------
# 4b. High-molality validity guard (2026-09 investigation, module
#     docstring "HIGH-MOLALITY VALIDITY GUARD"): the printed gas-ion
#     kij convention inverts to salting-in above ~3 m on the printed
#     Appendix-B formulation (CO2 at 6 m would land +230..+380% vs the
#     Rumpf 1994 / Messabeb 2016 data the authors' own Fig. 12 tracks),
#     so gas-brine equilibrium raises Unsupported above 3.5 mol/kgw
#     instead of returning salting-in.  Brine-only properties are not
#     capped.
# ---------------------------------------------------------------------------
def test_high_molality_guard_raises(model):
    """6 m benchmark rows (Rumpf/Messabeb/Guo region) must score as
    unsupported, not as +300% errors."""
    for gas, ms in (("co2", 4.0), ("co2", 6.0), ("h2", 5.0),
                    ("ch4", 4.0), ("o2", 4.0)):
        with pytest.raises(Unsupported):
            model.solubility(gas, 323.15, 100.0, mi_nacl(ms))
    with pytest.raises(Unsupported):
        model.y_h2o("co2", 323.15, 100.9, mi_nacl(6.0))


def test_guard_boundary_and_brine_uncapped(model):
    """At the cap the flash still works and still salts out vs pure
    water; gas-free brine properties remain available to 6 m."""
    mg35 = model.solubility("co2", 323.15, 100.0, mi_nacl(3.5))
    mg0 = model.solubility("co2", 323.15, 100.0, mi_nacl(0.0))
    assert 0.0 < mg35 < mg0
    assert model.psat_brine(373.15, mi_nacl(6.0)) > 0.0
    assert model.phi_osm(298.15, 1.01325, mi_nacl(6.0)) > 0.5


def test_residual_inversion_documented(model):
    """Below the cap the salting-out already stalls: m_CO2(ms) has its
    documented spurious minimum at 2.5-3.0 m, so m(3.5) > m(2.5) by
    ~10% at 342.8 K / 100 bar.  Encoded so a future fix of the
    electrolyte background (restoring the authors' monotonic
    salting-out to 6 m) flips this test and the guard can be lifted."""
    m25 = model.solubility("co2", 342.82, 100.0, mi_nacl(2.5))
    m35 = model.solubility("co2", 342.82, 100.0, mi_nacl(3.5))
    assert m35 > m25 * 1.02, (
        "salting-out is now monotone through 3.5 m -- the documented "
        "inversion has been resolved; lift MS_MAX_GAS and pin the 6 m "
        f"Messabeb/Rumpf points instead (m25={m25}, m35={m35})")


# ---------------------------------------------------------------------------
# 5. H2: Chabab 2020 Table 8 (x_H2, salt-free mole fraction, generated
#    by their e-PR-CPA) and Table 6 (y_H2O, generated by their
#    e-PR-CPA).  Binary points reproduce to ~0.6%; 1 m to ~3%;
#    >= 3 m carries the documented gap (excluded here).
# ---------------------------------------------------------------------------
H2_TABLE8 = [  # T_K, P_bar, ms, x_H2 (2020 Table 8)
    (323.15, 100.0, 0.0, 0.0012932),
    (323.15, 200.0, 0.0, 0.0024473),
    (373.15, 100.0, 0.0, 0.0014522),
    (373.15, 300.0, 0.0, 0.0039554),
    (323.15, 100.0, 1.0, 0.0009776),
    (373.15, 200.0, 1.0, 0.0020672),
]


def test_h2_solubility_table8(model):
    for T, P, ms, ref in H2_TABLE8:
        mg = model.solubility("h2", T, P, mi_nacl(ms))
        x = mg / (mg + N_W)
        tol = 0.015 if ms == 0.0 else 0.05
        assert abs(x / ref - 1.0) < tol, (
            f"x_H2 at T={T}, P={P}, m={ms}: {x:.7f} vs {ref}")


H2_TABLE6_YW = [  # T_K, P_bar, y_H2O (2020 Table 6)
    (298.15, 50.0, 0.00070370),
    (323.15, 100.0, 0.00140295),
    (373.15, 100.0, 0.01103315),
    (373.15, 200.0, 0.00584155),
    (423.15, 200.0, 0.02756819),
]


def test_h2_y_h2o_table6(model):
    for T, P, ref in H2_TABLE6_YW:
        y = model.y_h2o("h2", T, P, mi_nacl(0.0))
        assert abs(y / ref - 1.0) < 0.02, (
            f"y_H2O at T={T}, P={P}: {y:.7f} vs {ref}")


# ---------------------------------------------------------------------------
# 6. O2 / CH4: anchored to Chabab 2021 Fig. 9 (323 K model curves):
#    in pure water the two curves cross near 10 MPa at x ~ 0.0015,
#    with O2 above CH4 at higher P; salting-out ordering with
#    molality.  (The paper's numeric pseudo-data live in SI Tables
#    S1-S2, not in the article PDF.)
# ---------------------------------------------------------------------------
def test_o2_ch4_fig9_anchors(model):
    x = {}
    for gas in ("o2", "ch4"):
        mg = model.solubility(gas, 323.15, 100.0, mi_nacl(0.0))
        x[gas] = mg / (mg + N_W)
        assert 0.0012 < x[gas] < 0.0019, (
            f"x_{gas}(323 K, 10 MPa) = {x[gas]:.5f}, Fig. 9 ~0.0015")
    # near the crossover O2 and CH4 are within ~15% of each other
    assert abs(x["o2"] / x["ch4"] - 1.0) < 0.15
    # salting-out: 1 m < pure water for both gases
    for gas in ("o2", "ch4"):
        mg1 = model.solubility(gas, 323.15, 100.0, mi_nacl(1.0))
        mg0 = model.solubility(gas, 323.15, 100.0, mi_nacl(0.0))
        assert mg1 < mg0


# ---------------------------------------------------------------------------
# 7. CO2 binary sanity vs experiment (Wiebe-Gaddy 1939 / Hou 2013
#    range values used in the 2019 fit)
# ---------------------------------------------------------------------------
def test_co2_binary(model):
    mg = model.solubility("co2", 323.15, 101.33, mi_nacl(0.0))
    x = mg / (mg + N_W)
    assert abs(x / 0.0207 - 1.0) < 0.05      # Wiebe-Gaddy ~0.0207


# ---------------------------------------------------------------------------
# 8. Interface contract
# ---------------------------------------------------------------------------
def test_unsupported_ions(model):
    with pytest.raises(Unsupported):
        model.solubility("co2", 350.0, 100.0, [0, 1.0, 1.0, 0, 0, 0])
    with pytest.raises(Unsupported):    # KCl
        model.psat_brine(373.15, [0, 0.5, 0.5, 0, 0, 0])
    with pytest.raises(Unsupported):    # charge-unbalanced NaCl
        model.solubility("co2", 350.0, 100.0, [1.0, 0.5, 0, 0, 0, 0])


def test_unsupported_gas(model):
    with pytest.raises(Unsupported):
        model.solubility("n2", 350.0, 100.0, mi_nacl(1.0))


def test_not_available(model):
    # rho_brine became a capability in 2026-09 (never author-validated;
    # rho_validated_by_authors=False, see tests/test_stress_mode.py) --
    # it must now return a finite liquid density, not NotAvailable
    rho = model.rho_brine(350.0, 100.0, mi_nacl(1.0))
    assert math.isfinite(rho) and rho > 0.0
    assert model.rho_validated_by_authors is False
    with pytest.raises(NotAvailable):
        model.dh_sol("co2", 350.0, 10.0, mi_nacl(1.0))


def test_param_roundtrip():
    m = EPRCPA()
    base = m.solubility("co2", 372.33, 31.148, mi_nacl(1.13))
    pub = m.published_params()
    m.set_params({"kij.co2_Na.intercept":
                  pub["kij.co2_Na.intercept"] + 0.5})
    pert = m.solubility("co2", 372.33, 31.148, mi_nacl(1.13))
    assert pert != base
    m.reset()
    back = m.solubility("co2", 372.33, 31.148, mi_nacl(1.13))
    assert abs(back / base - 1.0) < 1e-9
    with pytest.raises(KeyError):
        m.set_params({"no_such_param": 1.0})


def test_free_param_spec():
    m = EPRCPA()
    spec = m.free_param_spec()
    # 2 ions x (m, a0, sigma) + 8 gas-ion pairs x (slope, intercept)
    assert len(spec) == 6 + 16
    pub = m.published_params()
    for fp in spec:
        assert fp.lo < fp.hi
        assert fp.lo <= fp.published <= fp.hi
        assert fp.name in pub
        assert pub[fp.name] == pytest.approx(fp.published)


# ======================================================= silent-failure guard
class TestTrivialSolutionRejected:
    """A converged isofugacity residual is not a phase-equilibrium
    validity test.

    Adversarial audit 2026-09-13.  ``_flash`` gates only on
    ``max|r| < 1e-10``, and K_i = 1 with both "phases" sitting on the
    same volume root satisfies that exactly.  Unguarded, the model
    returned 77.3 mol CO2/kg water at 473.15 K / 1379 bar (x_CO2 = 0.58
    on BOTH sides, K_CO2 = 1.0007, |r| = 7e-11) as a solubility, with a
    16x discontinuity against the 1300 bar point.  These states are
    outside the current database (CO2 rows stop at 430 K), so no shipped
    number moves -- the guard exists so that adding one high-T/high-P
    dataset cannot silently produce a 300x-class number.
    """

    TRIVIAL_STATES = [(473.15, 1379.0), (523.15, 1000.0), (589.0, 600.0)]
    GENUINE_STATES = [(323.15, 100.0), (373.15, 200.0), (423.15, 600.0),
                      (473.15, 1300.0)]

    @pytest.mark.parametrize("T,P", TRIVIAL_STATES)
    def test_trivial_state_raises(self, T, P):
        model = EPRCPA()
        with pytest.raises(RuntimeError, match="trivial solution"):
            model.solubility("co2", T, P, [0.0] * 6)

    @pytest.mark.parametrize("T,P", GENUINE_STATES)
    def test_genuine_split_still_returned(self, T, P):
        model = EPRCPA()
        m = model.solubility("co2", T, P, [0.0] * 6)
        assert math.isfinite(m) and 0.0 < m < 10.0, (T, P, m)

    def test_guard_threshold_has_margin_at_genuine_splits(self):
        """Every accepted split sits far from the rejection threshold,
        so the guard cannot start eating real answers."""
        from bench.models.e_pr_cpa.model import TRIVIAL_LNK
        model = EPRCPA()
        worst = float("inf")
        for T in (298.15, 323.15, 373.15, 423.15):
            for P in (10.0, 100.0, 400.0):
                for ms in (0.0, 1.0, 3.0):
                    try:
                        m_g, y_w = model._flash("co2", T, P, ms)
                    except RuntimeError:
                        continue
                    _, n_l = model._aqueous("co2", ms, m_g)
                    nt = sum(n_l)
                    K_w = y_w / (n_l[0] / nt)
                    K_g = (1.0 - y_w) / (n_l[1] / nt)
                    worst = min(worst, abs(math.log(K_w)),
                                abs(math.log(K_g)))
        assert worst > 5.0 * TRIVIAL_LNK, worst   # 0.709 vs 0.05


class TestInnerLoopCapsRaise:
    """The two fixed-point solves inside the Helmholtz kernel feed their
    result straight into the fugacities, so hitting the iteration cap
    must be a failure, not a last-iterate hand-off.

    Adversarial audit 2026-09-13: both loops previously fell out of
    ``range(N)`` silently.  The association loop is the live risk -- it
    needs 1123 sweeps at the database's coldest row (273.15 K) against a
    2000 cap, and a 20 % increase in the water association energy (well
    inside a refit bracket) exhausts it.
    """

    def test_association_cap_raises(self, monkeypatch):
        import bench.models.e_pr_cpa.model as mod
        model = EPRCPA()
        # a cap of 2 cannot converge a 1e-15 absolute criterion
        monkeypatch.setattr(mod, "ASSOC_MAXITER", 2)
        with pytest.raises(RuntimeError, match="association site "
                                               "fractions did not converge"):
            model.solubility("co2", 323.15, 100.0, [0.0] * 6)

    def test_msa_cap_raises(self, monkeypatch):
        import bench.models.e_pr_cpa.model as mod
        model = EPRCPA()
        monkeypatch.setattr(mod, "MSA_MAXITER", 1)
        monkeypatch.setattr(mod, "MSA_RTOL", 1e-30)
        with pytest.raises(RuntimeError, match="MSA screening length"):
            model.solubility("co2", 323.15, 100.0,
                             [1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_published_parameters_stay_inside_the_caps(self):
        """At the shipped parameters neither cap is reached anywhere in
        the database's (T, P, m) envelope -- the guards are guards."""
        model = EPRCPA()
        for T in (273.15, 298.15, 373.15, 473.15):
            for P in (10.0, 100.0, 400.0):
                for ms in (0.0, 3.0):
                    try:
                        model.solubility("co2", T, P, [ms, ms, 0, 0, 0, 0])
                    except RuntimeError as exc:
                        assert "did not converge" not in str(exc), (T, P, ms)
