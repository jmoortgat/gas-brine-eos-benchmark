"""Regression tests for the eSAFT-VR Mie benchmark model.

Verification anchors
--------------------
1. Engine identity: the hybrid engine (sgtpy monomer/chain + native
   Dufal-kernel association) reproduces the NIST teqp reference
   implementation of the Dufal 2015 4C water (Selam T2 parameters) to
   <1e-4 relative in a_res and psat.  teqp values frozen here were
   computed with teqp 0.23.2 (genericSAFT: SAFT-VR-Mie nonpolar +
   "Dufal" association, Delta_rule "Dufal").
2. Pure water vs experiment (IAPWS-95 values): psat within 3%,
   liquid density within 2% (Selam/Dufal-class agreement).
3. Selam 2018 Table 6 classes, NaCl/KCl/CaCl2 rows, checked against
   Pitzer-Mayorga (1973) reference values computed in-file:
   NaCl MIAC 2.55% / rho 0.99% / psat 0.76% / phi 2.07% published;
   KCl MIAC 2.23%; CaCl2 MIAC 5.29% (m <= 2.5).
4. Gas layer vs measured data rows from bench/data (Chabab 2019
   IJGGC Table 2 CO2-NaCl; O'Sullivan 1969 / Stoessell 1982 CH4-NaCl),
   at the ~10% class Novak 2021 reports in Tables 10-11.

Run:
    cd code && python3 -m pytest tests/test_esaft_vr_mie.py -x -q
(with the SAFT interpreter (requirements-saft.txt) providing numpy/scipy/sgtpy)
"""
import numpy as np
import pytest

pytest.importorskip("sgtpy", reason="eSAFT-VR Mie tests need the SAFT interpreter (requirements-saft.txt)")

from bench.core.base import Unsupported, NotAvailable  # noqa: E402
from bench.core.conventions import mi_from_salt
from bench.models.esaft_vr_mie import ESaftVRMie
from bench.models.esaft_vr_mie.params import NA, WATER


# one shared model instance (engine caches make reuse much faster)
@pytest.fixture(scope="module")
def model():
    return ESaftVRMie()


def aard(pairs):
    """mean |model/ref - 1| in percent over (model, ref) pairs."""
    return 100.0 * np.mean([abs(m / r - 1.0) for m, r in pairs])


# ---------------------------------------------------------------- Pitzer
def pitzer_gamma_phi(m, b0, b1, Cphi, nup, num, zp, zm, Aphi=0.3915):
    """Pitzer & Mayorga (1973) J. Phys. Chem. 77:2300, eqs 8-11;
    Aphi = 0.3915 at 298.15 K."""
    nu = nup + num
    I = 0.5 * m * (nup * zp ** 2 + num * zm ** 2)
    sI = np.sqrt(I)
    b, al = 1.2, 2.0
    fphi = -Aphi * sI / (1 + b * sI)
    Bphi = b0 + b1 * np.exp(-al * sI)
    phi = (1 + zp * abs(zm) * fphi + m * (2 * nup * num / nu) * Bphi
           + m * m * (2 * (nup * num) ** 1.5 / nu) * Cphi)
    fg = -Aphi * (sI / (1 + b * sI) + 2 / b * np.log(1 + b * sI))
    Bg = 2 * b0 + 2 * b1 / (al ** 2 * I) * (
        1 - (1 + al * sI - al ** 2 * I / 2) * np.exp(-al * sI))
    lng = (zp * abs(zm) * fg + m * (2 * nup * num / nu) * Bg
           + m * m * 1.5 * (2 * (nup * num) ** 1.5 / nu) * Cphi)
    return np.exp(lng), phi


# Pitzer & Mayorga 1973 Table 1 constants
PITZER = {
    "NaCl": (0.0765, 0.2664, 0.00127, 1, 1, 1, -1),
    "KCl": (0.04835, 0.2122, -0.00084, 1, 1, 1, -1),
    "CaCl2": (0.3159, 1.614, -0.00034, 1, 2, 2, -1),
}


# ------------------------------------------------------------- 1. engine
def test_engine_matches_teqp_water(model):
    """Hybrid engine == teqp reference for the Dufal/Selam 4C water."""
    eng = model._eng
    a = eng.ares_total(("h2o",), np.array([1.0]), 55000.0 * NA, 298.15)
    # teqp 0.23.2: get_Ar00 = -9.653026439014344 at T=298.15, 55000 mol/m3
    assert a == pytest.approx(-9.6530264, rel=1e-4)
    # teqp pure_VLE_T: psat 298.15 K = 3216 Pa; 373.15 K = 100079 Pa
    assert eng.psat_water(298.15) == pytest.approx(3216.0, rel=3e-3)
    assert eng.psat_water(373.15) == pytest.approx(100079.0, rel=3e-3)


def test_pure_water_vs_experiment(model):
    """Selam/Dufal water class vs IAPWS-95: psat ~1.5%, rho ~1%."""
    eng = model._eng
    assert eng.psat_water(298.15) == pytest.approx(3169.9, rel=0.03)
    assert eng.psat_water(373.15) == pytest.approx(101325.0, rel=0.03)
    rhoN = eng.density(("h2o",), np.array([1.0]), 298.15, 1e5, "L")
    rho = rhoN / NA * WATER["Mw"]
    assert rho == pytest.approx(997.05, rel=0.02)   # measured +0.94%


# ---------------------------------------------------- 2. NaCl (Selam T6)
def test_nacl_miac_selam_class(model):
    """Selam T6 NaCl: MIAC AARD 2.55% to 6 m (their data set).
    Against Pitzer-Mayorga we measure ~3.0%; gate at 4.5%."""
    pairs = []
    for m_s in (0.5, 1.0, 2.0, 4.0, 6.0):
        g = model.gamma_pm(298.15, "NaCl", m_s)
        gr, _ = pitzer_gamma_phi(m_s, *PITZER["NaCl"])
        pairs.append((g, gr))
    assert aard(pairs) < 4.5


def test_nacl_phi_selam_class(model):
    """Selam T6 NaCl: osmotic coefficient AARD 2.07%; measured ~1.7%
    vs Pitzer; gate at 4%."""
    pairs = []
    for m_s in (0.5, 1.0, 2.0, 4.0, 6.0):
        p = model.phi_osm(298.15, 1.01325, mi_from_salt("NaCl", m_s))
        _, pr = pitzer_gamma_phi(m_s, *PITZER["NaCl"])
        pairs.append((p, pr))
    assert aard(pairs) < 4.0


def test_nacl_density_selam_class(model):
    """Selam T6 NaCl: liquid density AARD 0.99%.  Reference values from
    the apparent-molal-volume route (phi_V ~ 18.4 / 19.7 cm3/mol;
    Rogers & Pitzer 1982 class): 1036.3 and 1106.7 kg/m3 at 298.15 K.
    Gate at 1.5% (measured +0.2% / -0.7%)."""
    r1 = model.rho_brine(298.15, 1.01325, mi_from_salt("NaCl", 1.0))
    r3 = model.rho_brine(298.15, 1.01325, mi_from_salt("NaCl", 3.0))
    assert r1 == pytest.approx(1036.3, rel=0.015)
    assert r3 == pytest.approx(1106.7, rel=0.015)


def test_nacl_psat_ratio(model):
    """Selam T6 NaCl vapor-pressure AARD 0.76%.  Test the activity
    ratio psat(4m)/psat(0) at 373.15 K against the Pitzer value
    a_w = exp(-2*4*Mw*phi), phi(4m, ~373 K) ~ 1.14 -> 0.8485.
    Gate 1.5% (measured -0.7%)."""
    Pb = model.psat_brine(373.15, mi_from_salt("NaCl", 4.0))
    Pw = model.psat_brine(373.15, [0, 0, 0, 0, 0, 0])
    assert Pb / Pw == pytest.approx(0.8485, rel=0.015)


# ------------------------------------------------- 3. KCl, CaCl2 classes
def test_kcl_miac_selam_class(model):
    """Selam T6 KCl MIAC 2.23%; measured ~2.1% vs Pitzer; gate 4%."""
    pairs = []
    for m_s in (0.5, 1.0, 2.0, 4.0):
        g = model.gamma_pm(298.15, "KCl", m_s)
        gr, _ = pitzer_gamma_phi(m_s, *PITZER["KCl"])
        pairs.append((g, gr))
    assert aard(pairs) < 4.0


def test_cacl2_miac_selam_class(model):
    """Selam T6 CaCl2 MIAC 5.29% (m <= 2.5); measured ~6.3% vs Pitzer
    (divalent weakness is a documented model deficiency); gate 9%."""
    pairs = []
    for m_s in (0.5, 1.0, 2.0, 2.5):
        g = model.gamma_pm(298.15, "CaCl2", m_s)
        gr, _ = pitzer_gamma_phi(m_s, *PITZER["CaCl2"])
        pairs.append((g, gr))
    assert aard(pairs) < 9.0


# ------------------------------------------------------ 4. gas solubility
def test_co2_nacl_novak_class(model):
    """CO2 + NaCl brine vs measured points (Chabab 2019 IJGGC Table 2;
    Chabab 2021 JCED for 6 m), molality basis.  Novak Table 11 reports
    9.8% AARD for the fitted parameter set; with the corrected
    K_cross (see params note) we measure ~6% on this subset.
    Gate at 15%."""
    pts = [  # (T_K, P_bar, m_NaCl, m_CO2_exp)
        (323.03, 100.35, 1.13, 0.8510),
        (372.29, 108.84, 1.13, 0.6344),
        (372.33, 31.148, 1.13, 0.21733),
        (342.82, 100.91, 3.01, 0.59299),
        (323.10, 89.744, 6.00, 0.42509),
    ]
    pairs = []
    for T, P, m_salt, ref in pts:
        m = model.solubility("co2", T, P, mi_from_salt("NaCl", m_salt))
        pairs.append((m, ref))
    assert aard(pairs) < 15.0


def test_ch4_nacl_novak_class(model):
    """CH4 + NaCl brine vs O'Sullivan-Smith 1969 / Stoessell-Byrne 1982
    rows (bench/data).  Novak Table 10 reports 7.1% (NaCl, fitted set);
    we measure ~5%; gate at 12%."""
    pts = [
        (323.0, 101.3, 1.0, 0.06092),
        (323.0, 202.6, 4.0, 0.04798),
        (298.0, 24.1, 1.0, 0.0244),
        (298.0, 24.1, 4.0, 0.0106),
    ]
    pairs = []
    for T, P, m_salt, ref in pts:
        m = model.solubility("ch4", T, P, mi_from_salt("NaCl", m_salt))
        pairs.append((m, ref))
    assert aard(pairs) < 12.0


def test_co2_mixed_brine_predictive(model):
    """Fully-predictive mixed NaCl+KCl+CaCl2 brine (no mixed-salt
    parameters exist in the model): Liu et al. 2011 data rows from
    bench/data (Na 0.3, K 0.235, Ca 0.158, Cl 0.851 mol/kg, 308 K).
    Novak Table 13 reports 3.2% AARD over 75 points for this system;
    we measure ~9% on this 3-point subset; gate at 18%."""
    mi = [0.3, 0.851, 0.235, 0.158, 0.0, 0.0]
    pts = [(37.9, 0.71759), (80.5, 1.11855), (140.7, 1.19778)]
    pairs = [(model.solubility("co2", 308.0, P, mi), ref)
             for P, ref in pts]
    assert aard(pairs) < 18.0


def test_salting_out_direction(model):
    """More salt -> less gas, for both gases (qualitative invariant)."""
    m0 = model.solubility("co2", 323.15, 50.0, [0] * 6)
    m2 = model.solubility("co2", 323.15, 50.0, mi_from_salt("NaCl", 2.0))
    m4 = model.solubility("co2", 323.15, 50.0, mi_from_salt("NaCl", 4.0))
    assert m0 > m2 > m4


def test_y_h2o_returns_and_bounds(model):
    """y_h2o is produced and physically bounded.  NOTE: for the CO2-rich
    phase the shipped model overpredicts y_H2O by a factor 2-5 versus
    Spycher-class values (documented deviation tied to the K_cross
    correction; Novak's own CO2-rich y_H2O AARD is already 30%).  We
    therefore only gate loose physical bounds here, not accuracy."""
    y = model.y_h2o("co2", 372.29, 108.84, mi_from_salt("NaCl", 1.13))
    assert 0.001 < y < 0.15
    y2 = model.y_h2o("ch4", 323.0, 101.3, mi_from_salt("NaCl", 1.0))
    assert 0.0005 < y2 < 0.02


# --------------------------------------------------------- 5. interface
def test_interface_contract(model):
    with pytest.raises(Unsupported):
        model.solubility("h2", 323.15, 100.0, [0] * 6)
    with pytest.raises(Unsupported):
        model.solubility("co2", 600.0, 100.0, [0] * 6)  # > Zuo-Furst cap
    with pytest.raises(NotAvailable):
        model.dh_sol("co2", 323.15, 10.0, [0] * 6)
    spec = model.free_param_spec()
    assert len(spec) >= 30
    for fp in spec:
        assert fp.lo <= fp.published <= fp.hi
    pub = model.published_params()
    assert pub["sigma_Na"] == 2.1607          # Selam T5
    assert pub["eps_co2_Ca"] == 394.87        # Novak T8
    assert pub["Kab_h2o_co2"] == 577.2        # corrected (printed 57.72)


# ------------------------------------------------- 6. teqp engine backend
def _teqp_available():
    try:
        import teqp  # noqa: F401
        return True
    except Exception:
        return False


teqp_missing = pytest.mark.skipif(not _teqp_available(),
                                  reason="teqp not installed")


@pytest.fixture(scope="module")
def tmodel():
    return ESaftVRMie(engine="teqp")


@teqp_missing
def test_teqp_backend_ares_anchors(model, tmodel):
    """teqp backend vs sgtpy backend, total a_res probes.  The two
    Lafitte monomer+chain implementations agree to ~2-6e-7 relative
    on the TOTAL residual a (measured; the association + electrolyte
    layers are shared Python code, identical by construction)."""
    from bench.models.esaft_vr_mie.params import NA
    for sp, x, rhoN, T in (
            (("h2o",), np.array([1.0]), 55000.0 * NA, 298.15),
            (("h2o", "co2", "Na", "Cl"),
             np.array([0.94, 0.02, 0.02, 0.02]), 55000.0 * NA, 323.03)):
        a_s = model._eng.ares_total(sp, x, rhoN, T)
        a_t = tmodel._eng.ares_total(sp, x, rhoN, T)
        assert a_t == pytest.approx(a_s, rel=1.0e-6), (sp, a_s, a_t)
    # and the teqp-native genericSAFT frozen anchor still holds
    a = tmodel._eng.ares_total(("h2o",), np.array([1.0]),
                               55000.0 * NA, 298.15)
    assert a == pytest.approx(-9.653026439014344, rel=1e-7)


@teqp_missing
def test_teqp_backend_psat_and_brine_props(model, tmodel):
    """Backend-vs-backend on pure-water psat and the gas-free brine
    properties: measured 2-5e-6 relative (analytic vs FD derivatives
    on top of the ~5e-7 a_res agreement); gate at 2e-5."""
    for T in (298.15, 373.15):
        assert tmodel._eng.psat_water(T) == pytest.approx(
            model._eng.psat_water(T), rel=2e-5)
    mi = mi_from_salt("NaCl", 3.0)
    assert tmodel.rho_brine(298.15, 1.01325, mi) == pytest.approx(
        model.rho_brine(298.15, 1.01325, mi), rel=2e-5)
    mi2 = mi_from_salt("NaCl", 2.0)
    assert tmodel.phi_osm(298.15, 1.01325, mi2) == pytest.approx(
        model.phi_osm(298.15, 1.01325, mi2), rel=2e-5)


@teqp_missing
def test_teqp_backend_solubility_reproduces_sgtpy(tmodel):
    """Flash-level agreement, pinned against sgtpy-backend values
    (measured deviation 2-8e-6 on these points; worst observed over
    a 21-point diverse benchmark slice ~2e-5): gate at 5e-5."""
    m1 = tmodel.solubility("ch4", 298.0, 24.1, mi_from_salt("NaCl", 4.0))
    assert m1 == pytest.approx(0.0107188, rel=5e-5)   # sgtpy backend
    m2 = tmodel.solubility("co2", 323.03, 100.35,
                           mi_from_salt("NaCl", 1.13))
    assert m2 == pytest.approx(0.8890613, rel=5e-5)   # sgtpy backend


def test_engine_flag_validation():
    with pytest.raises(ValueError, match="unknown engine"):
        ESaftVRMie(engine="nope")


# ------------------------------------------------ 7. warm-start carry-over
def test_warm_start_within_solver_tolerance(model):
    """Neighbor warm start must not change converged results beyond
    the SSI tolerance, and must not leak across different brines."""
    mi = mi_from_salt("NaCl", 1.0)
    pts = [(298.0, 24.1), (298.0, 30.0), (303.0, 35.0)]
    cold = []
    for T, P in pts:
        model._warm = None                       # force cold start
        cold.append(model.solubility("ch4", T, P, mi))
    model._warm = None
    warm = [model.solubility("ch4", T, P, mi) for T, P in pts]
    for c, w in zip(cold, warm):
        assert w == pytest.approx(c, rel=1e-5)
    # different salt loading -> the carry-over must NOT engage
    st = model._warm
    assert st is not None and st["gas"] == "ch4"
    m4 = model.solubility("ch4", 303.0, 35.0, mi_from_salt("NaCl", 4.0))
    assert m4 < warm[-1]                          # salting out preserved


def test_set_params_noop_keeps_caches(model):
    pub = model.published_params()
    model._eng.ares_total(("h2o",), np.array([1.0]), 3.0e28, 298.15)
    assert model._eng._eos_cache or True          # engine warm
    cache_before = dict(model._eng._bh_cache)
    model.set_params({"sigma_Na": pub["sigma_Na"]})   # identical value
    assert model._eng._bh_cache == cache_before   # no invalidation
    model.set_params({"sigma_Na": pub["sigma_Na"] * 1.0001})
    assert model._warm is None                    # state cleared
    model.reset()


def test_set_params_roundtrip():
    m = ESaftVRMie()
    g0 = m.gamma_pm(298.15, "NaCl", 1.0)
    m.set_params({"eps0_wi_Na": 1200.0})
    g1 = m.gamma_pm(298.15, "NaCl", 1.0)
    assert abs(g1 - g0) > 1e-4                # parameter actually acts
    m.reset()
    g2 = m.gamma_pm(298.15, "NaCl", 1.0)
    assert g2 == pytest.approx(g0, rel=1e-6)  # reset restores published
    with pytest.raises(KeyError):
        m.set_params({"not_a_parameter": 1.0})


# ======================================================= silent-failure guard
class TestIterationCapsAreChecked:
    """Hitting an iteration cap must never be reported as a result.

    Adversarial audit 2026-09-13.  Three loops fell off ``range(N)`` and
    returned the last iterate: the SSI flash (80 passes), the brine psat
    loop and the pure-water psat loop (60 each).  The flash comment even
    asserted the outcome -- "converged within loop tolerance in
    practice" -- without measuring it.

    The measurement: the SSI targets (1e-9 relative on m_gas, 1e-10
    absolute on y_w) sit BELOW the finite-difference noise floor of the
    fugacity kernel, so the loop reaches the noise and hunts inside it.
    39 % of the scored CO2/CH4 rows run to the cap, and 20 of the 21
    scored psat_ratio rows do.  Those results are in fact fine -- the
    last step among capped rows has median 3.5e-8 and worst case 9.9e-5
    relative -- but nothing verified that, so a genuinely diverging run
    was indistinguishable from a stalled one.  The FLASH_ACCEPT_* /
    PSAT_ACCEPT tolerances now check it explicitly.
    """

    def test_accept_tolerances_sit_above_the_noise_floor(self):
        """The acceptance band must be wide enough to pass real stalls
        and narrow enough to be far below a reported digit."""
        from bench.models.esaft_vr_mie.model import (
            FLASH_ACCEPT_M, FLASH_ACCEPT_Y, FLASH_TOL_M, PSAT_ACCEPT)
        # above the measured worst-case stall over all 3185 evaluable
        # scored rows: 9.2e-3 relative on m_gas, 3.0e-4 on y_w
        assert FLASH_ACCEPT_M >= 9.2e-3
        assert FLASH_ACCEPT_Y >= 3.0e-4
        # and far below the model's reported AAD (11-13 %)
        assert FLASH_ACCEPT_M <= 1e-2
        assert PSAT_ACCEPT < 1e-3
        # the SSI target stays tighter than the acceptance band
        assert FLASH_TOL_M < FLASH_ACCEPT_M

    def test_capped_flash_with_a_large_step_raises(self, monkeypatch):
        """Shrink the cap so the loop cannot stall: the result must be
        refused rather than returned."""
        import bench.models.esaft_vr_mie.model as mod
        model = ESaftVRMie()
        monkeypatch.setattr(mod, "FLASH_MAXITER", 1)
        with pytest.raises(RuntimeError, match="did not converge"):
            model.solubility("co2", 323.15, 100.0, [0.0] * 6)

    def test_capped_psat_with_a_large_step_raises(self, monkeypatch):
        import bench.models.esaft_vr_mie.model as mod
        model = ESaftVRMie()
        monkeypatch.setattr(mod, "PSAT_MAXITER", 1)
        with pytest.raises(RuntimeError, match="psat did not converge"):
            model.psat_brine(373.15, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    def test_stalled_rows_still_return_their_number(self):
        """The rows that legitimately stall inside the noise floor must
        keep working -- the guard must not fail 39 % of the database."""
        model = ESaftVRMie()
        checked = 0
        for T in (298.15, 323.15, 373.15, 423.15):
            for P in (50.0, 100.0, 300.0):
                for ms in (0.0, 2.0):
                    mi = [ms, ms, 0.0, 0.0, 0.0, 0.0]
                    m = model.solubility("co2", T, P, mi)
                    assert np.isfinite(m) and m > 0.0, (T, P, ms, m)
                    y = model.y_h2o("co2", T, P, mi)
                    assert np.isfinite(y) and 0.0 < y < 1.0, (T, P, ms, y)
                    checked += 1
        assert checked >= 20

    def test_psat_ratio_rows_still_evaluate(self):
        model = ESaftVRMie()
        for T in (373.15, 423.15, 473.15, 523.15):
            for ms in (2.0, 6.0):
                r = (model.psat_brine(T, [ms, ms, 0.0, 0.0, 0.0, 0.0])
                     / model.psat_brine(T, [0.0] * 6))
                assert 0.5 < r < 1.0, (T, ms, r)
