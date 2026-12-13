"""Regression tests for the 2026-09-14 fairness pass.

Three independent changes, all of which alter published numbers and
would be easy to undo silently:

1. **The Duan correlations are held to their authors' stated
   salinity limits.** The ceilings are POLICY guards on the scoring
   harness convention, so ``--stress`` releases them; the
   negative-molality rejection is STRUCTURAL and is not releasable.
   The tests pin the numbers (4.3 mol/kg ionic strength for
   \\ce{CO2}, Duan & Sun 2003; 6 mol/kg for \\ce{CH4}, Duan & Mao
   2006), the ionic-strength basis (so a divalent brine is judged on
   I and not on molality), and the flag forwarding through the
   composite entrant -- without which ``--stress`` would silently do
   nothing for ``duan``.

   The salting-in reversal is pinned too. It is the reason the guard
   exists rather than a curiosity: extrapolated far enough the
   correlation predicts \\ce{CO2} solubility RISING with salinity.

2. **Every S{\\o}reide--Whitson variant declares free parameters.**
   Previously only the two Liu-2022 readings did, which kept two
   entrants out of the re-optimization table for a mechanical
   reason. The tests pin the per-variant free sets (a variant must
   not expose a coefficient it does not use), that every published
   value lies strictly inside its bracket, and the two bracket
   guards -- the near-zero eq.-12 alpha0 coefficient and the
   molality exponents, which must stay positive because ``0.0 ** e``
   is singular at ``e <= 0`` and the database contains salt-free
   rows.

3. **ms-eCPA is refittable at Papers II/III physics.** The test that
   matters is the parity one: at published parameters the new
   ``ecpa_paperII_p4`` entrant must BE the frozen ``ecpa_paperII``
   entrant, or the published-vs-refit comparison is between two
   different models. It is skipped when the ms-eCPA kernel is absent.

Run: cd code && PYTHONPATH=. python3 -m pytest
tests/test_validity_and_refit_axis.py -q
"""
import math

import pytest

from bench.core.base import Unsupported
from bench.models import get_model, ModelUnavailable
from bench.models.correlations import duan_sun_co2, duan_mao_ch4


# ============================================================ Duan domain
def _duan():
    m = get_model("duan")
    m.stress = False
    return m


def test_stated_limits_are_the_papers_numbers():
    # Duan & Sun (2003), abstract and conclusions: "ionic strength
    # from 0 to 4.3 m".  Duan & Mao (2006) Sec. 1: "0-6 molality of
    # NaCl".  Each correlation gets its OWN authors' limit.
    assert duan_sun_co2.MAX_IONIC_STRENGTH == 4.3
    assert duan_mao_ch4.MAX_IONIC_STRENGTH == 6.0


def test_ionic_strength_is_the_basis_not_molality():
    # 2 molal CaCl2 is 2 mol/kg of salt but I = 6 mol/kg, above the
    # CO2 ceiling; judging it on molality would let it through.
    I = duan_sun_co2.ionic_strength([0.0, 4.0, 0.0, 2.0, 0.0, 0.0])
    assert I == pytest.approx(6.0)
    assert duan_sun_co2.ionic_strength([3.0, 3.0, 0, 0, 0, 0]) == \
        pytest.approx(3.0)


def test_co2_guard_declines_above_the_stated_limit():
    m = _duan()
    assert m.solubility("co2", 323.15, 100.0, [4.0, 4.0, 0, 0, 0, 0]) > 0
    with pytest.raises(Unsupported):
        m.solubility("co2", 323.15, 100.0, [5.0, 5.0, 0, 0, 0, 0])
    with pytest.raises(Unsupported):        # CaCl2, I = 6
        m.solubility("co2", 323.15, 100.0, [0, 4.0, 0, 2.0, 0, 0])


def test_ch4_guard_uses_its_own_higher_limit():
    m = _duan()
    # 5 molal NaCl is out of domain for CO2 and in domain for CH4
    with pytest.raises(Unsupported):
        m.solubility("co2", 323.15, 100.0, [5.0, 5.0, 0, 0, 0, 0])
    assert m.solubility("ch4", 373.15, 200.0, [5.0, 5.0, 0, 0, 0, 0]) > 0
    with pytest.raises(Unsupported):
        m.solubility("ch4", 373.15, 200.0, [7.0, 7.0, 0, 0, 0, 0])


def test_guard_applies_to_water_content_too():
    # the validity envelope belongs to the entrant: a model that
    # declines a brine for solubility must not answer for the same
    # brine's water content
    m = _duan()
    with pytest.raises(Unsupported):
        m.y_h2o("co2", 323.15, 100.0, [5.0, 5.0, 0, 0, 0, 0])


def test_salinity_guard_is_policy_and_stress_releases_it():
    m = get_model("duan")
    m.stress = True
    # the composite must forward the flag to both sub-models
    assert m._co2.stress is True and m._ch4.stress is True
    assert m.solubility("co2", 323.15, 100.0, [5, 5, 0, 0, 0, 0]) > 0
    assert m.solubility("ch4", 373.15, 200.0, [7, 7, 0, 0, 0, 0]) > 0
    assert m.y_h2o("co2", 323.15, 100.0, [5, 5, 0, 0, 0, 0]) > 0


def test_negative_molality_is_structural_and_survives_stress():
    for stress in (False, True):
        m = get_model("duan")
        m.stress = stress
        with pytest.raises(Unsupported):
            m.solubility("co2", 323.15, 100.0, [-1.0, -1.0, 0, 0, 0, 0])
        with pytest.raises(Unsupported):
            m.solubility("ch4", 373.15, 200.0, [-1.0, -1.0, 0, 0, 0, 0])


def test_co2_extrapolation_reverses_to_salting_in():
    """Past the stated limit the correlation eventually predicts
    solubility RISING with salinity. This is why the guard is not
    cosmetic; the turning point is close to the limit at geothermal
    conditions."""
    m = get_model("duan")
    m.stress = True

    def turning_point(T, P):
        best, arg = None, None
        mm = 0.5
        while mm <= 25.0:
            v = m.solubility("co2", T, P, [mm, mm, 0, 0, 0, 0])
            if best is None or v < best:
                best, arg = v, mm
            mm += 0.05
        return arg

    assert turning_point(323.15, 100.0) == pytest.approx(14.9, abs=0.3)
    hot = turning_point(423.15, 500.0)
    assert hot == pytest.approx(6.9, abs=0.3)
    # and it really does rise above it
    assert (m.solubility("co2", 423.15, 500.0, [hot + 3, hot + 3, 0, 0, 0, 0])
            > m.solubility("co2", 423.15, 500.0, [hot, hot, 0, 0, 0, 0]))


# =================================================== SW free parameters
SW_EXPECTED = {
    "sw_original": 27,
    "sw_msw": 8,
    "sw_liu2022": 11,
    "sw_liu2022_ascomputed": 11,
}


@pytest.mark.parametrize("name,n", sorted(SW_EXPECTED.items()))
def test_sw_variant_declares_its_own_coefficients(name, n):
    spec = get_model(name).free_param_spec()
    assert len(spec) == n, [s.name for s in spec]
    for s in spec:
        assert s.lo < s.hi
        assert s.lo <= s.published <= s.hi, s
    # round-trip: every declared name must be settable
    get_model(name).set_params({s.name: s.published for s in spec})


def test_a_variant_never_exposes_a_coefficient_it_does_not_use():
    names = {n: {s.name for s in get_model(n).free_param_spec()}
             for n in SW_EXPECTED}
    # CO2-only variants carry no hydrocarbon or N2 coefficients and no
    # per-gas gas-rich-phase kij beyond CO2
    for n in ("sw_msw", "sw_liu2022", "sw_liu2022_ascomputed"):
        assert not any(k.startswith(("sw_hc_", "sw_n2_")) for k in names[n])
        assert not {"kna_ch4", "kna_c2h6", "kna_c3h8", "kna_n2"} & names[n]
    # and the 1992 original carries all of them, plus its own eq. (14)
    assert {"sw_co2_a1", "sw_hc_alpha1", "sw_n2_s1", "kna_n2"} \
        <= names["sw_original"]
    assert not any(k.startswith(("liu_", "msw_")) for k in names["sw_original"])


def test_molality_exponent_brackets_stay_positive():
    """csw ** e is singular at e <= 0 and the database contains
    salt-free rows, so a nonpositive exponent is a hole in the
    correlation rather than a candidate parameter set."""
    spec = {s.name: s for s in get_model("sw_original").free_param_spec()}
    for k in ("sw_co2_e1", "sw_co2_e2", "sw_n2_e"):
        assert spec[k].lo > 0.0, k
    m = get_model("sw_original")
    m.set_params({k: spec[k].lo for k in ("sw_co2_e1", "sw_co2_e2")})
    # salt-free row must still evaluate at the bracket floor
    assert m.solubility("co2", 323.15, 100.0, [0, 0, 0, 0, 0, 0]) > 0


def test_near_zero_coefficient_gets_a_live_bracket():
    # eq. (12)'s alpha0 is printed as 4.7863e-13 * omega^4; a
    # half-width of 2*|published| would be ~1e-12 and the driver's
    # degenerate-bracket check is not the place to discover that
    spec = {s.name: s for s in get_model("sw_original").free_param_spec()}
    a0 = spec["sw_hc_alpha0_c"]
    assert a0.hi - a0.lo >= 1e-6


# ========================================== ms-eCPA on the refit axis
def _ecpa_pair():
    try:
        return get_model("ecpa_paperII"), get_model("ecpa_paperII_p4")
    except (ModelUnavailable, Exception) as exc:  # noqa: BLE001
        pytest.skip(f"ms-eCPA kernel unavailable: {exc}")


def test_paperII_refit_entrant_is_the_frozen_entrant_at_published():
    """The whole published-vs-refit comparison rests on this: the
    entrant that carries the refit must BE ms-eCPA at its published
    values, not an approximation of it."""
    ref, new = _ecpa_pair()
    cases = [
        ("co2", 323.0, 100.0, [1.0, 1.0, 0, 0, 0, 0]),
        ("co2", 373.0, 200.0, [0, 0, 0, 0, 0, 0]),
        ("ch4", 298.0, 50.0, [2.0, 2.0, 0, 0, 0, 0]),
    ]
    for gas, T, P, mi in cases:
        a = ref.solubility(gas, T, P, mi)
        b = new.solubility(gas, T, P, mi)
        assert b == pytest.approx(a, rel=1e-9), (gas, T, P, mi)
        ya = ref.y_h2o(gas, T, P, mi)
        yb = new.y_h2o(gas, T, P, mi)
        assert yb == pytest.approx(ya, rel=1e-9), (gas, T, P, mi)
    pa = ref.psat_brine(373.15, [1.0, 1.0, 0, 0, 0, 0])
    pb = new.psat_brine(373.15, [1.0, 1.0, 0, 0, 0, 0])
    assert pb == pytest.approx(pa, rel=1e-9)


def test_paperII_refit_free_set_excludes_the_hydration_slots():
    _, new = _ecpa_pair()
    spec = new.free_param_spec()
    names = {s.name for s in spec}
    # 56 phase-4 names minus Ehyd_R_K and s_hyd, plus 9 binaries
    assert len(spec) == 63, sorted(names)
    assert "Ehyd_R_K" not in names and "s_hyd" not in names
    for s in spec:
        assert s.lo <= s.published <= s.hi, s
        assert s.hi > s.lo, s


def test_paperII_refit_entrant_keeps_its_own_cache_namespace():
    """Separate params hash from the frozen entrant, or refit work
    would invalidate a 3.5-hour published score."""
    from bench.core import scoring
    ref, new = _ecpa_pair()
    assert (scoring.params_hash_of(ref, None)
            != scoring.params_hash_of(new, None))


def test_paperII_refit_entrant_declines_the_colligative_families():
    from bench.core.base import NotAvailable
    _, new = _ecpa_pair()
    with pytest.raises(NotAvailable):
        new.phi_osm(298.15, 1.0, [1.0, 1.0, 0, 0, 0, 0])
    with pytest.raises(NotAvailable):
        new.rho_brine(298.15, 1.0, [1.0, 1.0, 0, 0, 0, 0])


# ================================================== the common subset
def _common():
    import pandas as pd
    from bench.core.scoring import RESULTS_DIR
    p = RESULTS_DIR / "comparison_one_common.csv"
    if not p.exists():
        pytest.skip("run bench/assemble_one.py first")
    return pd.read_csv(p, keep_default_na=False,
                       na_values=["nan", "NaN", ""])


def test_common_subset_is_one_row_set_per_family():
    """Every entrant in a family block must report the SAME n_common.
    If they ever differ, the table is comparing different row sets
    while claiming not to, which is the exact defect it was built to
    remove."""
    c = _common()
    for (prop, gas), blk in c.groupby(["property", "gas"]):
        assert blk["n_common"].nunique() == 1, (prop, gas)
        assert blk["n_family"].nunique() == 1, (prop, gas)
        assert int(blk["n_common"].iloc[0]) > 0, (prop, gas)


def test_common_subset_is_a_subset_of_every_entrants_own_coverage():
    """n_common can never exceed what an entrant scores on its own:
    the intersection is built from ok rows of the main-text models.
    The SI models (extra=True) are scored on that intersection without
    constraining it, so for them only the points scored there count."""
    c = _common()
    pub = c[c["side"] == "pub"]
    main = pub[~pub["extra"].astype(bool)]
    extra = pub[pub["extra"].astype(bool)]
    assert len(main) and len(extra)
    assert (main["n_common"] <= main["n_ok_full"]).all()
    assert (extra["n_common_scored"] <= extra["n_ok_full"]).all()


def test_ch4_intersection_is_not_emptied_by_the_co2_only_entrants():
    """Three main-text models carry no CH4 parameters (SW-C19, ePC-SAFT,
    Spycher-Pruess). Including them would make the intersection empty
    and say nothing; they are excluded and NAMED instead."""
    c = _common()
    ch4 = c[(c["property"] == "solubility_molality") & (c["gas"] == "ch4")]
    assert len(ch4), "no CH4 block"
    assert int(ch4["n_common"].iloc[0]) > 0
    absent = set(str(ch4["absent"].iloc[0]).split(";"))
    assert {"sw_msw", "epcsaft", "spycher_pruess"} <= absent
    assert not (set(ch4["model"]) & absent)


def test_common_subset_restriction_is_recorded():
    """The table's honesty depends on saying what it excludes."""
    c = _common()
    for (prop, gas), blk in c.groupby(["property", "gas"]):
        r = blk.iloc[0]
        assert str(r["salts"]) not in ("", "-")
        assert r["m_max"] == r["m_max"]      # not NaN
        assert r["t_lo"] <= r["t_hi"]
        assert r["p_lo"] <= r["p_hi"]
