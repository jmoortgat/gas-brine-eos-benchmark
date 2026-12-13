"""Regression tests for the Soreide-Whitson model family.

Published anchors encoded here:

1. Chabab et al. 2019 (IJGGC 91:102825) Table 2: 21 measured
   CO2 + H2O + NaCl points (1.0-3.01 mol/kg, 323-372 K, 17-230 bar)
   with the paper's own m-SW calculated values and AAD = 4.45 %.
2. Liu et al. 2022 (Geothermics 105:102544) Tables A1-A10: all 206
   exp/cal points, overall AAD = 3.77 % (their Table 4).

Liu et al. defect (documented by test_liu_published_table2_is_defective):
the coefficients printed in their Table 2 do NOT reproduce their own
appendix; the reverse-engineered coefficient set shipped as
``LIU2022_COEFS_AS_COMPUTED`` does.  See the model docstring.
"""
import math

import pytest

from bench.core.base import NotAvailable, Unsupported
from bench.core.conventions import (M_W, mi_from_salt,
                                    molality_to_xc_saltfree)
from bench.models.soreide_whitson import (
    LIU2022_COEFS_PUBLISHED,
    SoreideWhitsonLiu2022,
    SoreideWhitsonLiu2022AsComputed,
    SoreideWhitsonMSW,
    SoreideWhitsonOriginal,
)
from bench.models.soreide_whitson.liu2022_appendix import LIU_A

# ---------------------------------------------------------------- helpers


def x_saltfree(model, gas, T_K, P_bar, ms):
    m = model.solubility(gas, T_K, P_bar, mi_from_salt("NaCl", ms))
    return molality_to_xc_saltfree(m)


# Chabab et al. 2019 Table 2: (ms, T_K, P_bar, x_exp, x_mSW_cal, AD_pct)
CHABAB_T2 = [
    (1.13, 372.33, 31.148, 0.00390, 0.00414, 6.08),
    (1.13, 372.31, 60.500, 0.00750, 0.00755, 0.73),
    (1.13, 372.29, 108.840, 0.01130, 0.01190, 5.34),
    (1.13, 372.29, 151.920, 0.01360, 0.01461, 7.45),
    (1.13, 372.25, 191.980, 0.01570, 0.01644, 4.73),
    (1.13, 323.02, 53.450, 0.01030, 0.01088, 5.59),
    (1.13, 322.97, 75.550, 0.01290, 0.01384, 7.32),
    (1.13, 323.03, 100.350, 0.01510, 0.01591, 5.36),
    (1.13, 323.04, 145.080, 0.01700, 0.01756, 3.28),
    (1.00, 373.38, 16.983, 0.00237, 0.00230, 3.07),
    (1.00, 373.37, 32.527, 0.00426, 0.00436, 2.56),
    (1.00, 373.41, 68.182, 0.00833, 0.00847, 1.70),
    (3.01, 342.82, 30.391, 0.00441, 0.00405, 8.18),
    (3.01, 342.81, 72.559, 0.00880, 0.00829, 5.83),
    (3.01, 342.82, 100.910, 0.01057, 0.01021, 3.44),
    (3.01, 372.39, 25.556, 0.00292, 0.00264, 9.44),
    (3.01, 372.42, 71.417, 0.00707, 0.00661, 6.46),
    (3.01, 372.41, 100.517, 0.00878, 0.00854, 2.71),
    (3.01, 372.43, 152.433, 0.01141, 0.01102, 3.42),
    (3.01, 372.45, 199.597, 0.01258, 0.01254, 0.32),
    (3.01, 372.45, 229.817, 0.01337, 0.01330, 0.52),
]

# Liu et al. 2022 spanning subset (2 points per appendix isotherm,
# 313-433 K, 1-6 mol/kg, 3.4-30 MPa); every point reproduced within
# 1 % by the as-computed coefficient set at authoring time.
LIU_SPAN = [
    (313, 4, 5.98, 0.00859), (313, 4, 5.09, 0.00771),
    (323, 1, 15.06, 0.01798), (323, 1, 15.00, 0.01797),
    (333, 1, 20.00, 0.01880), (333, 1, 19.94, 0.01883),
    (353, 3, 20.00, 0.01242), (353, 3, 30.00, 0.01392),
    (363, 1, 19.93, 0.01684), (363, 4, 19.92, 0.01078),
    (373, 5, 10.00, 0.00650), (393, 4, 7.65, 0.00519),
    (393, 4, 9.33, 0.00608), (413, 1, 20.00, 0.01680),
    (423, 2, 4.97, 0.00424), (423, 4, 9.97, 0.00621),
    (433, 6, 3.40, 0.00187), (433, 6, 6.62, 0.00369),
]


# ------------------------------------------------- Chabab 2019 m-SW anchor
class TestMSWChabab2019:
    def test_per_point_vs_printed_msw_calculations(self):
        """Each Table 2 m-SW calculated value reproduced to <0.5 %."""
        model = SoreideWhitsonMSW()
        for (ms, T, P, x_exp, x_cal, ad) in CHABAB_T2:
            x = x_saltfree(model, "co2", T, P, ms)
            assert abs(x - x_cal) / x_cal < 0.005, (ms, T, P, x, x_cal)

    def test_aad_vs_measured_matches_published_445(self):
        """AAD over the 21 blind points: paper reports 4.45 %."""
        model = SoreideWhitsonMSW()
        devs = [abs(x_saltfree(model, "co2", T, P, ms) - x_exp) / x_exp
                for (ms, T, P, x_exp, _, _) in CHABAB_T2]
        aad = 100.0 * sum(devs) / len(devs)
        assert abs(aad - 4.45) < 1.0, aad     # we obtain 4.51 %

    def test_per_point_ad_column_consistency(self):
        """Our per-point ADs track the printed AD column (<=0.6 pp)."""
        model = SoreideWhitsonMSW()
        for (ms, T, P, x_exp, _, ad) in CHABAB_T2:
            x = x_saltfree(model, "co2", T, P, ms)
            ours = 100.0 * abs(x - x_exp) / x_exp
            assert abs(ours - ad) < 0.6, (ms, T, P, ours, ad)


# ------------------------------------------------- Liu 2022 anchor
class TestLiu2022:
    def test_spanning_points_vs_cal_column(self):
        """>=12 points across Tables A1-A10 within ~1 % of 'cal'
        (as-computed coefficient set; tolerance 1.25 %)."""
        model = SoreideWhitsonLiu2022AsComputed()
        assert len(LIU_SPAN) >= 12
        for (T, cs, P_MPa, x_cal) in LIU_SPAN:
            x = x_saltfree(model, "co2", T, P_MPa * 10.0, cs)
            assert abs(x - x_cal) / x_cal < 0.0125, (T, cs, P_MPa, x, x_cal)

    def test_full_206_point_aad(self):
        """206-point AAD vs experiment ~3.77 % (their Table 4); the
        as-computed set delivers 3.98 %.  Also require the model to
        track their own cal column to <2 % on average."""
        model = SoreideWhitsonLiu2022AsComputed()
        d_exp, d_cal = [], []
        for (T, cs, P_MPa, x_exp, x_cal, ad) in LIU_A:
            x = x_saltfree(model, "co2", T, P_MPa * 10.0, cs)
            d_exp.append(abs(x - x_exp) / x_exp)
            d_cal.append(abs(x - x_cal) / x_cal)
        aad_exp = 100.0 * sum(d_exp) / len(d_exp)
        aad_cal = 100.0 * sum(d_cal) / len(d_cal)
        assert 3.3 < aad_exp < 4.6, aad_exp   # 3.98 at authoring time
        assert aad_cal < 2.0, aad_cal         # 1.59 at authoring time

    def test_liu_published_table2_is_defective(self):
        """LITERATURE DEFECT (pinned): the coefficients printed in Liu
        et al. 2022 Table 2 give ~17.5 % AAD against their own
        experimental column instead of the claimed 3.77 %."""
        model = SoreideWhitsonLiu2022()
        devs = [abs(x_saltfree(model, "co2", T, P_MPa * 10.0, cs)
                    - x_exp) / x_exp
                for (T, cs, P_MPa, x_exp, x_cal, ad) in LIU_A]
        aad = 100.0 * sum(devs) / len(devs)
        assert 12.0 < aad < 25.0, aad         # 17.53 at authoring time
        assert aad > 3.0 * 3.77

    def test_liu_variant_is_co2_only(self):
        model = SoreideWhitsonLiu2022()
        with pytest.raises(Unsupported):
            model.solubility("ch4", 350.0, 100.0, [0.0] * 6)


# ------------------------------------------------- original SW 1992
class TestOriginalSW:
    def test_co2_pure_water_magnitude(self):
        """323.15 K, 100 bar: measured x_CO2 ~0.020 (Wiebe & Gaddy
        lineage); original SW is known to sit slightly low.  Window
        0.015-0.023 (we obtain 0.0183)."""
        model = SoreideWhitsonOriginal()
        x = x_saltfree(model, "co2", 323.15, 100.0, 0.0)
        assert 0.015 < x < 0.023, x

    def test_co2_salting_out_monotonic(self):
        model = SoreideWhitsonOriginal()
        ms = [0.0, 2.0, 4.0, 6.0]
        sols = [model.solubility("co2", 323.15, 100.0,
                                 mi_from_salt("NaCl", m)) for m in ms]
        assert all(a > b for a, b in zip(sols, sols[1:])), sols

    def test_co2_high_molality_underestimates_vs_msw(self):
        """Documented SW weakness (Yan et al. 2011; Chabab 2019 Fig 10):
        original kij underestimates CO2 solubility at high molality
        relative to the refitted m-SW."""
        orig = SoreideWhitsonOriginal()
        msw = SoreideWhitsonMSW()
        mi = mi_from_salt("NaCl", 6.0)
        assert (orig.solubility("co2", 313.15, 100.0, mi)
                < msw.solubility("co2", 313.15, 100.0, mi))

    def test_ch4_pure_water_magnitude(self):
        """313.15 K, 100 bar: Duan & Mao 2006 gives 0.087 mol/kg;
        original SW sits ~10-15 % low (we obtain 0.0753).  Window
        0.06-0.10 mol/kg."""
        model = SoreideWhitsonOriginal()
        m = model.solubility("ch4", 313.15, 100.0, [0.0] * 6)
        assert 0.06 < m < 0.10, m

    def test_ch4_salting_out_monotonic(self):
        model = SoreideWhitsonOriginal()
        sols = [model.solubility("ch4", 353.15, 200.0,
                                 mi_from_salt("NaCl", m))
                for m in (0.0, 2.0, 4.0)]
        assert sols[0] > sols[1] > sols[2], sols

    def test_n2_pure_water_magnitude(self):
        """323.15 K, 100 bar: N2 solubility ~0.05-0.06 mol/kg
        (O'Sullivan-type magnitude); we obtain 0.049."""
        model = SoreideWhitsonOriginal()
        m = model.solubility("n2", 323.15, 100.0, [0.0] * 6)
        assert 0.03 < m < 0.08, m

    def test_c2h6_and_c3h8_are_carried(self):
        """SW 1992 eq. (12) is generic in the hydrocarbon's acentric
        factor and reduced temperature ("developed for methane, ethane,
        propane and n-butane"), and Table 5 gives kij_NA = 0.4920 (C2)
        and 0.5525 (C3).  Both gases are therefore part of the ORIGINAL
        parameterization, not an extrapolation of ours."""
        model = SoreideWhitsonOriginal()
        m_c2 = model.solubility("c2h6", 323.15, 100.0, [0.0] * 6)
        m_c3 = model.solubility("c3h8", 323.15, 100.0, [0.0] * 6)
        # ethane is the more soluble of the two at these conditions
        assert 0.01 < m_c3 < m_c2 < 0.10, (m_c2, m_c3)
        assert model._p["kna_c2h6"] == 0.4920
        assert model._p["kna_c3h8"] == 0.5525

    def test_table3_critical_constants_are_used(self):
        """The 1992 correlations were regressed with the paper's own
        Table 3 constants; eq. (11)'s A0 = 1.1120 - 1.7369 w^-0.1 is
        very sensitive to w for the light gases, so the variant must
        not silently pick up modern reference-EoS values."""
        model = SoreideWhitsonOriginal()
        assert model._gc["ch4"] == (190.6, 46.0e5, 0.0108)
        assert model._gc["n2"] == (126.1, 34.0e5, 0.0403)
        assert model._gc["co2"] == (304.2, 73.8e5, 0.2273)
        assert model._h2o == (647.3, 221.2e5)
        # ... while the kij-refit variants keep the constants their own
        # papers use (pinned by the Chabab Table 2 reproduction above)
        assert SoreideWhitsonMSW()._h2o == (647.096, 220.64e5)

    def test_eq12_salinity_coefficients_are_the_1992_print(self):
        """SW 1992 Table 2: alpha0 = 4.7863e-13 w^4 (numerically nil),
        alpha1 = 1.4380e-2, alpha2 = 2.1547e-3.  The Whitson & Brule /
        neqsim triple (0.017407, 0.033516, 0.011478) that this model
        used before the 2026-09 primary-source audit is NOT the printed
        set and fits the CH4/brine data worse; see the model docstring."""
        p = SoreideWhitsonOriginal().published_params()
        assert p["sw_hc_alpha0_c"] == 4.7863e-13
        assert p["sw_hc_alpha1"] == 1.4380e-2
        assert p["sw_hc_alpha2"] == 2.1547e-3
        # the A0 salinity group is numerically switched off for every
        # hydrocarbon the paper covers
        assert p["sw_hc_alpha0_c"] * 0.0108 ** 4 < 1e-18

    def test_eq13_n2_reproduces_paper_figure6(self):
        """SW 1992 eq. (13) is printed with 0.25587 as the leading
        salinity coefficient; it must be 0.025587.  Arbitration: the
        paper's own Fig. 6 plots the 4.0 m N2 curve at kij ~ -0.51 at
        25 C and ~ -0.10 at 125 C on an axis bottoming out at -0.7.
        As printed the same points would be -1.65 and -1.21."""
        model = SoreideWhitsonOriginal()
        k25 = model._kij_aq("n2", 298.15, 4.0)
        k125 = model._kij_aq("n2", 398.15, 4.0)
        assert -0.56 < k25 < -0.49, k25      # Fig. 6 reads -0.51
        assert -0.14 < k125 < -0.06, k125    # Fig. 6 reads -0.10
        as_printed = (-1.70235 * (1 + 0.25587 * 4.0 ** 0.75)
                      + 0.44338 * (1 + 0.08126 * 4.0 ** 0.75)
                      * 298.15 / 126.1)
        assert as_printed < -1.5, as_printed  # off the bottom of Fig. 6

    def test_table5_non_aqueous_kij_are_verbatim(self):
        """SW 1992 Table 5, and it is constant in T and in salinity."""
        model = SoreideWhitsonOriginal()
        for gas, k in (("ch4", 0.4850), ("c2h6", 0.4920),
                       ("c3h8", 0.5525), ("n2", 0.4778), ("co2", 0.1896)):
            assert model._kij_na(gas, 300.0) == k
            assert model._kij_na(gas, 500.0) == k

    def test_y_h2o_reasonable(self):
        """Water content of the CO2-rich phase at 372.4 K, 229.8 bar
        (Chabab conditions): a few mole percent."""
        model = SoreideWhitsonMSW()
        y = model.y_h2o("co2", 372.45, 229.817, mi_from_salt("NaCl", 3.01))
        assert 0.005 < y < 0.05, y
        y_ch4 = SoreideWhitsonOriginal().y_h2o("ch4", 313.15, 100.0,
                                               [0.0] * 6)
        assert 0.0 < y_ch4 < 0.01, y_ch4


# ------------------------------------------------- brine Psat capability
class TestPsatBrine:
    def test_pure_water_psat(self):
        """PR + SW alpha vs IAPWS steam-table values: 1.0142 bar at
        373.15 K, 15.55 bar at 473.15 K (NIST WebBook)."""
        model = SoreideWhitsonOriginal()
        p100 = model.psat_brine(373.15, [0.0] * 6)
        assert abs(p100 - 1.0142) / 1.0142 < 0.02, p100
        p200 = model.psat_brine(473.15, [0.0] * 6)
        assert abs(p200 - 15.55) / 15.55 < 0.02, p200

    def test_brine_vapor_pressure_lowering(self):
        """6 m NaCl at 373.15 K: water activity ~0.78 (Haas 1976 /
        Hamer-Wu lineage), so Psat_brine/Psat_water in [0.72, 0.85]."""
        model = SoreideWhitsonOriginal()
        r = (model.psat_brine(373.15, mi_from_salt("NaCl", 6.0))
             / model.psat_brine(373.15, [0.0] * 6))
        assert 0.72 < r < 0.85, r


# ------------------------------------------------- interface contract
class TestInterface:
    def test_unsupported_ions(self):
        model = SoreideWhitsonOriginal()
        with pytest.raises(Unsupported):
            model.solubility("co2", 350.0, 100.0, mi_from_salt("KCl", 1.0))
        with pytest.raises(Unsupported):
            model.solubility("co2", 350.0, 100.0,
                             mi_from_salt("CaCl2", 1.0))
        with pytest.raises(Unsupported):   # Na/Cl imbalance
            model.solubility("co2", 350.0, 100.0,
                             [1.0, 0.5, 0, 0, 0, 0])

    def test_unsupported_gases(self):
        model = SoreideWhitsonOriginal()
        for gas in ("h2", "o2"):
            with pytest.raises(Unsupported):
                model.solubility(gas, 350.0, 100.0, [0.0] * 6)

    def test_not_available_properties(self):
        model = SoreideWhitsonOriginal()
        # rho_brine became a capability in 2026-09 (never author-
        # validated, untranslated-PR light bias; see
        # tests/test_stress_mode.py) -- finite density, not NotAvailable
        rho = model.rho_brine(350.0, 100.0, [0.0] * 6)
        assert rho > 0.0
        assert model.rho_validated_by_authors is False
        with pytest.raises(NotAvailable):
            model.phi_osm(350.0, 100.0, [0.0] * 6)

    def test_free_param_spec_liu(self):
        model = SoreideWhitsonLiu2022()
        spec = {fp.name: fp for fp in model.free_param_spec()}
        for key, val in LIU2022_COEFS_PUBLISHED.items():
            assert key in spec
            fp = spec[key]
            assert fp.published == val
            assert fp.lo < val < fp.hi
        assert "kna_co2" in spec
        # The 1992 original used to declare NO free parameters, which
        # is why it had no re-optimized column. Since 2026-09-14 it
        # declares its own eq. (11)-(14) and Table-5 coefficients and
        # nothing from the later re-parameterizations; the per-variant
        # free sets are pinned in tests/test_validity_and_refit_axis.py.
        orig = {fp.name for fp
                in SoreideWhitsonOriginal().free_param_spec()}
        assert orig and not (orig & set(LIU2022_COEFS_PUBLISHED))

    def test_set_params_roundtrip_and_reset(self):
        model = SoreideWhitsonLiu2022()
        base = x_saltfree(model, "co2", 353.0, 100.0, 2.0)
        # liu_g is a strongly nonlinear lever (published 6.596): values
        # below ~6.3 drive the flash off the physical branch and it now
        # raises rather than returning the clamp artifact it used to.
        # 6.8 is a genuine, converged, different answer.
        model.set_params({"liu_g": 6.8})
        assert x_saltfree(model, "co2", 353.0, 100.0, 2.0) != base
        model.reset()
        assert x_saltfree(model, "co2", 353.0, 100.0, 2.0) == pytest.approx(
            base, rel=1e-10)
        with pytest.raises(KeyError):
            model.set_params({"not_a_param": 1.0})

    def test_molality_convention(self):
        """solubility() returns molality consistent with the salt-free
        mole-fraction convention (Liu 2022 eq. 12)."""
        model = SoreideWhitsonMSW()
        mi = mi_from_salt("NaCl", 1.0)
        m = model.solubility("co2", 350.0, 100.0, mi)
        x = molality_to_xc_saltfree(m)
        assert m == pytest.approx(x / (1.0 - x) / M_W, rel=1e-12)


# ======================================================= silent-failure guard
class TestFlashClampIsNotConvergence:
    """The _flash overflow clamps must never be reported as a solution.

    Adversarial audit 2026-09-13.  The successive-substitution map in
    ``_flash`` bounds each iterate (``_X_LO.._X_HI`` on the dissolved-gas
    mole fraction, ``_Y_LO.._Y_HI`` on the gas-side water fraction).
    The convergence test used to be applied to the CLAMPED update, so an
    iterate that saturated a bound repeated its clamped value exactly,
    the step measured 0.0, and the loop reported convergence at an
    artificial fixed point of the clamp -- returning, through the public
    API, a plausible-looking float from a state whose gas-side
    isofugacity residual was off by tens of percent.

    x_g pinned at _X_HI = 0.5 converts to exactly 1/M_W mol/kg, so that
    constant is the fingerprint of the artifact.
    """

    #: (variant factory, gas, T_K, P_bar, ms) states that used to return
    #: the clamp artifact as a converged answer
    CLAMPED_STATES = [
        (SoreideWhitsonOriginal, "ch4", 423.15, 5.0, 0.0),
        (SoreideWhitsonOriginal, "co2", 453.15, 10.0, 1.0),
        (SoreideWhitsonOriginal, "n2", 423.15, 5.0, 0.0),
        (SoreideWhitsonLiu2022, "co2", 423.0, 800.0, 0.0),
        (SoreideWhitsonLiu2022, "co2", 473.0, 300.0, 0.0),
    ]

    @pytest.mark.parametrize("factory,gas,T,P,ms", CLAMPED_STATES)
    def test_clamped_state_raises_instead_of_returning(self, factory, gas,
                                                       T, P, ms):
        model = factory()
        mi = mi_from_salt("NaCl", ms) if ms else [0.0] * 6
        with pytest.raises(RuntimeError, match="did not converge"):
            model.solubility(gas, T, P, mi)
        with pytest.raises(RuntimeError, match="did not converge"):
            model.y_h2o(gas, T, P, mi)

    def test_one_over_mw_never_returned(self):
        """1/M_W mol/kg (x_g == _X_HI) is the clamp fingerprint; it must
        not be reachable through the public interface."""
        from bench.models.soreide_whitson.model import _X_HI
        one_over_mw = _X_HI / (1.0 - _X_HI) / M_W
        for factory in (SoreideWhitsonOriginal, SoreideWhitsonLiu2022,
                        SoreideWhitsonMSW,
                        SoreideWhitsonLiu2022AsComputed):
            model = factory()
            for gas in ("co2", "ch4", "n2"):
                for T in (323.15, 423.15, 473.15, 523.15):
                    for P in (5.0, 10.0, 100.0, 300.0, 800.0):
                        for ms in (0.0, 1.0, 4.0):
                            mi = mi_from_salt("NaCl", ms) if ms \
                                else [0.0] * 6
                            try:
                                m = model.solubility(gas, T, P, mi)
                            except (RuntimeError, Unsupported,
                                    NotAvailable):
                                continue
                            assert m != pytest.approx(one_over_mw,
                                                      rel=1e-9), (
                                f"{factory.__name__} {gas} T={T} P={P} "
                                f"ms={ms} returned the clamp artifact")

    def test_converged_results_satisfy_isofugacity(self):
        """Every state that _flash still ACCEPTS is a genuine solution:
        both isofugacity residuals are at solver tolerance."""
        from bench.models.soreide_whitson.model import _PRBinary
        model = SoreideWhitsonLiu2022()
        checked = 0
        for T in (298.15, 323.15, 373.15, 423.15):
            for P in (10.0, 50.0, 100.0, 300.0, 600.0):
                for ms in (0.0, 1.0, 3.0):
                    mi = mi_from_salt("NaCl", ms) if ms else [0.0] * 6
                    try:
                        x_g, y_w = model._flash("co2", T, P, mi)
                    except (RuntimeError, Unsupported):
                        continue
                    csw = model._csw(mi)
                    pr = _PRBinary(float(T), float(P) * 1e5, csw, "co2")
                    kaq = model._kij_aq("co2", float(T), csw)
                    kna = model._kij_na("co2", float(T))
                    lpx = pr.lnphi((1.0 - x_g, x_g), kaq)
                    lpy = pr.lnphi((y_w, 1.0 - y_w), kna)
                    # ln f_i^aq - ln f_i^gas for water (0) and gas (1)
                    r_w = (math.log(1.0 - x_g) + lpx[0]
                           - math.log(y_w) - lpy[0])
                    r_g = (math.log(x_g) + lpx[1]
                           - math.log(1.0 - y_w) - lpy[1])
                    assert abs(r_w) < 1e-6, (T, P, ms, r_w)
                    assert abs(r_g) < 1e-6, (T, P, ms, r_g)
                    checked += 1
        assert checked >= 20, f"only {checked} states exercised"
