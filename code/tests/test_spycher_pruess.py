"""Spycher-Pruess (2005/2010) entrant: published-parameter regression
values, branch continuity, and the validity guards."""
import math

import pytest

from bench.core.base import Unsupported
from bench.models import get_model

W = (0.0,) * 6


def nacl(m):
    return (m, m, 0.0, 0.0, 0.0, 0.0)


@pytest.fixture
def sp():
    return get_model("spycher_pruess")


def test_pure_water_25C_100bar(sp):
    # measured ~1.40-1.47 mol/kg; model value fixed as regression
    assert sp.solubility("co2", 298.15, 100.0, W) == pytest.approx(1.4305, abs=2e-4)


def test_salting_out_monotone(sp):
    vals = [sp.solubility("co2", 323.15, 150.0, nacl(m)) for m in (0, 1, 2, 4, 6)]
    assert all(a > b for a, b in zip(vals, vals[1:]))


def test_branch_transition_continuous(sp):
    Ts = [370.15 + 0.5 * i for i in range(30)]
    ms = [sp.solubility("co2", T, 200.0, W) for T in Ts]
    assert max(abs(a - b) for a, b in zip(ms, ms[1:])) < 5e-3


def test_high_T_branch(sp):
    assert sp.solubility("co2", 423.15, 300.0, nacl(4)) == pytest.approx(0.7490, abs=2e-4)
    assert sp.y_h2o("co2", 423.15, 300.0, nacl(4)) == pytest.approx(0.0535, abs=2e-4)


@pytest.mark.parametrize("args", [
    ("ch4", 323.15, 100.0, W),                    # CO2 only
    ("co2", 323.15, 700.0, W),                    # > 600 bar
    ("co2", 280.15, 100.0, W),                    # < 12 C
    ("co2", 323.15, 100.0, (0, 13, 0, 6.5, 0, 0)),   # 6.5 m CaCl2 > 6
    ("co2", 323.15, 100.0, (2, 0, 0, 0, 0, 1)),   # sulfate
    ("co2", 323.15, 100.0, nacl(6.5)),            # > 6 mol/kg
])
def test_guards(sp, args):
    with pytest.raises(Unsupported):
        sp.solubility(*args)


def test_stress_releases_salinity_only(sp):
    sp.stress = True
    assert math.isfinite(sp.solubility("co2", 323.15, 100.0, nacl(6.5)))
    with pytest.raises(Unsupported):
        sp.solubility("co2", 323.15, 700.0, W)


def test_cacl2_salts_out_more_than_nacl_at_equal_molality(sp):
    # eq. (18): Ca counts twice in the lambda term
    assert sp.solubility("co2", 323.15, 100.0, (0, 2, 0, 1, 0, 0)) < \
        sp.solubility("co2", 323.15, 100.0, nacl(1))


def test_published_figure_7_values(sp):
    # Spycher & Pruess (2010) Fig. 7, read off the plot (mole %):
    # y_H2O at 300 bar, pure water: 200 C ~14, 250 C ~28, 300 C ~49
    for T, ref in ((473.15, 14.0), (523.15, 28.0), (573.15, 49.0)):
        assert 100 * sp.y_h2o("co2", T, 300.0, W) == pytest.approx(ref, abs=2.5)


def test_published_table_2_logK():
    # Spycher et al. (2003) Table 2: log K0 at 15-100 C
    from bench.models.correlations.spycher_pruess import (
        _poly, _LOGK_H2O_LO, _LOGK_CO2G_LO, _LOGK_CO2L_LO)
    for t, ref in zip((15, 25, 31, 40, 50, 75, 100),
                      (-1.768, -1.499, -1.348, -1.133, -0.910, -0.417, -0.006)):
        assert _poly(_LOGK_H2O_LO, t) == pytest.approx(ref, abs=1.5e-3)
    for t, ref in zip((15, 25, 31, 40, 50, 75, 100),
                      (1.372, 1.481, 1.541, 1.623, 1.705, 1.861, 1.948)):
        assert _poly(_LOGK_CO2G_LO, t) == pytest.approx(ref, abs=1.5e-3)
    for t, ref in zip((15, 25, 31), (1.362, 1.477, 1.541)):
        assert _poly(_LOGK_CO2L_LO, t) == pytest.approx(ref, abs=1.5e-3)


def test_cacl2_to_6m_inside_range(sp):
    assert math.isfinite(sp.solubility("co2", 323.15, 100.0, (0, 12, 0, 6, 0, 0)))
