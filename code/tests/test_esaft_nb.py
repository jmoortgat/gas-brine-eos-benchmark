"""Prototype numba kernels for the eSAFT-VR Mie native layers (engine_teqp_nb): they must reproduce
the NumPy layers of engine.py to rounding level and give the same solubilities.  Skipped where
numba or teqp is not installed (the benchmark itself does not depend on them)."""
import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("teqp")

from bench.core.conventions import mi_from_salt                          # noqa: E402
from bench.models.esaft_vr_mie import ESaftVRMie                          # noqa: E402
from bench.models.esaft_vr_mie.engine_teqp import TeqpEngine              # noqa: E402
from bench.models.esaft_vr_mie.engine_teqp_nb import NumbaTeqpEngine      # noqa: E402

CASES = [["h2o"], ["h2o", "co2"], ["h2o", "ch4"], ["h2o", "co2", "Na", "Cl"],
         ["h2o", "ch4", "Na", "Cl"], ["h2o", "co2", "Na", "Cl", "Ca", "SO4"]]


@pytest.fixture(scope="module")
def engines():
    store = ESaftVRMie(engine="teqp")._store
    return TeqpEngine(store), NumbaTeqpEngine(store)


@pytest.mark.parametrize("sp", CASES, ids=lambda s: "+".join(s))
def test_kernels_match_numpy_layers(engines, sp):
    ref, nb = engines
    rng = np.random.default_rng(7)
    for _ in range(100):
        T = rng.uniform(280, 520)
        x = rng.dirichlet(np.ones(len(sp)) * 0.7)
        x[0] = max(x[0], 0.5)
        x = x / x.sum()
        rhoN = rng.uniform(1e27, 4.2e28)
        a1, a2 = ref._a_assoc(sp, x, rhoN, T), nb._a_assoc(sp, x, rhoN, T)
        e1, e2 = ref._a_elec(sp, x, rhoN, T), nb._a_elec(sp, x, rhoN, T)
        assert abs(a1 - a2) <= 1e-8 * max(abs(a1), 1e-12) + 1e-14   # measured worst 3e-10
        assert abs(e1 - e2) <= 1e-12 * max(abs(e1), 1e-12) + 1e-18  # measured worst 4e-16


def test_solubility_matches():
    m_ref = ESaftVRMie(engine="teqp")
    m_nb = ESaftVRMie(engine="teqp")
    m_nb._eng = NumbaTeqpEngine(m_nb._store)
    for gas, T, P, salt, m in (("co2", 323.15, 100.0, "NaCl", 1.0), ("co2", 373.15, 200.0, "NaCl", 3.0),
                               ("ch4", 323.15, 200.0, "NaCl", 2.0)):
        mi = mi_from_salt(salt, m)
        a, b = m_ref.solubility(gas, T, P, mi), m_nb.solubility(gas, T, P, mi)
        assert abs(a - b) <= 1e-6 * abs(a)          # measured worst 5e-8
