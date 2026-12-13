"""Parity tests: the Fortran-backed entrant ``ecpa_ours_f``
(bench/models/ecpa_ours/fortran_backend.py) equals the Python
``ecpa_ours`` adapter on the gas routes.

What is covered (the full Step-C verification lives in the enablement
run; these are the fast regression anchors):

1. Registry construction + interface contract (65 free parameters,
   same names as ecpa_ours; CS13 upper bracket tightened to +0.03,
   every other bracket identical).
2. Parameter mapping: name-by-name ``ecpa_get_param`` round-trips of
   the pushed published 65-vector against the Python library state
   under ``_apply()`` (exact, 0 ulp expected -- same float64 values).
3. Row parity at published values: CO2 solubility/y_h2o (identical
   stability_flash algorithm, <= 1e-6 required, ~1e-13 typical) and
   CH4 solubility/y_h2o (Fortran flash ladder vs Python solve_elv --
   different solver, same equilibrium; <= 1e-4 required, ~1e-8
   measured over the benchmark DB).
4. Perturbed-parameter parity (CS13 +0.01): proves the mapping, not
   just the defaults.

Requires the ms-eCPA kernel + built Fortran engine; module-level
skip otherwise (same convention as test_ecpa_ours.py).

Run:  cd code && python3 -m pytest tests/test_ecpa_ours_fortran.py -x -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

pytest.importorskip("ms_ecpa_plus", reason="ms-eCPA tests need the ms-eCPA kernel (CPA_and_eCPA_flash at 64453ec, see README)")

from bench.models.ecpa_ours.fortran_backend import (      # noqa: E402
    CS13_HI, PAR_FILE, EcpaOursFortranModel)
from bench.models.ecpa_ours import EcpaOursModel          # noqa: E402

if not PAR_FILE.exists():
    pytest.skip("Fortran engine parameter file not on disk",
                allow_module_level=True)


@pytest.fixture(scope="module")
def mf():
    return EcpaOursFortranModel()


@pytest.fixture(scope="module")
def mp():
    return EcpaOursModel()


# --------------------------------------------------------- construction
def test_registry_entry():
    from bench.models import get_model
    m = get_model("ecpa_ours_f")
    assert isinstance(m, EcpaOursFortranModel)
    assert m.name == "ecpa_ours_f"


def test_free_param_spec_vs_python(mf, mp):
    sf = mf.free_param_spec()
    sp = mp.free_param_spec()
    assert [f.name for f in sf] == [f.name for f in sp]
    assert len(sf) == 65
    for f, p in zip(sf, sp):
        assert f.published == p.published
        assert f.lo == p.lo
        if f.name == "CS13":
            assert f.hi == CS13_HI < p.hi     # risk-control tightening
        else:
            assert f.hi == p.hi


# ---------------------------------------------------- parameter mapping
def test_get_param_roundtrip_published(mf, mp):
    """Pushed 65-vector == Python library arrays under _apply()."""
    import ecpa_ms.parameters as P
    eng = mf._engine()                       # pushes published x
    mp._apply()
    try:
        checks = {
            "Sgi": P.Sgi, "bi": P.bi, "a0i": P.a0i, "Rbi": P.Rbi,
            "Uref1i": P.Uref1i, "poli": P.poli, "B_Peni": P.B_Peni,
            "Uref_ii": np.asarray(P.Uref_ii, float).ravel(),
            "Ehyd_R": [P.Ehyd_R], "S_hyd": [P.S_hyd],
            "A_U3i": P.A_U3i, "B_U3i": P.B_U3i,
            "A_U2i": P.A_U2i, "B_U2i": P.B_U2i,
            "alfa1i": P.alfa1i, "Talfa1i": P.Talfa1i,
        }
        from bench.models.ecpa_ours.adapter import BIN_NAMES
        for n in BIN_NAMES:
            checks[n] = [getattr(P, n)]
        for name, pyv in checks.items():
            fv = eng.get_param(name)
            np.testing.assert_array_equal(
                fv, np.asarray(pyv, float), err_msg=name)
    finally:
        mp._restore()


# ------------------------------------------------------------ row parity
MI0 = [0.0] * 6
NACL2 = [2.0, 2.0, 0.0, 0.0, 0.0, 0.0]

CO2_PTS = [(298.15, 50.0, MI0), (373.15, 200.0, NACL2),
           (423.15, 300.0, MI0)]
CH4_PTS = [(310.95, 100.0, MI0), (373.15, 300.0, NACL2)]


@pytest.mark.parametrize("T,P,mi", CO2_PTS)
def test_co2_parity(mf, mp, T, P, mi):
    for meth in ("solubility", "y_h2o"):
        vp = getattr(mp, meth)("co2", T, P, mi)
        vf = getattr(mf, meth)("co2", T, P, mi)
        assert abs(vf - vp) / abs(vp) <= 1e-6, (meth, T, P)


@pytest.mark.parametrize("T,P,mi", CH4_PTS)
def test_ch4_parity(mf, mp, T, P, mi):
    for meth in ("solubility", "y_h2o"):
        vp = getattr(mp, meth)("ch4", T, P, mi)
        vf = getattr(mf, meth)("ch4", T, P, mi)
        assert abs(vf - vp) / abs(vp) <= 1e-4, (meth, T, P)


def test_perturbed_cs13_parity(mf, mp):
    """CS13 +0.01 must move both engines identically (mapping proof)."""
    pub = mp.published_params()
    prm = dict(pub)
    prm["CS13"] = pub["CS13"] + 0.01
    T, P, mi = 298.15, 50.0, MI0
    try:
        base_p = mp.solubility("co2", T, P, mi)
        mp.set_params(prm)
        mf.set_params(prm)
        vp = mp.solubility("co2", T, P, mi)
        vf = mf.solubility("co2", T, P, mi)
    finally:
        mp.set_params(pub)
        mf.set_params(pub)
    assert abs(vp - base_p) / base_p > 1e-4     # lever actually moved
    assert abs(vf - vp) / abs(vp) <= 1e-6


def test_colligative_routes_inherited(mf, mp):
    """rho/phi_osm/psat stay on the Python oracle route: identical."""
    mi = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert mf.phi_osm(298.15, 1.0, mi) == mp.phi_osm(298.15, 1.0, mi)
    assert (mf.rho_brine(298.15, 1.0, mi)
            == mp.rho_brine(298.15, 1.0, mi))
    assert mf.psat_brine(373.15, mi) == mp.psat_brine(373.15, mi)
