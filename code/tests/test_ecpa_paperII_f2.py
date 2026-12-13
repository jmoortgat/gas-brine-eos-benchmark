"""Bit-identity tests for ``ecpa_paperII_f2`` (compiled transfer-gas and NaCl
vapour-pressure routes for ms-eCPA, bench/models/ecpa_ours/transfer_fortran.py).

The reference is the Python route the published Papers II/III numbers came
from: ``ecpa_paperII`` for the transfer gases (pristine library, pilot
modules) and ``ecpa_paperII_p4`` for vapour pressure at a given parameter
vector.  Measured agreement over the whole database: 1e-13 relative
(N2, C2H6, C3H8), 1e-14 (H2 with the kernel R), 1e-15 (psat).  The tests
require 1e-9.

Requires the ms-eCPA kernel and the built Fortran engine; module-level skip
otherwise.

Run:  cd code && python3 -m pytest tests/test_ecpa_paperII_f2.py -q
"""
import random
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

pytest.importorskip("ms_ecpa_plus", reason="ms-eCPA tests need the ms-eCPA kernel (CPA_and_eCPA_flash at 64453ec, see README)")

from bench.core.base import Unsupported                              # noqa: E402
from bench.models.ecpa_ours.fortran_backend import PAR_FILE_PAPERII  # noqa: E402

if not PAR_FILE_PAPERII.exists():
    pytest.skip("Fortran engine parameter file not on disk", allow_module_level=True)

REL = 1e-9


def _rel(a, b):
    return abs(a / b - 1.0)


@pytest.fixture(scope="module")
def f2():
    from bench.models import get_model
    return get_model("ecpa_paperII_f2")


@pytest.fixture(scope="module")
def ref():
    from bench.models import get_model
    return get_model("ecpa_paperII")


@pytest.fixture(scope="module")
def rows():
    from bench.core import refit
    return refit.load_rows(props=["solubility_molality", "y_h2o", "psat_ratio"])


def _sample(rows, gas, prop, n, seed):
    rr = [r for r in rows if r.prop == prop and r.gas == gas]
    if gas == "h2":
        # the H2 parameterization covers NaCl brines only (mi = Na, Cl, K, Ca, Mg, SO4)
        rr = [r for r in rr if not any(r.mi[2:])]
    return random.Random(seed).sample(rr, min(n, len(rr)))


def test_registry(f2):
    from bench.models.ecpa_ours.transfer_fortran import EcpaPaperIIFortranV2Model
    assert isinstance(f2, EcpaPaperIIFortranV2Model)
    assert f2.name == "ecpa_paperII_f2"
    assert [p.name for p in f2.free_param_spec()] == \
        [p.name for p in __import__("bench.models", fromlist=["x"]).get_model(
            "ecpa_paperII_f").free_param_spec()]


def test_constants_match_pilots():
    """The one transfer table (ms_ecpa.transfer.GASES) equals the published pilot modules."""
    from bench.models.ecpa_ours import transfer_gases as tg
    from ms_ecpa.transfer import GASES, H2_DU_REF, H2_ALPHA_K, H2_TALFA
    mods = tg._load_pilots()
    n2, c3, h2 = mods["n2_pilot"], mods["c3_pilot"], mods["h2_pilot"]
    assert GASES["n2"]["Tc"] == n2.TC_N2 and GASES["c3h8"]["Tc"] == c3.TC_C3
    assert GASES["n2"]["kij"] == tg.N2_KIJ and GASES["c3h8"]["kij"] == tg.C3_KIJ
    assert GASES["c2h6"]["kij"] == tg.C2_KIJ
    assert GASES["h2"]["Tc"] == h2.TC_H2 and GASES["h2"]["Pc"] == h2.PC_H2
    assert GASES["h2"]["w"] == h2.W_H2 and GASES["h2"]["M"] == h2.M_H2
    assert GASES["h2"]["pol"] == h2.POL_H2
    assert GASES["h2"]["kij"] == (h2.AK12_H2, h2.BK12_H2, h2.CK12_H2)
    assert GASES["h2"]["k23"] == h2.K23_DISK
    assert (H2_DU_REF, H2_ALPHA_K, H2_TALFA) == (h2.DU_REF, h2.ALPHA_K, h2.TALFA)


@pytest.mark.parametrize("gas,n", [("n2", 6), ("c2h6", 5), ("c3h8", 6), ("h2", 8)])
def test_transfer_solubility_and_yh2o(f2, ref, rows, gas, n):
    for r in _sample(rows, gas, "solubility_molality", n, 5):
        a = ref.solubility(r.gas, r.T_K, r.P_bar, r.mi)
        b = f2.solubility(r.gas, r.T_K, r.P_bar, r.mi)
        assert _rel(b, a) < REL, (r.gas, r.T_K, r.P_bar, a, b)
        ya = ref.y_h2o(r.gas, r.T_K, r.P_bar, r.mi)
        yb = f2.y_h2o(r.gas, r.T_K, r.P_bar, r.mi)
        assert _rel(yb, ya) < REL, (r.gas, r.T_K, r.P_bar, ya, yb)


def test_h2_near_dew_rescue_rows(f2, ref):
    """Salt-free H2 at 548 and 573 K go through the pilot's near-dew rescue."""
    zero = np.zeros(6)
    for T, P in ((548.0, 63.0), (573.0, 93.0)):
        a = ref.solubility("h2", T, P, zero)
        b = f2.solubility("h2", T, P, zero)
        assert _rel(b, a) < REL, (T, P, a, b)


def test_transfer_follows_refit_vector_and_routes_agree(f2, rows):
    """Transfer gases are re-bound from the model's CURRENT CH4-ion energies, so a change
    of those energies moves the transfer rows; the compiled entrant and the Python entrant
    (ecpa_paperII_p4) must still agree at the perturbed vector."""
    from bench.models import get_model
    p4 = get_model("ecpa_paperII_p4")
    r = [x for x in _sample(rows, "c3h8", "solubility_molality", 30, 9) if x.mi[0] > 0][0]
    pub = f2.published_params()
    name = "A_ch4_Na_kJ"                       # a CH4-ion energy (Na+)
    before = f2.solubility(r.gas, r.T_K, r.P_bar, r.mi)
    upd = {name: pub[name] * 1.05}
    try:
        f2.set_params(upd); p4.set_params(upd)
        a = f2.solubility(r.gas, r.T_K, r.P_bar, r.mi)
        b = p4.solubility(r.gas, r.T_K, r.P_bar, r.mi)
    finally:
        f2.set_params(pub); p4.set_params(p4.published_params())
    assert a != before, name
    assert _rel(a, b) < REL, (name, a, b)


def test_transfer_domain_is_unsupported(f2):
    """Ca / mixed-salt brines are outside the Part-II domain, as on the Python route."""
    mi = np.array([0.0, 2.0, 0.0, 1.0, 0.0, 0.0])
    with pytest.raises(Unsupported):
        f2.solubility("n2", 350.0, 100.0, mi)
    with pytest.raises(Unsupported):
        f2.solubility("h2", 350.0, 100.0, np.array([1.0, 2.0, 1.0, 0.0, 0.0, 0.0]))


def test_unsolved_row_raises(f2):
    with pytest.raises(RuntimeError):
        f2.solubility("c3h8", 150.0, 0.01, np.zeros(6))


def test_psat_matches_python_at_published_and_perturbed(f2, rows):
    from bench.models import get_model
    p4 = get_model("ecpa_paperII_p4")
    rr = [r for r in rows if r.prop == "psat_ratio"][:8]
    for tag, upd in (("published", {}),
                     ("perturbed", {"Ak12": p4.published_params()["Ak12"] * 1.05,
                                    "Ck13": p4.published_params()["Ck13"] + 0.01})):
        for m in (p4, f2):
            m.set_params(m.published_params())
            m.set_params(upd)
        for r in rr:
            mi = np.nan_to_num(np.asarray(r.mi, float))
            a = p4.psat_brine(r.T_K, mi)
            b = f2.psat_brine(r.T_K, mi)
            assert _rel(b, a) < REL, (tag, r.T_K, mi, a, b)
    for m in (p4, f2):
        m.set_params(m.published_params())


def test_psat_non_nacl_falls_back_to_python(f2):
    """A KCl brine is not on the compiled route; it must still evaluate."""
    mi = np.array([0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    v = f2.psat_brine(400.0, mi)
    assert np.isfinite(v) and v > 0
