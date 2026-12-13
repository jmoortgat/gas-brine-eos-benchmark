"""e-PR-CPA with the numba-compiled Helmholtz energy F (model_nb.EPRCPANumba): same formulas, so
the results must agree with the reference to rounding (measured: 42 of 60 database rows
bit-identical, worst relative difference 7.5e-14) and the same rows must fail.  Skipped where numba
is not installed (the benchmark does not depend on it)."""
import random

import pytest

pytest.importorskip("numba")

from bench.core import refit                                            # noqa: E402
from bench.models.e_pr_cpa import EPRCPA                                 # noqa: E402
from bench.models.e_pr_cpa.model_nb import EPRCPANumba                   # noqa: E402


def test_numba_association_matches_reference():
    ref, nb = EPRCPA(), EPRCPANumba()
    rows = refit.load_rows(props=["solubility_molality"], gases=["co2", "ch4"])
    ok = 0
    for r in random.Random(2).sample(rows, 14):
        res = []
        for m in (ref, nb):
            try:
                res.append(m.solubility(r.gas, r.T_K, r.P_bar, r.mi))
            except Exception as e:
                res.append(type(e).__name__)
        a, b = res
        if isinstance(a, str) or isinstance(b, str):
            assert a == b, (r, a, b)                        # the same rows fail in the same way
        else:
            assert abs(a - b) <= 1e-10 * abs(a)
            ok += 1
    assert ok >= 3
