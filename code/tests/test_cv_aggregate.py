"""bench.cv_aggregate: held-out selection and in-sample-only flagging."""
import pandas as pd

from bench import cv_aggregate as A
from bench.core import cv


def _frame(rows):
    df = pd.DataFrame(rows, columns=["source", "property", "gas", "dev",
                                     "status", "quality", "tag"])
    df["dev_kind"] = "rel%"
    return df


def test_oof_uses_only_the_fold_that_held_the_group_out(tmp_path):
    # one CO2 cell with 6 groups (>= MIN_GROUPS), a fold map giving each
    # group its own fold, and a score file per fold in which only the
    # held-out group has dev == fold + 1, everything else 99.
    srcs = [f"S{i}" for i in range(6)]
    gmap = {s: f"g{i}" for i, s in enumerate(srcs)}
    fmap = {f"g{i}": i for i in range(6)}
    paths = {}
    for f in range(6):
        rows = [(s, "solubility_molality", "co2", (f + 1.0) if i == f else 99.0,
                 "ok", "T", "fit-eligible") for i, s in enumerate(srcs)]
        p = tmp_path / f"f{f}.csv"
        _frame(rows).to_csv(p, index=False)
        paths[f] = p
    tab = A.aggregate(paths, None, gmap=gmap, fmap=fmap)
    r = tab.iloc[0]
    assert r.cross_validated and r.N_oof == 6 and r.n_groups == 6
    assert abs(r.aad_oof - sum(range(1, 7)) / 6) < 1e-12      # 99s never used


def test_cells_with_too_few_groups_are_in_sample_only(tmp_path):
    srcs = ["A", "B"]
    gmap = {"A": "ga", "B": "gb"}
    fmap = {"ga": 0, "gb": 1}
    rows = [(s, "rho", "", 1.0, "ok", "T", "fit-eligible") for s in srcs]
    p = tmp_path / "x.csv"
    _frame(rows).to_csv(p, index=False)
    # a CV-able cell must exist for aggregate() to have an out-of-fold set
    many = [(f"S{i}", "solubility_molality", "co2", 1.0, "ok", "T", "fit-eligible")
            for i in range(cv.MIN_GROUPS)]
    gmap.update({f"S{i}": f"g{i}" for i in range(cv.MIN_GROUPS)})
    fmap.update({f"g{i}": i % 2 for i in range(cv.MIN_GROUPS)})
    p2 = tmp_path / "y.csv"
    _frame(rows + many).to_csv(p2, index=False)
    tab = A.aggregate({0: p2, 1: p2}, p2, gmap=gmap, fmap=fmap)
    rho = tab[tab.property == "rho"].iloc[0]
    assert not rho.cross_validated and rho.N_oof == 0
    assert rho.aad_insample_allfit == 1.0
