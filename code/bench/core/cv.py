"""Grouped cross-validation for the Paper V refits.

Why grouped.  Rows from one publication share a laboratory, an apparatus,
a sample preparation and usually one (T, P) grid, so they are strongly
correlated.  A random holdout of ROWS leaves the held-out points next to
their own neighbours in the training set and scores a model on points it
has effectively seen.  The unit that must be held out is therefore the
laboratory (source group, bench/data/source_groups.csv), and a model is
scored on groups it was not fitted to.

Cells.  A "cell" is (family, gas): solubility (molality and salt-free
mole fraction are two views of the same measurements and share a fold),
y_h2o, rho, phi_osm, psat_ratio, dh_sol, eps_r, each by gas.  A cell is
CROSS-VALIDATABLE when at least MIN_GROUPS independent groups measured it.
Rows of any other cell (N2, O2 and the single-source brine properties) are
never held out: they stay in every training set and are scored in-sample,
and every table that reports them says so.  Holding out the only source
of a gas would leave that gas's parameters unconstrained and the
'prediction' meaningless.

Folds.  K folds over groups, assigned greedily (largest group first) to
the fold that keeps every cell closest to an equal share, with a seeded
tie-break; the assignment is a committed CSV (bench/data/cv_folds_k10.csv)
so a fold means the same thing on every machine.
"""
from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MIN_GROUPS = 5
GROUPS_CSV = DATA / "source_groups.csv"
FOLDS_CSV = DATA / "cv_folds_k10.csv"

# the two solubility bases are one measurement
_FAMILY = {"solubility_molality": "solubility", "xc_saltfree": "solubility"}


def cell_of(prop, gas):
    fam = _FAMILY.get(prop, prop)
    return (fam, gas or "")


def source_group_map(path=GROUPS_CSV):
    with open(path, newline="") as f:
        return {r["source"]: r["group"] for r in csv.DictReader(f)}


def fold_map(path=FOLDS_CSV):
    with open(path, newline="") as f:
        return {r["group"]: int(r["fold"]) for r in csv.DictReader(f)}


def cell_group_counts(rows, gmap):
    """{cell: {group: n_rows}} for rows with .prop .gas .source."""
    from .conventions import FIT_ONLY_SOURCES
    out = defaultdict(lambda: defaultdict(int))
    for r in rows:
        if r.source in FIT_ONLY_SOURCES:      # fit-only targets: no group, never held out
            continue
        out[cell_of(r.prop, r.gas)][gmap[r.source]] += 1
    return out


def cv_cells(rows, gmap, min_groups=MIN_GROUPS):
    cg = cell_group_counts(rows, gmap)
    return {c for c, g in cg.items() if len(g) >= min_groups}


def make_folds(rows, gmap, k=10, seed=0, min_groups=MIN_GROUPS):
    """Deterministic group -> fold assignment, balanced per cell."""
    cg = cell_group_counts(rows, gmap)
    cvc = {c for c, g in cg.items() if len(g) >= min_groups}
    # weight of a group in each cross-validatable cell, as a share of the cell
    share = defaultdict(dict)
    for c in cvc:
        tot = sum(cg[c].values())
        for g, n in cg[c].items():
            share[g][c] = n / tot
    groups = sorted(share, key=lambda g: (-sum(share[g].values()), g))
    rng = random.Random(seed)
    load = [defaultdict(float) for _ in range(k)]   # fold -> cell -> share
    count = [0] * k
    fold_of = {}
    for g in groups:
        best, best_cost = None, None
        order = list(range(k))
        rng.shuffle(order)                          # seeded tie-break only
        for f in order:
            cost = sum((load[f][c] + s - 1.0 / k) ** 2 - (load[f][c] - 1.0 / k) ** 2
                       for c, s in share[g].items())
            cost += 1e-6 * count[f]                 # then fewer groups
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = f, cost
        fold_of[g] = best
        count[best] += 1
        for c, s in share[g].items():
            load[best][c] += s
    return fold_of


def heldout_row(row, fold, gmap, fmap, cvc):
    """True if `row` is held out when fold `fold` is the test fold."""
    from .conventions import FIT_ONLY_SOURCES
    if row.source in FIT_ONLY_SOURCES:        # fit-only targets are in every fold's fit
        return False
    return (cell_of(row.prop, row.gas) in cvc
            and fmap.get(gmap[row.source]) == fold)


def split_rows(rows, fold, gmap=None, fmap=None, cvc=None):
    """(train_rows, test_rows) for test fold `fold`.  `cvc` (the set of
    cross-validatable cells) must be computed on the FULL row set so that
    it does not change from fold to fold."""
    gmap = gmap or source_group_map()
    fmap = fmap or fold_map()
    cvc = cvc if cvc is not None else cv_cells(rows, gmap)
    train, test = [], []
    for r in rows:
        (test if heldout_row(r, fold, gmap, fmap, cvc) else train).append(r)
    return train, test


def write_folds(rows, k=10, seed=0, path=FOLDS_CSV):
    gmap = source_group_map()
    fo = make_folds(rows, gmap, k=k, seed=seed)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "fold"])
        for g in sorted(fo):
            w.writerow([g, fo[g]])
    return fo
