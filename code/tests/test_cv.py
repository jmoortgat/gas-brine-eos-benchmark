"""Grouped cross-validation (bench.core.cv): folds are deterministic, hold
out whole laboratories, never touch the in-sample-only cells, and the
committed fold file is exactly what the code regenerates."""
import csv
from collections import defaultdict
from bench.core.conventions import FIT_ONLY_SOURCES  # noqa: E402

import pytest

from bench.core import cv, refit

PROPS = ["solubility_molality", "xc_saltfree", "y_h2o", "rho", "phi_osm",
         "psat_ratio"]


@pytest.fixture(scope="module")
def rows():
    return refit.load_rows(PROPS)


@pytest.fixture(scope="module")
def maps():
    return cv.source_group_map(), cv.fold_map()


def test_every_source_has_a_group(rows, maps):
    gmap, _ = maps
    assert {r.source for r in rows} <= set(gmap)


def test_committed_folds_are_reproducible(rows, maps):
    gmap, fmap = maps
    assert cv.make_folds(rows, gmap, k=10, seed=0) == fmap


def test_every_cv_group_in_exactly_one_fold(rows, maps):
    gmap, fmap = maps
    cvc = cv.cv_cells(rows, gmap)
    groups = {gmap[r.source] for r in rows
              if cv.cell_of(r.prop, r.gas) in cvc and r.source not in FIT_ONLY_SOURCES}
    assert groups == set(fmap)
    assert set(fmap.values()) == set(range(10))


def test_split_is_a_partition_and_respects_cells(rows, maps):
    gmap, fmap = maps
    cvc = cv.cv_cells(rows, gmap)
    seen = set()
    for f in range(10):
        train, test = cv.split_rows(rows, f, gmap, fmap, cvc)
        assert len(train) + len(test) == len(rows)
        ids = {r.row_id for r in test}
        assert not ids & seen          # no row is held out twice
        seen |= ids
        assert all(cv.cell_of(r.prop, r.gas) in cvc for r in test)
        # no laboratory straddles train and test inside a CV cell
        g_test = {gmap[r.source] for r in test}
        g_train = {gmap[r.source] for r in train
                   if cv.cell_of(r.prop, r.gas) in cvc and r.source not in FIT_ONLY_SOURCES}
        assert not g_test & g_train
    # rows never held out: cells outside CV, and the fit-only targets (in every fold's fit)
    in_sample = {r.row_id for r in rows
                 if cv.cell_of(r.prop, r.gas) not in cvc or r.source in FIT_ONLY_SOURCES}
    assert not in_sample & seen
    assert len(seen) == len(rows) - len(in_sample)


def test_cells_with_few_groups_are_not_cross_validated(rows, maps):
    gmap, _ = maps
    cg = cv.cell_group_counts(rows, gmap)
    cvc = cv.cv_cells(rows, gmap)
    for c, g in cg.items():
        assert (c in cvc) == (len(g) >= cv.MIN_GROUPS)
    # v1.1.1: brine density comes from fewer than MIN_GROUPS laboratories, so it is never
    # held out (a data fact of that version; v1.2 has enough density laboratories)
    if (cv.DATA / "GBB_VERSION.txt").read_text().startswith("GasBrineBench v1.1.1"):
        assert ("rho", "") not in cvc


def test_file_level_source_cells_share_a_paper():
    with open(cv.GROUPS_CSV, newline="") as f:
        tab = list(csv.DictReader(f))
    by_paper = defaultdict(set)
    for r in tab:
        by_paper[r["paper"]].add(r["group"])
    assert all(len(g) == 1 for g in by_paper.values())   # a paper has one group
    assert len({r["source"] for r in tab if r["paper"] == "ALGHAFRI2012"}) > 20
