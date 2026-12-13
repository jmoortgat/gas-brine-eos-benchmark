"""The benchmark database is GasBrineBench v1.2.0 (bench/data/GBB_VERSION.txt),
downloaded by bench/data/fetch_gbb.py, which checks the md5 of every file
against GBB_VERSION.txt.  These tests check the manifest and the schema and
vocabularies of the downloaded files; they skip if the files are not there.
"""
from pathlib import Path

import pandas as pd
import pytest

DATA = Path(__file__).resolve().parents[1] / "bench" / "data"
FAMILIES = ["solubility", "y_h2o", "rho", "phi_osm", "psat_ratio", "dh_sol",
            "eps_r", "ternary"]
COLS = ["dataset_id", "source", "gas", "property", "T_K", "P_bar", "m_Na",
        "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4", "value", "uncertainty",
        "quality", "tag", "flags", "data_origin"]


def _manifest():
    out = {}
    for ln in (DATA / "GBB_VERSION.txt").read_text().splitlines():
        p = ln.split()
        if len(p) == 2 and p[1].endswith(".csv"):
            out[p[1]] = p[0]
    return out


def _read(name):
    f = DATA / f"{name}.csv"
    if not f.exists():
        pytest.skip(f"{f.name} not found: run bench/data/fetch_gbb.py first")
    return pd.read_csv(f, keep_default_na=False, low_memory=False)


def test_manifest_covers_every_family():
    assert set(_manifest()) == {f"{k}.csv" for k in FAMILIES}


@pytest.mark.parametrize("name", FAMILIES)
def test_schema_and_vocabularies(name):
    df = _read(name)
    want = list(COLS)
    if name == "ternary":
        want.insert(want.index("P_bar") + 1, "y_co2_dry")
    assert list(df.columns) == want
    assert set(df.quality) <= {"R", "T", "U"}
    assert set(df.tag) <= {"fit-eligible", "test-only", "lle-regime"}
