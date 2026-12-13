"""Tests for the model registry (bench/models/__init__.py) and the
scoring engine (bench/core/scoring.py, bench/run_score.py).

Strategy: a deterministic FakeModel with closed-form outputs is
temporarily registered so every metric, status bucket, cache path and
slice rule is checked against hand-computed numbers; one real smoke
test scores sw_msw on 20 CO2/NaCl solubility rows through the spawn
pool and the scorecard writer. Slow models are never scored here.

Run: cd code && PYTHONPATH=. python3 -m pytest
tests/test_scoring.py -q
"""
import math

import pandas as pd
import pytest

from bench.core.base import BrineGasModel, IONS, Unsupported
from bench.core.conventions import molality_to_xc_saltfree
from bench.core import scoring
from bench import models as bmodels
import bench.run_score as run_score


# ------------------------------------------------------------ FakeModel
class FakeModel(BrineGasModel):
    """Closed-form model: solubility = k * P / (1 + 0.1*sum(mi));
    phi_osm = 0.9; psat_brine = 1 - 0.03*sum(mi).
    Gas 'h2' -> Unsupported, 'n2' -> ValueError (failed),
    'o2' -> NaN (failed). rho/y_h2o/dh_sol inherit NotAvailable."""

    name = "fake"
    engine = "python"
    references = ["synthetic"]
    calls = 0  # class-level eval counter (serial path only)

    def __init__(self, k=0.01):
        self._k = k

    def published_params(self):
        return {"k": 0.01}

    def set_params(self, params):
        self._k = params.get("k", self._k)

    def solubility(self, gas, T_K, P_bar, mi):
        FakeModel.calls += 1
        if gas == "h2":
            raise Unsupported("fake carries no h2")
        if gas == "n2":
            raise ValueError("synthetic crash")
        if gas == "o2":
            return float("nan")
        return self._k * P_bar / (1.0 + 0.1 * sum(mi))

    def phi_osm(self, T_K, P_bar, mi):
        return 0.9

    def psat_brine(self, T_K, mi):
        return 1.0 - 0.03 * sum(mi)


@pytest.fixture
def fake_registered():
    bmodels.REGISTRY["fake"] = FakeModel
    FakeModel.calls = 0
    yield
    del bmodels.REGISTRY["fake"]


def mk_rows(specs):
    """Build a rows frame in the load_rows schema from tuples
    (property, gas, T, P, mi6, value)."""
    recs = []
    for i, (prop, gas, T, P, mi, val) in enumerate(specs):
        rec = {"dataset_id": "synthetic", "source": "SYN",
               "gas": gas, "property": prop, "T_K": T, "P_bar": P,
               "value": val, "uncertainty": float("nan"),
               "quality": "T", "tag": "test-only", "row_id": f"r{i:04d}"}
        for ion, m in zip(IONS, mi):
            rec[f"m_{ion}"] = m
        recs.append(rec)
    return pd.DataFrame(recs)


W = [0.0] * 6                       # pure water
NACL2 = [2.0, 2.0, 0, 0, 0, 0]      # 2 m NaCl -> total molality 4


# ============================================================ registry
def test_registry_complete_and_lazy():
    expected = {"sw_original", "sw_msw", "sw_liu2022",
                "sw_liu2022_ascomputed", "duan", "e_pr_cpa",
                "esaft_vr_mie", "esaft_vr_mie_teqp", "epcsaft",
                "ecpa_ours", "ecpa_paperII", "ecpa_ours_vle",
                "ecpa_ours_f",
                # 2026-09-14: ms-eCPA on the re-optimization axis.
                # _p4 is the Python re-score entrant, _f its Fortran
                # refit evaluator; both are separate registry names
                # from the frozen ecpa_paperII so that refit work
                # cannot invalidate its published score.
                "ecpa_paperII_p4", "ecpa_paperII_f",
                # Paper V models and their variants
                "e_pr_cpa_nb", "esaft_vr_mie_teqp_nb", "spycher_pruess",
                "ecpa_paperII_f2",
                # ms-eCPA+ (SRK)
                "ecpa_plus_v2", "ecpa_plus_v2_f", "ecpa_plus_v2_vle",
                "ecpa_plus_v2_born_f", "ecpa_plus_v2_noborn_f",
                "ecpa_plus_v2_born_sym_f", "ecpa_plus_v2_betapos",
                "ecpa_plus_v2_betapos_f",
                # ms-eCPA+(PR)
                "ecpa_plus_pr", "ecpa_plus_pr_f", "ecpa_plus_pr_vle",
                "ecpa_plus_pr_born_f", "ecpa_plus_pr_noborn_f"}
    assert expected == set(bmodels.REGISTRY)
    for f in bmodels.REGISTRY.values():
        assert callable(f)


def test_registry_unknown_name():
    with pytest.raises(KeyError, match="unknown model"):
        bmodels.get_model("nope")


def test_registry_cheap_constructions():
    # models with no heavy deps must construct on system python
    for name in ("sw_original", "sw_msw", "sw_liu2022",
                 "sw_liu2022_ascomputed", "duan"):
        m = bmodels.get_model(name)
        assert isinstance(m, BrineGasModel)
        assert m.published_params()


def test_duan_composite_dispatch_and_params():
    m = bmodels.get_model("duan")
    # co2 via Duan-Sun, ch4 via Duan-Mao: both finite, distinct
    x_co2 = m.solubility("co2", 323.15, 100.0, W)
    x_ch4 = m.solubility("ch4", 323.15, 100.0, W)
    assert 0.5 < x_co2 < 2.0          # ~1.3 mol/kg CO2 at 50 C/100 bar
    assert 0.05 < x_ch4 < 0.2         # ~0.11 mol/kg CH4
    with pytest.raises(Unsupported):
        m.solubility("h2", 323.15, 100.0, W)
    pp = m.published_params()
    assert any(k.startswith("co2:") for k in pp)
    assert any(k.startswith("ch4:") for k in pp)
    spec_names = {fp.name for fp in m.free_param_spec()}
    assert spec_names <= set(pp)
    with pytest.raises(KeyError):
        m.set_params({"bogus_key": 1.0})


# ========================================================= metric math
def test_metric_math_and_dispatch(fake_registered, tmp_path):
    rows = mk_rows([
        # pred = 0.01*100 = 1.0 exactly
        ("solubility_molality", "co2", 350, 100.0, W, 0.8),    # +25 %
        ("solubility_molality", "co2", 350, 100.0, W, 1.25),   # -20 %
    ])
    scored, summary = scoring.score("fake", rows, nproc=1,
                                    cache_dir=tmp_path)
    assert list(scored["status"]) == ["ok", "ok"]
    assert scored["dev"].tolist() == pytest.approx([25.0, -20.0])
    row = summary[(summary["slice"] == "all")
                  & (summary["property"] == "solubility_molality")
                  & (summary["gas"] == "ALL")].iloc[0]
    assert row["N"] == 2
    assert row["aad"] == pytest.approx(22.5)
    assert row["bias"] == pytest.approx(2.5)
    assert row["worst"] == pytest.approx(25.0)
    assert row["dev_kind"] == "rel%"
    assert (summary["model"] == "fake").all()
    assert (summary["engine"] == "python").all()


def test_basis_conversion_xc_saltfree(fake_registered, tmp_path):
    # model returns molality 1.0; the row is stored on the xc basis
    obs_xc = molality_to_xc_saltfree(1.0)
    rows = mk_rows([("xc_saltfree", "co2", 350, 100.0, W, obs_xc)])
    scored, _ = scoring.score("fake", rows, nproc=1, cache_dir=tmp_path)
    assert scored["status"].iloc[0] == "ok"
    assert scored["pred"].iloc[0] == pytest.approx(obs_xc, rel=1e-12)
    assert scored["dev"].iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_absolute_dev_props(fake_registered, tmp_path):
    rows = mk_rows([
        ("phi_osm", "", 298.15, 1.0, NACL2, 0.95),       # 0.9-0.95
        ("psat_ratio", "", 373.15, float("nan"), NACL2, 0.90),
    ])
    scored, summary = scoring.score("fake", rows, nproc=1,
                                    cache_dir=tmp_path)
    assert list(scored["status"]) == ["ok", "ok"]
    assert scored["dev"].iloc[0] == pytest.approx(-0.05)
    # psat_brine(2mNaCl)=1-0.03*4=0.88; /psat(0)=1.0 -> ratio 0.88
    assert scored["pred"].iloc[1] == pytest.approx(0.88)
    assert scored["dev"].iloc[1] == pytest.approx(-0.02)
    kinds = summary.set_index("property")["dev_kind"].to_dict()
    assert kinds["phi_osm"] == "abs"
    assert kinds["psat_ratio"] == "abs"


# ================================================ capability bookkeeping
def test_status_buckets(fake_registered, tmp_path):
    rows = mk_rows([
        ("solubility_molality", "co2", 350, 100.0, W, 1.0),  # ok
        ("solubility_molality", "h2", 350, 100.0, W, 1.0),   # Unsupported
        ("solubility_molality", "n2", 350, 100.0, W, 1.0),   # exception
        ("solubility_molality", "o2", 350, 100.0, W, 1.0),   # NaN pred
        ("y_h2o", "co2", 350, 100.0, W, 0.01),               # NotAvailable
        ("rho", "", 298.15, 1.0, NACL2, 1070.0),             # NotAvailable
        ("eps_r", "", 298.15, 1.0, NACL2, 70.0),             # not in vocab
    ])
    scored, summary = scoring.score("fake", rows, nproc=1,
                                    cache_dir=tmp_path)
    assert list(scored["status"]) == [
        "ok", "unsupported", "failed", "failed", "absent", "absent",
        "unsupported"]
    # failures carry their error text and are never scored as values
    assert "synthetic crash" in scored["error"].iloc[2]
    assert "non-finite" in scored["error"].iloc[3]
    assert scored["dev"].iloc[1:].isna().all()
    grand = summary[(summary["slice"] == "all")
                    & (summary["property"] == "ALL")].iloc[0]
    assert grand["N"] == 1
    assert grand["n_failed"] == 2
    assert grand["n_unsupported"] == 2
    assert grand["n_absent"] == 2
    assert math.isnan(grand["aad"])   # units never mixed across props


def test_zero_reference_becomes_failed(fake_registered, tmp_path):
    rows = mk_rows([("solubility_molality", "co2", 350, 100.0, W, 0.0)])
    scored, _ = scoring.score("fake", rows, nproc=1, cache_dir=tmp_path)
    assert scored["status"].iloc[0] == "failed"
    assert "reference" in scored["error"].iloc[0]


# ================================================================ cache
def test_cache_roundtrip_and_invalidation(fake_registered, tmp_path):
    rows = mk_rows([
        ("solubility_molality", "co2", 350, 100.0, W, 0.9),
        ("solubility_molality", "co2", 360, 50.0, W, 0.4),
    ])
    scored1, _ = scoring.score("fake", rows, nproc=1, cache_dir=tmp_path)
    n_calls = FakeModel.calls
    assert n_calls == 2
    assert not scored1["cached"].any()
    # second run: everything from cache, model never called
    scored2, _ = scoring.score("fake", rows, nproc=1, cache_dir=tmp_path)
    assert FakeModel.calls == n_calls
    assert scored2["cached"].all()
    assert scored2["pred"].tolist() == scored1["pred"].tolist()
    assert scored2["status"].tolist() == scored1["status"].tolist()
    # param override -> new hash -> full re-evaluation, doubled preds
    scored3, summary3 = scoring.score("fake", rows, nproc=1,
                                      cache_dir=tmp_path,
                                      params={"k": 0.02})
    assert FakeModel.calls == n_calls + 2
    assert not scored3["cached"].any()
    assert scored3["pred"].tolist() == pytest.approx(
        [2 * p for p in scored1["pred"]])
    # and the published-hash rows are still cached alongside
    scored4, summary4 = scoring.score("fake", rows, nproc=1,
                                      cache_dir=tmp_path)
    assert FakeModel.calls == n_calls + 2
    assert scored4["cached"].all()
    assert (summary3["params_hash"].iloc[0]
            != summary4["params_hash"].iloc[0])


def test_cache_incremental_new_rows(fake_registered, tmp_path):
    rows1 = mk_rows([("solubility_molality", "co2", 350, 100.0, W, 0.9)])
    scoring.score("fake", rows1, nproc=1, cache_dir=tmp_path)
    n_calls = FakeModel.calls
    rows2 = mk_rows([
        ("solubility_molality", "co2", 350, 100.0, W, 0.9),
        ("solubility_molality", "co2", 400, 200.0, W, 1.8),
    ])
    scored, _ = scoring.score("fake", rows2, nproc=1, cache_dir=tmp_path)
    assert FakeModel.calls == n_calls + 1        # only the new row
    assert scored["cached"].tolist() == [True, False]


# =============================================================== slices
def test_slice_assignment(fake_registered, tmp_path):
    rows = mk_rows([
        # in storage window (solubility, 297<=T<=433, P>=50)
        ("solubility_molality", "co2", 350, 100.0, W, 1.0),
        # T below the window
        ("solubility_molality", "co2", 290, 100.0, W, 1.0),
        # P below the window
        ("solubility_molality", "co2", 350, 20.0, W, 0.2),
        # in window T/P but NOT a solubility property -> excluded
        ("rho", "", 350, 100.0, W, 1000.0),
        # high_m: total molality 4 (2 m NaCl), low P
        ("solubility_molality", "co2", 350, 20.0, NACL2, 0.15),
    ])
    scored, summary = scoring.score("fake", rows, nproc=1,
                                    cache_dir=tmp_path)
    assert scoring.in_slice(scored, "storage").tolist() == [
        True, False, False, False, False]
    assert scoring.in_slice(scored, "high_m").tolist() == [
        False, False, False, False, True]
    grand_all = summary[(summary["slice"] == "all")
                        & (summary["property"] == "ALL")].iloc[0]
    assert grand_all["N"] + grand_all["n_absent"] == 5
    storage = summary[summary["slice"] == "storage"]
    assert storage[storage["property"] == "ALL"].iloc[0]["N"] == 1
    high = summary[summary["slice"] == "high_m"]
    assert high[high["property"] == "ALL"].iloc[0]["N"] == 1
    # salt-set string bookkeeping
    assert set(scored["salts"]) == {"none", "Na+Cl"}


# ============================================================== loader
def test_load_rows_schema_and_ids():
    rows = scoring.load_rows(props=["solubility_molality"], limit=50)
    assert len(rows) == 50
    assert rows["property"].eq("solubility_molality").all()
    assert rows["row_id"].is_unique
    assert rows["gas"].isin(["co2", "ch4", "h2", "o2"]).all()
    # gas-free families keep gas == '' (keep_default_na contract)
    phi = scoring.load_rows(props=["phi_osm"])
    assert (phi["gas"] == "").all()
    # GasBrineBench v1.2.0: 717 phi_osm points in the file, 337 after the
    # loader drops the flags listed in bench/data/GBB_EXCLUDED_FLAGS.txt
    assert len(phi) == 337
    # ids are content-stable across reloads
    again = scoring.load_rows(props=["phi_osm"])
    assert phi["row_id"].tolist() == again["row_id"].tolist()


# ========================================================== real smoke
def test_smoke_sw_msw_solubility(tmp_path):
    """Real-model smoke: sw_msw on 20 CO2 rows in NaCl-only brines,
    through the spawn pool (nproc=2), plus the scorecard writer."""
    rows = scoring.load_rows(props=["solubility_molality"])
    mask = ((rows["gas"] == "co2") & (rows["m_K"] == 0)
            & (rows["m_Ca"] == 0) & (rows["m_Mg"] == 0)
            & (rows["m_SO4"] == 0))
    rows = rows[mask].head(20).reset_index(drop=True)
    assert len(rows) == 20
    scored, summary = scoring.score("sw_msw", rows, nproc=2,
                                    cache_dir=tmp_path)
    ok = scored[scored["status"] == "ok"]
    assert len(ok) >= 15               # m-SW covers CO2/NaCl broadly
    row = summary[(summary["slice"] == "all")
                  & (summary["property"] == "solubility_molality")
                  & (summary["gas"] == "ALL")].iloc[0]
    assert math.isfinite(row["aad"]) and 0 < row["aad"] < 50
    assert (scored.loc[scored["status"] == "ok", "t_s"] > 0).all()
    # scorecard end-to-end
    card = run_score.render_scorecard("sw_msw", scored, summary)
    p = tmp_path / "sw_msw_scorecard.md"
    p.write_text(card)
    text = p.read_text()
    assert "Scorecard: sw_msw" in text
    assert "solubility_molality" in text
    assert "Worst points" in text


def test_cli_writes_outputs(tmp_path):
    """run_score.main end-to-end on a 20-row limit, cache bypassed so
    the repo bench/cache is not touched by tests."""
    rc = run_score.main([
        "--model", "sw_msw", "--props", "solubility_molality",
        "--limit", "20", "--fresh", "--nproc", "1",
        "--results-dir", str(tmp_path)])
    assert rc == 0
    for suffix in ("_score.csv", "_summary.csv", "_scorecard.md"):
        f = tmp_path / f"sw_msw{suffix}"
        assert f.exists() and f.stat().st_size > 0
    scored = pd.read_csv(tmp_path / "sw_msw_score.csv",
                         keep_default_na=False, na_values=[""])
    assert len(scored) == 20
    assert set(scored["status"]) <= {"ok", "unsupported", "absent",
                                     "failed"}
