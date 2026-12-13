"""Tests for the cost-sweep instrumentation and harness
(bench/run_cost_sweep.py).

Fast models only (sw_msw, duan): last_stats is populated with sane
values after solubility(); the harness writes a well-formed csv for a
4-point sweep; the aggregator merges per-model csvs into the summary
pair.  Slow models (e_pr_cpa, esaft_vr_mie, ecpa_ours, epcsaft) are
never run here -- their instrumentation is exercised by the sweep
itself under the proper interpreter.

Run: cd code && PYTHONPATH=. python3 -m pytest
tests/test_cost_sweep.py -q
"""
import csv
import json
import math

import pytest

from bench.models import get_model
from bench import run_cost_sweep as rcs

MI_1M = (1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
MI_0 = (0.0,) * 6


# ------------------------------------------------------- instrumentation
def test_sw_msw_last_stats():
    m = get_model("sw_msw")
    assert m.last_stats is None          # untouched before any call
    v = m.solubility("co2", 323.15, 100.0, MI_1M)
    assert 0.5 < v < 2.0                 # sanity: ~1 mol/kgw CO2
    st = m.last_stats
    assert st is not None
    # SSI converged in a finite, plausible number of passes
    assert 1 <= st["outer_iters"] <= 800
    # 2 PR fugacity-kernel calls per SSI pass; 1 cubic solve per call
    assert st["helmholtz_evals"] == 2 * st["outer_iters"]
    assert st["inner_iters"] == st["helmholtz_evals"]


def test_sw_msw_stats_refresh_per_call():
    m = get_model("sw_msw")
    m.solubility("co2", 298.15, 50.0, MI_0)
    first = dict(m.last_stats)
    m.solubility("co2", 423.15, 600.0, MI_1M)
    assert m.last_stats is not first     # a fresh dict per call


def test_duan_last_stats_co2_closed_form():
    m = get_model("duan")
    v = m.solubility("co2", 323.15, 100.0, MI_1M)
    assert 0.5 < v < 2.0
    # Duan-Sun 2006 CO2 is fully closed form: all counters zero
    assert m.last_stats == {"outer_iters": 0, "inner_iters": 0,
                            "helmholtz_evals": 0}


def test_duan_last_stats_ch4_volume_iteration():
    m = get_model("duan")
    v = m.solubility("ch4", 323.15, 100.0, MI_1M)
    assert 0.05 < v < 0.5
    st = m.last_stats
    # no outer equilibrium loop; the DMW-1992b CH4 volume solve iterates
    assert st["outer_iters"] == 0
    assert 1 <= st["inner_iters"] <= 300
    assert st["helmholtz_evals"] == 0


# --------------------------------------------------------------- harness
def test_run_sweep_smoke_sw_msw(tmp_path):
    out = tmp_path / "cost_sweep_sw_msw.csv"
    path = rcs.run_sweep("sw_msw", repeats=2, limit=4, out=out)
    assert path == out and out.exists()
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    assert [r["gas"] for r in rows] == ["co2"] * 4     # lattice order
    for r in rows:
        assert r["model"] == "sw_msw"
        assert r["status"] == "ok"
        assert r["failed"] == "0"
        assert float(r["t_med_s"]) > 0.0
        assert float(r["t_min_s"]) <= float(r["t_med_s"]) * (1 + 1e-12)
        assert int(r["outer_iters"]) >= 1
        assert int(r["helmholtz_evals"]) == 2 * int(r["outer_iters"])
        assert float(r["value_molality"]) > 0.0


def test_run_sweep_records_unsupported_ch4_for_msw(tmp_path):
    # sw_msw is CO2-only: a lattice slice that reaches ch4 rows must
    # record them as unsupported, not failed.
    out = tmp_path / "cost_sweep_msw_full.csv"
    rcs.run_sweep("sw_msw", repeats=1, limit=None, out=out)
    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200              # 2 gases x 4 T x 5 P x 5 m
    ch4 = [r for r in rows if r["gas"] == "ch4"]
    assert ch4 and all(r["status"] == "unsupported" for r in ch4)
    assert all(r["failed"] == "0" for r in ch4)


# ------------------------------------------------------------ aggregator
def test_aggregate_merges(tmp_path):
    hdr = rcs.FIELDS

    def write(name, rows):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=hdr, restval="")
            w.writeheader()
            w.writerows(rows)

    def row(model, gas, status="ok", t=1e-3, outer=10, hev=20, **kw):
        r = {"model": model, "engine": "python", "gas": gas,
             "T_K": 298.15, "P_bar": 100.0, "m_NaCl": 0.0,
             "status": status, "failed": 0, "error": "",
             "repeats": 3}
        if status == "ok":
            r.update(value_molality=1.0, t_warmup_s=t, t_med_s=t,
                     t_min_s=t, outer_iters=outer, inner_iters=2 * outer,
                     helmholtz_evals=hev, extra_stats="")
        r.update(kw)
        return r

    write("cost_sweep_alpha.csv", [
        row("alpha", "co2", t=2e-3, outer=8, hev=16),
        row("alpha", "co2", t=4e-3, outer=12, hev=24),
        row("alpha", "ch4", status="unsupported"),
    ])
    write("cost_sweep_beta.csv", [
        row("beta", "co2", t=1e-2, outer=5, hev=""),
        row("beta", "co2", status="failed", failed=1,
            error="RuntimeError: x"),
    ])
    csv_path, md_path = rcs.aggregate(results_dir=tmp_path)
    assert csv_path.exists() and md_path.exists()
    with open(csv_path, newline="") as f:
        srows = {(r["model"], r["gas"]): r for r in csv.DictReader(f)}
    a = srows[("alpha", "co2")]
    assert a["n_ok"] == "2"
    assert math.isclose(float(a["t_med_s"]), 3e-3)
    assert math.isclose(float(a["mean_outer_iters"]), 10.0)
    assert math.isclose(float(a["mean_helmholtz_evals"]), 20.0)
    # t/eval: median of (2e-3/16, 4e-3/24) in us
    expect = sorted([2e-3 / 16, 4e-3 / 24])
    med = (expect[0] + expect[1]) / 2 * 1e6
    # summary csv rounds to 6 significant figures
    assert math.isclose(float(a["t_per_helmholtz_eval_us"]), med,
                        rel_tol=1e-5)
    assert srows[("alpha", "ch4")]["n_unsupported"] == "1"
    b = srows[("beta", "co2")]
    assert b["n_ok"] == "1" and b["n_failed"] == "1"
    # un-countable kernel -> blank/NaN t_per_eval, not a crash
    assert b["t_per_helmholtz_eval_us"] in ("", "nan")
    # markdown has one line per group
    md = md_path.read_text()
    assert "| alpha | co2 |" in md and "| beta | co2 |" in md


def test_extra_stats_split():
    outer, inner, hev, extra = rcs._split_stats(
        {"outer_iters": 3, "inner_iters": None, "helmholtz_evals": 7,
         "n_root_attempts": 2})
    assert (outer, inner, hev) == (3, "", 7)
    assert json.loads(extra) == {"n_root_attempts": 2}
    assert rcs._split_stats(None) == ("", "", "", "")
