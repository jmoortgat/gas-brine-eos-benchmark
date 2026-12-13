"""Computational-cost and iteration-count sweep for the EoS benchmark.

Motivation: computational cost is decisive for adoption in reservoir
simulation.  The scoring runs produce incidental per-row timings that
mix multiprocessing, cache effects and machines; this harness instead
times every model on ONE controlled, identical lattice, in a single
process, with warmup + repeated timed calls, and records the per-call
iteration counters exposed by the lightweight ``last_stats``
instrumentation convention.

The ``last_stats`` convention (models opt in; base.py is untouched)
--------------------------------------------------------------------
After every ``solubility()`` call an instrumented model sets an
attribute ``last_stats`` -- a dict with at least the keys

- ``outer_iters``     : iterations of the outermost equilibrium loop
  (SSI passes and/or Newton steps on the phase-split unknowns),
- ``inner_iters``     : nested-solve iterations summed over the call
  (association-site convergence, MSA/DH screening solves, density /
  volume-root iterations, EoS volume successive substitution),
- ``helmholtz_evals`` : evaluations of the model's single hot
  residual-Helmholtz / fugacity kernel (the language-normalizable
  work unit),

each an int, or None where the quantity is not observable for that
model (opaque compiled engine, un-instrumented third-party solver).
Models may add extra breakdown keys; the harness serializes those
into the ``extra_stats`` column.  Per-model definitions and caveats
are documented next to each instrumentation point in
``bench/models/*``.

Usage (single process; run each model under its required interpreter)::

    PYTHONPATH=. python3 bench/run_cost_sweep.py --model sw_msw
    PYTHONPATH=. python3 bench/run_cost_sweep.py --model duan --repeats 5
    PYTHONPATH=. <SAFT python> bench/run_cost_sweep.py --model epcsaft
    PYTHONPATH=. python3 bench/run_cost_sweep.py --aggregate

Outputs: ``bench/results/cost_sweep_<model>.csv`` per model and, from
``--aggregate``, ``bench/results/cost_sweep_summary.{csv,md}``.

Grid design notes:

- NaCl molality 3.4 (not 4) keeps the point inside e-PR-CPA's 3.5
  mol/kgw gas-brine validity guard; the 6 m rows are Unsupported for
  e-PR-CPA and are recorded with status ``unsupported`` (skipped), as
  are gases a model does not carry.
- Every point gets 1 untimed warmup call (also the support/failure
  probe, and it absorbs one-time cache construction such as the sgtpy
  eos-object build) followed by ``--repeats`` timed calls with
  ``time.perf_counter``; the median and minimum are recorded.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

# allow "python bench/run_cost_sweep.py" from code/ without PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.core.base import Unsupported  # noqa: E402

# ------------------------------------------------------------------ grid
GASES = ("co2", "ch4")
T_GRID = (298.15, 323.15, 373.15, 423.15)           # K
P_GRID = (10.0, 50.0, 100.0, 300.0, 600.0)          # bar
M_GRID = (0.0, 1.0, 2.0, 3.4, 6.0)                  # mol NaCl / kg water

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# fixed CSV schema (stable column order)
FIELDS = [
    "model", "engine", "gas", "T_K", "P_bar", "m_NaCl",
    "status", "failed", "error",
    "value_molality", "repeats", "t_warmup_s", "t_med_s", "t_min_s",
    "outer_iters", "inner_iters", "helmholtz_evals", "extra_stats",
]

_CORE_STAT_KEYS = ("outer_iters", "inner_iters", "helmholtz_evals")


def iter_grid():
    """Yield (gas, T_K, P_bar, m_NaCl) over the fixed lattice."""
    for gas in GASES:
        for T in T_GRID:
            for P in P_GRID:
                for m in M_GRID:
                    yield gas, T, P, m


def _mi_nacl(m):
    """6-ion vector (Na, Cl, K, Ca, Mg, SO4) for an NaCl brine."""
    return (m, m, 0.0, 0.0, 0.0, 0.0)


def _split_stats(stats):
    """(outer, inner, hevals, extra_json) from a last_stats dict."""
    if not isinstance(stats, dict):
        return "", "", "", ""
    core = [stats.get(k, None) for k in _CORE_STAT_KEYS]
    core = ["" if v is None else v for v in core]
    extra = {k: v for k, v in stats.items() if k not in _CORE_STAT_KEYS}
    return (*core, json.dumps(extra, sort_keys=True) if extra else "")


# ----------------------------------------------------------------- sweep
def run_sweep(model_name, repeats=3, limit=None, out=None):
    """Run the fixed lattice for one model; returns the output path.

    Single process, sequential points.  Per point: one untimed warmup
    call (support/failure probe), then ``repeats`` timed calls; the
    stats dict is read after the last timed call (deterministic per
    point, so all repeats produce identical counters).
    """
    from bench.models import get_model

    model = get_model(model_name)
    rows = []
    points = list(iter_grid())
    if limit is not None:
        points = points[:limit]
    for gas, T, P, m in points:
        mi = _mi_nacl(m)
        row = {"model": model_name, "engine": model.engine, "gas": gas,
               "T_K": T, "P_bar": P, "m_NaCl": m, "repeats": repeats,
               "failed": 0, "error": ""}
        t0 = time.perf_counter()
        try:
            val = model.solubility(gas, T, P, mi)
            # bench.core.scoring demotes a non-finite prediction to
            # 'failed'; this driver did not, so a model that returned
            # NaN instead of raising was timed as a successful point and
            # its cost entered the comparison table.  Same rule here.
            if not math.isfinite(float(val)):
                raise RuntimeError(f"non-finite prediction {val!r}")
            row["t_warmup_s"] = time.perf_counter() - t0
        except Unsupported as exc:
            row.update(status="unsupported", error=str(exc)[:200])
            rows.append(row)
            continue
        except Exception as exc:            # solver failure
            row.update(status="failed", failed=1,
                       error=f"{type(exc).__name__}: {exc}"[:200])
            rows.append(row)
            continue
        times = []
        try:
            for _ in range(repeats):
                t0 = time.perf_counter()
                val = model.solubility(gas, T, P, mi)
                times.append(time.perf_counter() - t0)
        except Exception as exc:            # failure on a timed repeat
            row.update(status="failed", failed=1,
                       error=f"{type(exc).__name__}: {exc}"[:200])
            rows.append(row)
            continue
        outer, inner, hev, extra = _split_stats(
            getattr(model, "last_stats", None))
        row.update(status="ok", value_molality=val,
                   t_med_s=statistics.median(times), t_min_s=min(times),
                   outer_iters=outer, inner_iters=inner,
                   helmholtz_evals=hev, extra_stats=extra)
        rows.append(row)
        print(f"[{model_name}] {gas} T={T} P={P} m={m}: "
              f"{row['status']} t_med={row.get('t_med_s', float('nan')):.4g}s",
              flush=True)

    out = Path(out) if out else RESULTS_DIR / f"cost_sweep_{model_name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, restval="")
        w.writeheader()
        w.writerows(rows)
    n_ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"[{model_name}] wrote {out} ({len(rows)} rows, {n_ok} ok)")
    return out


# ------------------------------------------------------------- aggregate
def _median(vals):
    return statistics.median(vals) if vals else float("nan")


def _p95(vals):
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = max(0, min(len(s) - 1, int(round(0.95 * (len(s) - 1)))))
    return s[idx]


def _mean(vals):
    return statistics.fmean(vals) if vals else float("nan")


def _num(row, key):
    v = row.get(key, "")
    if v in ("", None):
        return None
    return float(v)


def aggregate(results_dir=None, out_base=None):
    """Merge all cost_sweep_<model>.csv into cost_sweep_summary.{csv,md}.

    One summary row per (model, gas): point counts by status, median /
    p95 wall-clock per point, mean iteration counters, mean Helmholtz-
    kernel evaluations per point, and the language-normalized metric
    time-per-Helmholtz-eval (median over points of t_med / evals),
    where countable.  Returns (csv_path, md_path).
    """
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    files = sorted(p for p in rdir.glob("cost_sweep_*.csv")
                   if not p.name.startswith("cost_sweep_summary"))
    if not files:
        raise FileNotFoundError(f"no cost_sweep_*.csv files in {rdir}")
    groups = {}          # (model, gas) -> list of row dicts
    for path in files:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                groups.setdefault((row["model"], row["gas"]), []).append(row)

    header = ["model", "gas", "engine", "n_ok", "n_unsupported",
              "n_failed", "t_med_s", "t_p95_s", "mean_outer_iters",
              "mean_inner_iters", "mean_helmholtz_evals",
              "t_per_helmholtz_eval_us"]
    out_rows = []
    for (mdl, gas), rows in sorted(groups.items()):
        ok = [r for r in rows if r["status"] == "ok"]
        tm = [_num(r, "t_med_s") for r in ok]
        tm = [t for t in tm if t is not None]
        outer = [v for r in ok if (v := _num(r, "outer_iters")) is not None]
        inner = [v for r in ok if (v := _num(r, "inner_iters")) is not None]
        hev = [v for r in ok if (v := _num(r, "helmholtz_evals")) is not None]
        tph = [1e6 * _num(r, "t_med_s") / _num(r, "helmholtz_evals")
               for r in ok
               if _num(r, "helmholtz_evals") not in (None, 0.0)
               and _num(r, "t_med_s") is not None]
        out_rows.append({
            "model": mdl, "gas": gas,
            "engine": rows[0]["engine"],
            "n_ok": len(ok),
            "n_unsupported": sum(r["status"] == "unsupported"
                                 for r in rows),
            "n_failed": sum(r["status"] == "failed" for r in rows),
            "t_med_s": _median(tm), "t_p95_s": _p95(tm),
            "mean_outer_iters": _mean(outer),
            "mean_inner_iters": _mean(inner),
            "mean_helmholtz_evals": _mean(hev),
            "t_per_helmholtz_eval_us": _median(tph),
        })

    base = Path(out_base) if out_base else rdir / "cost_sweep_summary"
    csv_path = base.with_suffix(".csv")
    md_path = base.with_suffix(".md")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in out_rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                        for k, v in r.items()})

    def fmt(v, nd=3):
        if isinstance(v, float):
            if v != v:
                return "-"
            return f"{v:.2e}" if abs(v) < 1e-3 and v != 0 else f"{v:.{nd}g}"
        return str(v)

    lines = [
        "# Cost sweep summary",
        "",
        "Controlled common lattice: gases co2/ch4, T in {298.15, 323.15,"
        " 373.15, 423.15} K, P in {10, 50, 100, 300, 600} bar, NaCl"
        " molality in {0, 1, 2, 3.4, 6}; single process, 1 warmup +"
        " timed repeats (median reported). Iteration-counter definitions"
        " are per-model (see the instrumentation comments in"
        " bench/models/*). Timing caveat: engine languages differ;"
        " t/Helmholtz-eval is the language-normalized metric where the"
        " kernel is countable.",
        "",
        "| model | gas | engine | ok | unsup | fail | t_med [s] |"
        " t_p95 [s] | outer it | inner it | Helmholtz evals |"
        " t/eval [us] |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in out_rows:
        lines.append(
            f"| {r['model']} | {r['gas']} | {r['engine']} | {r['n_ok']} |"
            f" {r['n_unsupported']} | {r['n_failed']} |"
            f" {fmt(r['t_med_s'])} | {fmt(r['t_p95_s'])} |"
            f" {fmt(r['mean_outer_iters'])} | {fmt(r['mean_inner_iters'])} |"
            f" {fmt(r['mean_helmholtz_evals'])} |"
            f" {fmt(r['t_per_helmholtz_eval_us'])} |")
    md_path.write_text("\n".join(lines) + "\n")
    print(f"wrote {csv_path} and {md_path} ({len(out_rows)} groups)")
    return csv_path, md_path


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="registry entry to sweep")
    ap.add_argument("--repeats", type=int, default=3,
                    help="timed repeats per point (default 3)")
    ap.add_argument("--limit", type=int, default=None,
                    help="only the first N lattice points (smoke runs)")
    ap.add_argument("--out", default=None,
                    help="output csv (default bench/results/"
                         "cost_sweep_<model>.csv)")
    ap.add_argument("--aggregate", action="store_true",
                    help="merge all cost_sweep_*.csv into "
                         "cost_sweep_summary.{csv,md}")
    args = ap.parse_args(argv)
    if args.aggregate:
        aggregate()
        return
    if not args.model:
        ap.error("--model is required (or use --aggregate)")
    run_sweep(args.model, repeats=args.repeats, limit=args.limit,
              out=args.out)


if __name__ == "__main__":
    main()
