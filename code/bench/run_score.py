"""CLI: score one benchmark model against the database.

Usage (from ``code/``, system python or the venv
interpreter depending on the model — see bench/models/__init__.py)::

    PYTHONPATH=. python3 bench/run_score.py --model sw_msw
    PYTHONPATH=. python3 bench/run_score.py --model duan \
        --props solubility_molality --nproc 4 --limit 200
    PYTHONPATH=. <SAFT python> bench/run_score.py --model epcsaft

Outputs in ``bench/results/`` (created on demand):

- ``<model>_score.csv``     per-row: inputs, status, pred, dev,
  dev_kind, t_s, error, cached
- ``<model>_summary.csv``   grouped metrics (slice x property x gas x
  salts x source, plus per-property and grand 'ALL' rows)
- ``<model>_scorecard.md``  compact human-readable scorecard

Design decisions: the script only orchestrates (argument parsing,
file writing, scorecard rendering); all scoring semantics live in
:mod:`bench.core.scoring`. ``--fresh`` re-evaluates every loaded row
and OVERWRITES its cache entries (after a model-code fix the cache
would otherwise replay stale results — parameter changes invalidate
automatically, code changes cannot). It does not merely bypass the
cache: the freshly computed rows are persisted, so the next ordinary
run serves the corrected values. Only the rows actually loaded are
replaced, so ``--fresh --limit N`` refreshes that subset and leaves
the rest of the cache intact. ``--limit`` truncates the loaded rows
(smoke runs). The
scorecard shows the slice='all' per-property overview, the storage /
high-m condition slices, and the five worst scored points; timing is
the median over evaluated rows with the engine string as caveat.

``--stress`` scores in stress mode (bench/core/scoring.py stress-mode
docs): POLICY validity guards are bypassed (structural Unsupported is
unchanged), the cache uses a separate stress hash, and all outputs
get a ``_stress`` filename suffix so in-domain results files are
never overwritten.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

# allow "python bench/run_score.py" from code/ without PYTHONPATH
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.core import scoring  # noqa: E402


def _fmt(x, nd=3):
    if x != x:  # NaN
        return "-"
    return f"{x:.{nd}f}"


def _fmt_t(x):
    """Adaptive timing format (fast flashes are sub-millisecond)."""
    if x != x:
        return "-"
    return f"{x:.2e}" if x < 1e-3 else f"{x:.4f}"


def render_scorecard(model_name: str, scored, summary) -> str:
    """Compact markdown scorecard from score() outputs."""
    engine = summary["engine"].iloc[0] if len(summary) else "?"
    phash = summary["params_hash"].iloc[0] if len(summary) else "?"
    n = len(scored)
    counts = scored["status"].value_counts().to_dict()
    t_med = scored["t_s"].median()
    lines = [
        f"# Scorecard: {model_name}",
        "",
        f"- generated: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC",
        f"- engine: {engine} (timing caveat: language differs "
        f"between models)",
        f"- params hash: {phash}",
        f"- rows: {n} total | ok {counts.get('ok', 0)} | failed "
        f"{counts.get('failed', 0)} | unsupported "
        f"{counts.get('unsupported', 0)} | absent "
        f"{counts.get('absent', 0)}",
        f"- median wall-clock per point: {_fmt_t(t_med)} s",
        "",
    ]

    def table(block, title):
        if not len(block):
            return
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| property | gas | salts | source | N | AAD | "
                     "bias | worst | fail | unsup | absent | t_med [s] |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for r in block.to_dict("records"):
            unit = "%" if r["dev_kind"] == "rel%" else ""
            lines.append(
                f"| {r['property']} | {r['gas'] or '-'} | {r['salts']} | "
                f"{r['source']} | {r['N']} | {_fmt(r['aad'])}{unit} | "
                f"{_fmt(r['bias'])}{unit} | {_fmt(r['worst'])}{unit} | "
                f"{r['n_failed']} | {r['n_unsupported']} | "
                f"{r['n_absent']} | {_fmt_t(r['t_med_s'])} |")
        lines.append("")

    overall = summary[(summary["slice"] == "all")
                      & (summary["gas"] == "ALL")
                      & (summary["property"] != "ALL")]
    table(overall, "Overview (all rows, per property)")
    for slc, title in (("storage", "Storage window "
                        "(297-433 K, P >= 50 bar, solubility)"),
                       ("high_m", "High salinity (total molality >= 4)")):
        blk = summary[(summary["slice"] == slc)
                      & (summary["gas"] == "ALL")
                      & (summary["property"] != "ALL")]
        table(blk, title)

    ok = scored[scored["status"] == "ok"]
    if len(ok):
        worst = ok.reindex(ok["dev"].abs().sort_values(ascending=False)
                           .index).head(5)
        lines.append("## Worst points")
        lines.append("")
        lines.append("| property | source | T [K] | P [bar] | salts | "
                     "obs | pred | dev |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for r in worst.to_dict("records"):
            unit = "%" if r["dev_kind"] == "rel%" else ""
            lines.append(
                f"| {r['property']} | {r['source']} | "
                f"{_fmt(r['T_K'], 1)} | {_fmt(r['P_bar'], 1)} | "
                f"{r['salts']} | {r['value']:.5g} | {r['pred']:.5g} | "
                f"{_fmt(r['dev'], 2)}{unit} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Score one benchmark model against the database.")
    ap.add_argument("--model", required=True,
                    help="registry name (see bench/models/__init__.py)")
    ap.add_argument("--props", nargs="+", default=None,
                    metavar="PROP",
                    help="restrict to these property families "
                         f"(default: all of {list(scoring.SCORED_PROPS)})")
    ap.add_argument("--nproc", type=int, default=1,
                    help="worker processes (spawn pool; default 1)")
    ap.add_argument("--limit", type=int, default=None,
                    help="truncate to the first N rows (smoke runs)")
    ap.add_argument("--cache-dir", default=None,
                    help="directory of the per-model result cache "
                         "(default bench/cache).  Concurrent re-scores of "
                         "the same model (the cross-validation folds) MUST "
                         "each use their own: they share one parquet file "
                         "otherwise and a read can hit a half-written copy.")
    ap.add_argument("--fresh", action="store_true",
                    help="re-evaluate every loaded row and overwrite its "
                         "cache entries (e.g. after a model code fix; "
                         "param changes invalidate automatically, code "
                         "changes cannot). Only loaded rows are replaced")
    ap.add_argument("--results-dir", default=None,
                    help="override bench/results/")
    ap.add_argument("--params-from", default=None, metavar="CKPT",
                    help="refit checkpoint json (run_refit output): "
                         "score with its fitted parameters; outputs "
                         "are suffixed _refit")
    ap.add_argument("--stress", action="store_true",
                    help="stress mode: bypass POLICY validity guards "
                         "(models still raise Unsupported for "
                         "structurally missing parameters); separate "
                         "cache hash; outputs are suffixed _stress")
    args = ap.parse_args(argv)

    params = None
    tag = ""
    if args.params_from:
        import json
        ck = json.loads(Path(args.params_from).read_text())
        xb = ck["x_best"]
        params = dict(xb) if isinstance(xb, dict) else \
            dict(zip(ck["param_names"], xb))
        tag = "_refit"
        print(f"[run_score] refit params from {args.params_from} "
              f"(done={ck.get('done')}, cost {ck.get('cost'):.4g})")
    if args.stress:
        tag += "_stress"
        print("[run_score] STRESS MODE: policy validity guards "
              "bypassed; structural Unsupported unchanged")

    rows = scoring.load_rows(props=args.props, limit=args.limit)
    print(f"[run_score] {len(rows)} rows loaded "
          f"(props={args.props or 'all'}, limit={args.limit})")
    scored, summary = scoring.score(args.model, rows, nproc=args.nproc,
                                    use_cache=not args.fresh,
                                    params=params, stress=args.stress,
                                    cache_dir=args.cache_dir)

    results_dir = (Path(args.results_dir) if args.results_dir
                   else scoring.RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    p_score = results_dir / f"{args.model}{tag}_score.csv"
    p_summary = results_dir / f"{args.model}{tag}_summary.csv"
    p_card = results_dir / f"{args.model}{tag}_scorecard.md"
    scored.to_csv(p_score, index=False)
    summary.to_csv(p_summary, index=False)
    p_card.write_text(render_scorecard(args.model + tag, scored, summary))

    counts = scored["status"].value_counts().to_dict()
    print(f"[run_score] statuses: {counts}")
    print(f"[run_score] wrote {p_score}")
    print(f"[run_score] wrote {p_summary}")
    print(f"[run_score] wrote {p_card}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
