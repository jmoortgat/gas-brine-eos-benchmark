"""CLI for the generic refit driver (Phase C published-vs-reoptimized).

Usage (from the code/ directory, or anywhere — the script fixes its
own import path):

    python bench/run_refit.py --model sw_liu2022 \
        --props solubility_molality --gases co2 --salts NaCl \
        --max-rows-per-group 3 --budget 3600 --nproc 4 --tag demo

    # expensive engines run on the project venv:
    <SAFT python> bench/run_refit.py --model epcsaft ...

Checkpoints land in bench/results/refit_<model>_<tag>.json and are
resumable: rerun the identical command after a budget exhaustion and
the fit continues from the best-so-far point (the checkpoint stores
the selected row ids, and the driver refuses to resume onto a
different row selection).

On completion the script prints the published-vs-refit parameter
table, the per-family error table (published AAD% next to refit
AAD%), and the objective improvement.

Model names: resolved via bench.models.REGISTRY when present, else
the bootstrap map in bench.core.refit._fallback_factories (which
includes the per-variant names sw_original / sw_msw / sw_liu2022 /
sw_liu2022_ascomputed, duan_sun_co2, duan_mao_ch4, e_pr_cpa,
epcsaft, esaft_vr_mie, ecpa_ours).

Design notes
------------
* --props takes the database property vocabulary (see
  bench/data/README.md).  Passing both solubility_molality and
  xc_saltfree fits the SAME measurements on two bases (documented in
  bench.core.refit); the default is molality only.
* Quality-'U' rows are excluded (refit.load_rows default).
* --tags fit-eligible restricts to rows that respect the train/test
  split for OUR eCPA; for the other models all rows are legitimate
  training data (plan: "usable as training data by the refit harness
  for any model"), hence no tag filter by default.
* --balance turns on the sqrt(B_f/N_f) per-family weights (B=1); with
  a single property family it is a pure rescaling and is off by
  default.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import socket
import sys
from pathlib import Path

if __package__ in (None, ""):              # `python bench/run_refit.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.core import refit               # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BENCH_DIR / "results"


def _paper_map():
    import csv
    from bench.core import cv
    with open(cv.GROUPS_CSV, newline="") as f:
        return {r["source"]: r["paper"] for r in csv.DictReader(f)}


def _csv_list(s):
    return [t.strip() for t in s.split(",") if t.strip()]


# --------------------------------------------------------- provenance
def _md5(path):
    try:
        return hashlib.md5(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def _fingerprint(data_dir=None):
    """md5 of every file that can move a refit result.

    Everything under bench/core and bench/models (the solvers), the
    two drivers, and the database CSVs.  The ms-eCPA entrants
    additionally depend on the ms-eCPA kernel, which lives outside
    this tree, so its python package, Fortran sources, parameter files
    and the phase-4 checkpoint are fingerprinted too when present.
    A result whose code fingerprint is unknown is not reproducible.
    """
    out = {}
    root = BENCH_DIR.parent                            # code/
    for sub in ("bench/core", "bench/models"):
        for p in sorted((root / sub).rglob("*.py")):
            if "__pycache__" in p.parts:
                continue
            out[str(p.relative_to(root))] = _md5(p)
    for name in ("bench/run_refit.py", "bench/run_score.py"):
        out[name] = _md5(root / name)
    ddir = Path(data_dir) if data_dir else refit.DATA_DIR
    for csv_name in sorted(set(refit._PROP_FILES.values())):
        p = ddir / csv_name
        if p.exists():
            out[f"data/{csv_name}"] = _md5(p)
    # ms-eCPA kernel (outside this repo; see bench.models.ecpa_ours)
    try:
        from bench.models.ecpa_ours.adapter import MS_CODE, CHECKPOINT
    except Exception:
        return out
    if MS_CODE.exists():
        for pat in ("ecpa_ms/*.py", "ms_ecpa/*.py", "fortran/src/*.f90",
                    "fortran/params/*.par", "fortran/tools/*.py",
                    "pilot_studies/phase4_cofit_2026_07/phase4_cofit.py"):
            for p in sorted(MS_CODE.glob(pat)):
                out[f"MS_CODE/{p.relative_to(MS_CODE)}"] = _md5(p)
        if CHECKPOINT.exists():
            out[f"MS_CODE/{CHECKPOINT.relative_to(MS_CODE)}"] = \
                _md5(CHECKPOINT)
    try:
        from bench.models.ecpa_ours.kernel_pin import KERNEL
        out["MS_KERNEL"] = dict(KERNEL)
    except Exception:
        pass
    lib = os.environ.get("ECPA_LIB")
    if lib:
        out[f"ECPA_LIB:{lib}"] = _md5(lib)
    # ms-eCPA+(PR) (bench.models.ecpa_plus_pr): the PR package and
    # libecpa_plus_pr (paths only; the adapter module imports no model code)
    try:
        from bench.models.ecpa_plus_pr.adapter import PR_CODE
        for pat in ("ms_ecpa_plus/pr/core/*.py", "ms_ecpa_plus/pr/*.py",
                    "ms_ecpa_plus/pr/fortran/src/*.f90",
                    "ms_ecpa_plus/pr/params/*.json",
                    "ms_ecpa_plus/pr/fortran/build_plus/libecpa_plus_pr.*"):
            for p in sorted(PR_CODE.glob(pat)):
                out[f"PR_CODE/{p.relative_to(PR_CODE)}"] = _md5(p)
    except Exception:
        pass
    # ms-eCPA+ V2 (bench.models.ecpa_plus_v2): the ms-eCPA+ layer and route
    # code, the ms-eCPA kernel and the compiled libecpa_plus.
    try:
        from bench.models.ecpa_plus_v2.adapter import (MS_ECPA_ROOT,
                                                       PLUS_CODE)
    except Exception:
        return out
    for root, tag, pats in (
            (PLUS_CODE, "PLUS_CODE",
             ("ms_ecpa_plus/*.py", "ms_ecpa_plus/fortran/*.py",
              "ms_ecpa_plus/fortran/src/*.f90",
              "ms_ecpa_plus/fortran/build/libecpa_plus.*",
              "ms_ecpa_plus/refit/refit_iv.py", "ms_ecpa_plus/refit/validation_iv.py",
              "ms_ecpa_plus/refit/brackets_phase4.json")),
            (MS_ECPA_ROOT, "MS_ECPA_ROOT",
             ("ms_ecpa/*.py", "fitting/*.py", "fortran/src/*.f90",
              "fortran/tools/*.py"))):
        if root.exists():
            for pat in pats:
                for p in sorted(root.glob(pat)):
                    out[f"{tag}/{p.relative_to(root)}"] = _md5(p)
    return out


def _model_code(model):
    """Commits of the external model checkouts (ms-eCPA+ V2 entrants)."""
    if model.startswith("ecpa_plus_pr"):
        from bench.models.ecpa_plus_pr.adapter import code_identity as ci
        return ci()
    if not model.startswith("ecpa_plus_v2"):
        return None
    from bench.models.ecpa_plus_v2.adapter import code_identity
    return code_identity()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Generic published-vs-reoptimized refit driver")
    ap.add_argument("--model", required=True,
                    help="registry / fallback model name")
    ap.add_argument("--props", default="solubility_molality",
                    help="comma list of property families "
                         "(default solubility_molality)")
    ap.add_argument("--gases", default=None,
                    help="comma list, e.g. co2,ch4 (default: all)")
    ap.add_argument("--salts", default=None,
                    help="comma list of salt labels, e.g. NaCl,water")
    ap.add_argument("--tags", default=None,
                    help="comma list restricting train/test tag, "
                         "e.g. fit-eligible")
    ap.add_argument("--tmin", type=float, default=None)
    ap.add_argument("--tmax", type=float, default=None)
    ap.add_argument("--pmin", type=float, default=None)
    ap.add_argument("--pmax", type=float, default=None)
    ap.add_argument("--budget", type=float, default=None, metavar="S",
                    help="wall-clock budget in seconds (resumable)")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--max-rows-per-group", type=int, default=None,
                    help="stratified thinning per (gas, salt, source)")
    ap.add_argument("--seed", type=int, default=0,
                    help="subset-selection seed (recorded)")
    ap.add_argument("--tag", default="default",
                    help="checkpoint tag -> results/refit_<model>_<tag>.json")
    ap.add_argument("--balance", action="store_true",
                    help="per-family sqrt(1/N_f) balance weights")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--stop-after-nfev", type=int, default=None,
                    help="stop after N objective evaluations (testing)")
    ap.add_argument("--parallel-jac", action="store_true",
                    help="batch the finite-difference Jacobian columns "
                         "over the worker pool ((column x row) tiling; "
                         "bit-identical trajectory, see bench.core.refit)")
    ap.add_argument("--thin-by-family", action="store_true",
                    help="put the property family in the thinning group "
                         "key, so each family gets its own quota and a "
                         "narrow-scope objective selects exactly the "
                         "rows a wide-scope one does (see "
                         "bench.core.refit.stratified_subset)")
    ap.add_argument("--ftol", type=float, default=1e-8)
    ap.add_argument("--xtol", type=float, default=1e-8)
    ap.add_argument("--gtol", type=float, default=1e-8)
    ap.add_argument("--max-nfev", type=int, default=None,
                    help="cap on least_squares' own evaluation count; "
                         "default None = scipy's 100*n_params, which is "
                         "a SILENT budget. Exceeding it is recorded as "
                         "NOT converged.")
    ap.add_argument("--objective", choices=("sigma", "aad"),
                    default="sigma",
                    help="sigma: r=w(model-obs)/sigma (rounds u1/u2); "
                         "aad: sum r^2 = sum over families of the "
                         "paper's per-family AAD (round uD, no sigma, "
                         "no floors; --balance is ignored)")
    ap.add_argument("--split-gas-families", default=None,
                    metavar="GASES",
                    help="round uD3: comma list of gases (e.g. co2,ch4) "
                         "whose solubility_molality / xc_saltfree / y_h2o "
                         "rows are separate AAD families; other gases "
                         "pooled per property")
    ap.add_argument("--x0-from", default=None, metavar="CKPT",
                    help="start from x_best of this checkpoint json "
                         "(fresh fits only; the prescreen and the "
                         "published cost stay at the published point)")
    ap.add_argument("--x0-label", default=None,
                    help="label recorded for the start point")
    ap.add_argument("--thin-by-paper", action="store_true",
                    help="thinning quota per PUBLICATION (bench/data/"
                         "source_groups.csv 'paper'), not per source cell; "
                         "GasBrineBench stores some papers one cell per data "
                         "file")
    ap.add_argument("--cv-fold", type=int, default=None, metavar="F",
                    help="grouped cross-validation: hold out fold F (every "
                         "row of the cross-validatable cells whose source "
                         "group is assigned to F, bench.core.cv); the fit "
                         "sees all other rows.  The held-out row set is "
                         "written into the checkpoint objective.")
    ap.add_argument("--cv-folds-file", default=None,
                    help="group -> fold CSV (default bench/data/cv_folds_k10.csv)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    t_range = ((args.tmin if args.tmin is not None else -1e30,
                args.tmax if args.tmax is not None else 1e30)
               if (args.tmin is not None or args.tmax is not None) else None)
    p_range = ((args.pmin if args.pmin is not None else -1e30,
                args.pmax if args.pmax is not None else 1e30)
               if (args.pmin is not None or args.pmax is not None) else None)

    rows = refit.load_rows(
        props=_csv_list(args.props),
        gases=_csv_list(args.gases) if args.gases else None,
        salts=_csv_list(args.salts) if args.salts else None,
        tags=_csv_list(args.tags) if args.tags else None,
        t_range=t_range, p_range=p_range, data_dir=args.data_dir)
    if not rows:
        print("no rows matched the filters", file=sys.stderr)
        return 2

    cv_info = None
    if args.cv_fold is not None:
        from bench.core import cv
        gmap = cv.source_group_map()
        fpath = Path(args.cv_folds_file) if args.cv_folds_file else cv.FOLDS_CSV
        fmap = cv.fold_map(fpath)
        cvc = cv.cv_cells(rows, gmap)          # on the FULL row set
        train, test = cv.split_rows(rows, args.cv_fold, gmap, fmap, cvc)
        if not test:
            print(f"fold {args.cv_fold} holds out no rows", file=sys.stderr)
            return 2
        cv_info = dict(
            fold=args.cv_fold, folds_file=str(fpath), folds_md5=_md5(fpath),
            groups_md5=_md5(cv.GROUPS_CSV), min_groups=cv.MIN_GROUPS,
            cv_cells=sorted("/".join(c) for c in cvc),
            heldout_groups=sorted(g for g, f in fmap.items()
                                  if f == args.cv_fold),
            n_rows_before_split=len(rows), n_train=len(train),
            n_heldout=len(test),
            heldout_row_ids=sorted(r.row_id for r in test))
        print(f"[run_refit] CV fold {args.cv_fold}: {len(test)} rows held "
              f"out ({len(cv_info['heldout_groups'])} groups), "
              f"{len(train)} rows offered to the fit", flush=True)
        rows = train

    ckpt = RESULTS_DIR / f"refit_{args.model}_{args.tag}.json"
    x_start, x0_md5 = None, None
    if args.x0_from:
        x_start = json.loads(Path(args.x0_from).read_text())["x_best"]
        x0_md5 = _md5(args.x0_from)

    # ---- the objective, written into the checkpoint verbatim -------
    # A checkpoint that does not carry its own objective definition is
    # not reproducible: the round-1/round-2 checkpoints written before
    # 2026-09-14 had to have their objective decoded from the selected
    # row ids, and one of them turned out to contain families the
    # paper described it as excluding.
    _relf = Path(__file__).resolve().parent / "data" / "GBB_RELIABLE.csv"
    objective = dict(
        argv=list(sys.argv if argv is None else argv),
        reliable_md5=(_md5(_relf) if _relf.exists() else None),
        props=_csv_list(args.props),
        gases=(_csv_list(args.gases) if args.gases else "all"),
        salts=(_csv_list(args.salts) if args.salts else "all"),
        tags=(_csv_list(args.tags) if args.tags else "all"),
        exclude_tags=sorted(refit.EXCLUDED_TAGS),
        exclude_quality=["U"],
        t_range=t_range, p_range=p_range,
        max_rows_per_group=args.max_rows_per_group,
        thin_by_family=bool(args.thin_by_family),
        thin_by_paper=bool(args.thin_by_paper),
        seed=args.seed,
        objective_kind=args.objective,
        split_gases=(_csv_list(args.split_gas_families)
                     if args.split_gas_families else None),
        family_rule=(("per property, except solubility_molality / "
                      "xc_saltfree / y_h2o: one family per gas in "
                      "split_gases plus one pooled 'other' family per "
                      "property; every family weight one")
                     if args.split_gas_families else "per property"),
        balance=("built into the AAD objective (1/N_family)"
                 if args.objective == "aad" else
                 "sqrt(1/N_family)" if args.balance else "none (w=1)"),
        penalty_sigma=refit.PENALTY_SIGMA,
        sigma_policy=("none: AAD objective, no sigma, no floors"
                      if args.objective == "aad" else
                      "max(row uncertainty, family floor)"),
        sigma_defaults={k: list(v)
                        for k, v in refit.SIGMA_DEFAULTS.items()},
        aad=(dict(definition="sum_f mean_{i in f} |dev_i|; dev = "
                             "100(pred-obs)/obs for EVERY family",
                  note=("phi_osm and psat_ratio are RELATIVE (%) in the "
                        "uD objective, while the paper reports them as "
                        "absolute deviations; the re-score writes both"),
                  abs_families_in_objective=sorted(refit.AAD_ABS_PROPS),
                  abs_families_in_paper=sorted(refit.PAPER_ABS_PROPS),
                  residual="dev/sqrt(N_f*sqrt(dev^2+delta^2))",
                  delta=refit.AAD_DELTA, penalty=refit.AAD_PENALTY)
             if args.objective == "aad" else None),
        x0_from=args.x0_from, x0_md5=x0_md5, x0_label=args.x0_label,
        convergence=dict(method="trf", ftol=args.ftol, xtol=args.xtol,
                         gtol=args.gtol, max_nfev=args.max_nfev,
                         diff_step=1e-3,
                         done_requires="least_squares status > 0"),
        data_dir=str(Path(args.data_dir) if args.data_dir
                     else refit.DATA_DIR),
        n_rows_loaded=len(rows),
        cv=cv_info,
        nproc=args.nproc, parallel_jac=bool(args.parallel_jac),
        budget_s=args.budget, stop_after_nfev=args.stop_after_nfev,
        interpreter=sys.executable,
        python=platform.python_version(),
        host=socket.gethostname(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        slurm_nodelist=os.environ.get("SLURM_JOB_NODELIST"),
        started_utc=_dt.datetime.now(_dt.timezone.utc).isoformat(
            timespec="seconds"),
        code_md5=_fingerprint(args.data_dir),
        model_code=_model_code(args.model),
    )

    print(f"[run_refit] model={args.model}  rows={len(rows)} "
          f"(before thinning)  checkpoint={ckpt}")
    print("[run_refit] resolved objective:")
    print(json.dumps(objective, indent=1, sort_keys=True), flush=True)

    res = refit.run_refit(
        args.model, rows, checkpoint=ckpt, budget_s=args.budget,
        nproc=args.nproc, balance=args.balance, seed=args.seed,
        max_rows_per_group=args.max_rows_per_group,
        stop_after_nfev=args.stop_after_nfev,
        parallel_jac=args.parallel_jac,
        thin_by_prop=args.thin_by_family,
        thin_source_map=_paper_map() if args.thin_by_paper else None,
        ftol=args.ftol, xtol=args.xtol, gtol=args.gtol,
        max_nfev=args.max_nfev, objective=objective,
        verbose=not args.quiet, label=args.tag,
        objective_kind=args.objective, x_start=x_start,
        x_start_label=args.x0_label,
        split_gases=(tuple(_csv_list(args.split_gas_families))
                     if args.split_gas_families else None))

    print()
    print(f"model {args.model}  rows fit {res.n_rows_fit} "
          f"(dropped {len(res.dropped_row_ids)} unsupported)  "
          f"nfev {res.nfev}  n_fail(best) {res.n_fail}")
    if res.evaluator_note:
        print(f"note: {res.evaluator_note}")
    print()
    # realized scope: what the uniform rule actually bought for THIS
    # entrant, family by family and gas by gas, with the rows its
    # capability declined.  This is the per-entrant half of the
    # campaign's capability table.
    print("realized scope (rows offered -> rows in the objective):")
    print(f"  {'family':22s} {'gas':6s} {'offered':>8s} {'fitted':>7s} "
          f"{'declined':>9s}")
    dropped = set(res.dropped_row_ids)
    sel = set(res.selected_row_ids)
    counts = {}
    for r in rows:
        if r.row_id not in sel:
            continue
        k = (r.prop, r.gas or "-")
        off, drp = counts.get(k, (0, 0))
        counts[k] = (off + 1, drp + (1 if r.row_id in dropped else 0))
    for k in sorted(counts):
        off, drp = counts[k]
        print(f"  {k[0]:22s} {k[1]:6s} {off:8d} {off - drp:7d} {drp:9d}")
    print()
    print(res.param_table())
    print()
    print(res.family_report())
    print()
    if args.objective == "aad":
        ck_d = json.loads(ckpt.read_text())
        ap_, ab_ = ck_d.get("aad_published"), ck_d.get("aad_best")
        if ap_ and ab_:
            print(f"AAD objective (sum of family AADs, exact): published "
                  f"{ap_[0]:.9f}  ->  best {ab_[0]:.9f}")
    print(f"objective (0.5*sum r^2): published {res.cost_published:.6e}"
          f"  ->  refit {res.cost:.6e}"
          f"  ({100.0 * res.improvement():.1f}% reduction)")
    if res.done:
        print(f"status: CONVERGED — {res.message}")
        return 0
    print(f"status: NOT CONVERGED ({res.message}) — rerun the same "
          f"command to resume from {res.checkpoint_path}. This is a "
          f"stopped iterate, not a refit result; do not quote it as "
          f"one.")
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
