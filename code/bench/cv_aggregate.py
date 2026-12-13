"""Out-of-fold scores from the round-G3 grouped cross-validation.

Input  : one per-row score CSV per fold (bench/results/G3_rescore/
         <model>_f<F>_<start>/*_score.csv: the checkpoint of the fit that
         HELD OUT fold F, scored over the whole database), and optionally
         the all-data fit's score CSV.
Output : for every (property, gas) cell
           * N_oof, AAD_oof      held-out rows, each scored by the fit that
                                 did not see its laboratory
           * group bootstrap CI  resampling LABORATORIES, not rows
           * AAD_insample        the same rows under the all-data fit
           * n_groups, per-fold spread
         Cells that are not cross-validatable (bench.core.cv: fewer than
         MIN_GROUPS laboratories) are reported IN-SAMPLE ONLY and flagged.

  python3 bench/cv_aggregate.py --model ecpa_plus_v2_betapos_f \
      --rescore-dir bench/results/G3_rescore --out cv_ecpa_plus_v2.csv
"""
from __future__ import annotations

import argparse
import glob
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.core import cv                                   # noqa: E402

_FAM = {"solubility_molality": "solubility", "xc_saltfree": "solubility"}


def _prep(df, gmap):
    df = df[(df.quality != "U") & (df.tag != "lle-regime")].copy()
    df["dev"] = pd.to_numeric(df.dev, errors="coerce")
    df["group"] = df.source.map(gmap)
    if df.group.isna().any():
        raise KeyError("sources without a group: "
                       + ", ".join(sorted(set(df[df.group.isna()].source))))
    df["cell_fam"] = df.property.map(lambda p: _FAM.get(p, p))
    df["gas"] = df.gas.fillna("")
    return df


def heldout_mask(df, fold, fmap, cvc):
    cell = list(zip(df.cell_fam, df.gas))
    in_cv = pd.Series([c in cvc for c in cell], index=df.index)
    return in_cv & (df.group.map(fmap) == fold)


def _aad(d):
    ok = d[(d.status == "ok") & d.dev.notna()]
    return float(ok.dev.abs().mean()) if len(ok) else float("nan")


def _bootstrap_ci(d, n=2000, seed=0):
    """95 % CI of the pooled AAD, resampling whole groups."""
    ok = d[(d.status == "ok") & d.dev.notna()]
    if ok.group.nunique() < 2:
        return float("nan"), float("nan")
    by = {g: x.dev.abs().to_numpy() for g, x in ok.groupby("group")}
    names = sorted(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        pick = [names[rng.randrange(len(names))] for _ in names]
        arr = np.concatenate([by[g] for g in pick])
        vals.append(arr.mean())
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def aggregate(fold_csvs, all_csv=None, k=10, gmap=None, fmap=None):
    """fold_csvs: {fold: path}.  Returns the per-(property, gas) table."""
    gmap = gmap or cv.source_group_map()
    fmap = fmap or cv.fold_map()
    parts, cvc, all_df = [], None, None
    if all_csv:
        all_df = _prep(pd.read_csv(all_csv, keep_default_na=False), gmap)
    for f, p in sorted(fold_csvs.items()):
        df = _prep(pd.read_csv(p, keep_default_na=False), gmap)
        if cvc is None:
            # cross-validatable cells from the rows of the first file: the
            # same database in every fold, so the same cells
            cg = df.groupby(["cell_fam", "gas"]).group.nunique()
            cvc = {c for c, n in cg.items() if n >= cv.MIN_GROUPS}
        m = heldout_mask(df, f, fmap, cvc)
        parts.append(df[m].assign(fold=f))
    oof = pd.concat(parts, ignore_index=True)
    rows = []
    for (prop, gas), d in oof.groupby(["property", "gas"]):
        lo, hi = _bootstrap_ci(d)
        rec = dict(property=prop, gas=gas, dev_kind=d.dev_kind.iloc[0],
                   cross_validated=True, N_oof=len(d),
                   n_failed=int((d.status != "ok").sum()),
                   n_groups=int(d.group.nunique()), aad_oof=_aad(d),
                   ci_lo=lo, ci_hi=hi,
                   fold_min=min(_aad(x) for _, x in d.groupby("fold")),
                   fold_max=max(_aad(x) for _, x in d.groupby("fold")))
        if all_df is not None:
            a = all_df[(all_df.property == prop) & (all_df.gas == gas)]
            rec["aad_insample_allfit"] = _aad(a)
        rows.append(rec)
    if all_df is not None:                      # cells never held out
        seen = {(r["property"], r["gas"]) for r in rows}
        for (prop, gas), a in all_df.groupby(["property", "gas"]):
            if (prop, gas) in seen:
                continue
            rows.append(dict(property=prop, gas=gas,
                             dev_kind=a.dev_kind.iloc[0],
                             cross_validated=False, N_oof=0,
                             n_failed=int((a.status != "ok").sum()),
                             n_groups=int(a.group.nunique()),
                             aad_insample_allfit=_aad(a)))
    return pd.DataFrame(rows).sort_values(["property", "gas"]).reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--rescore-dir", required=True)
    ap.add_argument("--start", default="pub")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.rescore_dir)
    folds = {}
    for f in range(a.folds):
        hits = glob.glob(str(root / f"{a.model}_f{f}_{a.start}" / "*_score.csv"))
        if len(hits) != 1:
            sys.exit(f"fold {f}: expected one score csv, found {hits}")
        folds[f] = hits[0]
    allp = glob.glob(str(root / f"{a.model}_{a.start}" / "*_score.csv"))
    tab = aggregate(folds, allp[0] if allp else None, k=a.folds)
    tab.to_csv(a.out, index=False)
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
