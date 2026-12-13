"""Assemble the comparison of the FINAL run in the schema of results/comparison_v2.csv, so the
paper's table and figure code can read it.

    python3 bench/assemble_one.py        (from code/)  ->  bench/results/comparison_one.csv

Source: final_results/FINAL_v12/ (the final run on GasBrineBench v1.2, commit a2ed9a7; the two
ms-eCPA+ Born(T) entrants from the rerun with the multistart transfer kij).  Only data points
flagged reliable in GasBrineBench v1.2 are scored.
  pub      PUB_one/<entrant>_score.csv             published parameters
           (the ms-eCPA+ Born(T) entrants have no parameters other than this run's
           all-data fit, so their "published" side is that fit)
  r2 = rD  G2_rescore/<entrant>_warm/*_score.csv   the all-data refit
  *_holdout  leave-laboratories-out: each fold's held-out points scored with that fold's fit
             (bench.cv_aggregate); only the cross-validated cells have it
The r1 columns (the solubility-only round of an older protocol) are empty.  Entrants are
written under the model names the table code uses.  Every Paper V script takes the run
location, entrant names and file paths from this module.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import cv_aggregate as A          # noqa: E402
from bench.core import cv                    # noqa: E402
from bench.core.scoring import RESULTS_DIR   # noqa: E402

#: the pulled final run (one name kept for the consumers: ONE = this folder)
ONE = Path(__file__).resolve().parents[2] / "final_results" / "FINAL_v12"
SFX = "one"
START = "warm"
#: entrants added after the final run, fitted locally from their published parameters
START_OF = {"spycher_pruess": "pub"}
GBB_SHA = "a2ed9a7"
NAMES = {  # entrant of the final run -> model name of the table code
    "duan": "duan", "sw_original": "sw_original", "sw_msw": "sw_msw",
    "sw_liu2022": "sw_liu2022", "sw_liu2022_ascomputed": "sw_liu2022_ascomputed",
    "e_pr_cpa_nb": "e_pr_cpa", "epcsaft": "epcsaft", "esaft_vr_mie_teqp_nb": "esaft_vr_mie",
    "ecpa_paperII_f2": "ecpa_paperII", "ecpa_plus_v2_born_f": "ecpa_plus_v2",
    "ecpa_plus_pr_born_f": "ecpa_plus_pr",
    "spycher_pruess": "spycher_pruess"}
#: entrants without published parameters: their published side is the all-data fit
NO_PUBLISHED = ("ecpa_plus_v2_born_f", "ecpa_plus_pr_born_f")


def _check_manifest():
    man = (ONE / "MANIFEST").read_text()
    if f"gbb_tag={GBB_SHA}" not in man:
        raise SystemExit(f"{ONE}/MANIFEST does not name GasBrineBench {GBB_SHA}")


_check_manifest()


def refit_path(entrant):
    """Score file of the all-data refit."""
    h = list((ONE / "G2_rescore" / f"{entrant}_{START_OF.get(entrant, START)}").glob("*_score.csv"))
    if len(h) != 1:
        raise SystemExit(f"{entrant}: all-data refit score missing")
    return h[0]


def fold_path(entrant, f):
    h = list((ONE / "G2_rescore" / f"{entrant}_f{f}_{START_OF.get(entrant, START)}").glob("*_score.csv"))
    if len(h) != 1:
        raise SystemExit(f"{entrant}: fold {f} missing")
    return h[0]


def pub_path(entrant, stress=False):
    """Published-parameter score file (stress: validity guards released).  None for the
    stress side of an entrant without published parameters."""
    if entrant in NO_PUBLISHED:
        return None if stress else refit_path(entrant)
    return ONE / "PUB_one" / f"{entrant}{'_stress' if stress else ''}_score.csv"


def reliable(d):
    """Keep the data points flagged reliable in GasBrineBench v1.2."""
    r = d["reliable"].astype(str).str.lower().isin(["true", "1"])
    return d[r]


def _load(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=["nan", "NaN", ""], low_memory=False)
    d = reliable(d)
    d["gas"] = d["gas"].fillna("").replace("", "-")
    d["dev"] = pd.to_numeric(d["dev"], errors="coerce")
    return d


def _stats(d):
    ok = d[d.status == "ok"]
    return (float(ok.dev.abs().mean()) if len(ok) else np.nan, len(ok),
            int((d.status == "failed").sum()), int((d.status == "unsupported").sum()))


def _heldout(m, gmap, fmap):
    parts, cvc = [], None
    for f in range(10):
        df = A._prep(reliable(pd.read_csv(fold_path(m, f), keep_default_na=False, low_memory=False)), gmap)
        if cvc is None:
            cg = df.groupby(["cell_fam", "gas"]).group.nunique()
            cvc = {c for c, n in cg.items() if n >= cv.MIN_GROUPS}
        parts.append(df[A.heldout_mask(df, f, fmap, cvc)])
    d = pd.concat(parts)
    d["gas"] = d["gas"].fillna("").replace("", "-")
    d["dev"] = pd.to_numeric(d["dev"], errors="coerce")
    return d


HELDOUT = {}


def main():
    gmap, fmap = cv.source_group_map(), cv.fold_map()
    rows = []
    for m, name in NAMES.items():
        pub = _load(pub_path(m))
        ref = _load(refit_path(m))
        ho = _heldout(m, gmap, fmap)
        HELDOUT[m] = ho
        for (prop, gas), dp in pub.groupby(["property", "gas"]):
            a_p, n_p, f_p, u_p = _stats(dp)
            dr = ref[(ref.property == prop) & (ref.gas == gas)]
            a_r, n_r, f_r, _ = _stats(dr)
            dh = ho[(ho.property == prop) & (ho.gas == gas)]
            a_h, n_h, _, _ = _stats(dh) if len(dh) else (np.nan, 0, 0, 0)
            rows.append(dict(model=name, property=prop, gas=gas, dev_kind=dp.dev_kind.iloc[0],
                             n_rows=len(dp), n_ok_pub=n_p, aad_pub=a_p, n_failed_pub=f_p,
                             n_unsupported_pub=u_p,
                             aad_r1=np.nan, n_ok_r1=0, n_failed_r1=0, aad_r1_fitrows=np.nan,
                             n_r1_fitrows=0, aad_r1_holdout=np.nan, n_r1_holdout=0,
                             aad_r2=a_r, n_ok_r2=n_r, n_failed_r2=f_r, aad_r2_fitrows=np.nan,
                             n_r2_fitrows=0, aad_r2_holdout=a_h, n_r2_holdout=n_h,
                             aad_rD=a_r, n_ok_rD=n_r, n_failed_rD=f_r, aad_rD_fitrows=np.nan,
                             n_rD_fitrows=0, aad_rD_holdout=a_h, n_rD_holdout=n_h))
    out = RESULTS_DIR / f"comparison_{SFX}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows), "rows")
    # same-points comparison (common_points.common_subset): sides pub, r2 = the
    # all-data refit, rD = the leave-laboratories-out held-out score
    from bench.common_points import common_subset
    raw = lambda f: reliable(pd.read_csv(f, keep_default_na=False, na_values=["nan", "NaN", ""],
                                         low_memory=False)).assign(gas=lambda d: d["gas"].fillna(""))
    pub, ref, ho = {}, {}, {}
    for m, name in NAMES.items():
        pub[name] = raw(pub_path(m))
        ref[name] = raw(refit_path(m))
        h = HELDOUT[m].copy()
        h["gas"] = h["gas"].replace("-", "")
        ho[name] = h
    # the intersection is keyed on (row_id, property): keep one copy of any repeated point
    for d in (pub, ref, ho):
        for k in d:
            d[k] = d[k].drop_duplicates(subset=["row_id", "property"], keep="first")
    com = common_subset(pub, ref, ho)
    out = RESULTS_DIR / f"comparison_{SFX}_common.csv"
    com.to_csv(out, index=False)
    print("wrote", out, len(com), "rows")


if __name__ == "__main__":
    main()
