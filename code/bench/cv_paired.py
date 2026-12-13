"""Paired leave-laboratories-out comparison of the models, cell by cell.

For two models A and B and one (property, gas) cell, take the held-out rows
that BOTH could evaluate (final run, GasBrineBench v1.2 reliable points), form d = |dev_A| - |dev_B| on each row, and report
the mean of d with a 95 % interval from resampling whole LABORATORIES.  A
negative mean means A is closer to the data.  Shared difficulty (a noisy
laboratory hurts every model) cancels in d, so the interval is much narrower
than the one from two separate bootstraps.

  python3 bench/cv_paired.py > ../final_results/cv_paired_G2.txt     (from code/)
Writes final_results/cv_paired_G2.csv as well.  Models whose ten fold
directories are not all present yet are skipped (rerun when they finish).
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import cv_aggregate as A                      # noqa: E402
from bench.core import cv                                # noqa: E402

from bench import assemble_one as A1                    # noqa: E402  (the final run)

U = Path(__file__).resolve().parents[2] / "final_results"
_LBL = {"ecpa_plus_v2_born_f": "ms-eCPA+ (SRK)", "ecpa_plus_pr_born_f": "ms-eCPA+ (PR)",
        "ecpa_paperII_f2": "ms-eCPA", "esaft_vr_mie_teqp_nb": "eSAFT-VR Mie",
        "e_pr_cpa_nb": "e-PR-CPA", "epcsaft": "ePC-SAFT", "duan": "Duan-Sun/Mao",
        "sw_original": "SW original", "sw_msw": "SW modified",
        "sw_liu2022": "SW Liu2022 printed", "sw_liu2022_ascomputed": "SW Liu2022 computed",
        "spycher_pruess": "Spycher-Pruess"}
#: the final run on GasBrineBench v1.2 (bench/assemble_one.py), reliable points only
ROOTS = {_LBL[m]: (A1.ONE / "G2_rescore", m, A1.START_OF.get(m, A1.START)) for m in A1.NAMES}
OUT_TAG = "G2"
CELLS = [("solubility_molality", "co2"), ("solubility_molality", "ch4"),
         ("solubility_molality", "h2"), ("y_h2o", "co2"), ("y_h2o", "ch4")]
# condition slices of the CO2-solubility cell; "storage" and "high_m" are the definitions of
# bench.core.scoring.in_slice (so they agree with the released scorecards)
ION = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
SLICES = {
    "storage": ("storage window: 297-433 K, P >= 50 bar",
                lambda T, P, m: (T >= 297.0) & (T <= 433.0) & (P >= 50.0)),
    "hot": ("hot: T >= 373 K", lambda T, P, m: T >= 373.0),
    "high_m": ("high salinity: total ion molality >= 4 mol/kg", lambda T, P, m: m >= 4.0),
    "low_P": ("low pressure: P < 50 bar", lambda T, P, m: P < 50.0),
}
KEY = ["dataset_id", "source", "gas", "property", "T_K", "P_bar", "m_Na",
       "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4", "value"]
B = 4000
PARTIAL = {}     # model -> unfinished folds (CV_ALLOW_PARTIAL=1 previews)


def oof(root, m, gmap, fmap, start=A1.START):
    parts, cvc = [], None
    for f in range(10):
        h = glob.glob(str(root / f"{m}_f{f}_{start}" / "*_score.csv"))
        if len(h) != 1:
            # CV_ALLOW_PARTIAL=1: preview with the finished folds only (the unfinished
            # folds' held-out rows are then absent for this model); default: skip model
            if os.environ.get("CV_ALLOW_PARTIAL") == "1":
                PARTIAL.setdefault(m, []).append(f)
                continue
            return None
        df = A._prep(A1.reliable(pd.read_csv(h[0], keep_default_na=False, low_memory=False)), gmap)
        if cvc is None:
            cg = df.groupby(["cell_fam", "gas"]).group.nunique()
            cvc = {c for c, n in cg.items() if n >= cv.MIN_GROUPS}
        parts.append(df[A.heldout_mask(df, f, fmap, cvc)])
    d = pd.concat(parts)
    d = d[(d.status == "ok") & d.dev.notna()]
    d["err"] = d.dev.abs()
    return d.set_index(KEY)[["err", "group"]]


def paired(ea, eb, groups, rng):
    d = (ea - eb).to_numpy()
    g = pd.factorize(groups)[0]
    n_g = np.bincount(g)
    s_g = np.bincount(g, weights=d)
    w = rng.multinomial(len(n_g), np.ones(len(n_g)) / len(n_g), size=B)
    boot = (w @ s_g) / (w @ n_g)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), len(d), len(n_g)


def main():
    gmap, fmap = cv.source_group_map(), cv.fold_map()
    data = {}
    for k, (root, m, *st) in ROOTS.items():
        o = oof(root, m, gmap, fmap, *(st or ["pub"]))
        if o is None:
            print(f"(skipped, folds not complete yet: {k})")
        else:
            data[k] = o
    for m, fs in PARTIAL.items():
        print(f"PREVIEW: {m} without folds {fs} (not finished); their held-out rows are absent")
    rng = np.random.default_rng(0)
    rows = []
    for prop, gas in CELLS:
        sel = {k: d[(d.index.get_level_values("property") == prop) & (d.index.get_level_values("gas") == gas)]
               for k, d in data.items()}
        sel = {k: d for k, d in sel.items() if len(d) >= 30}
        names = sorted(sel)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                idx = sel[a].index.intersection(sel[b].index)
                if len(idx) < 30:
                    continue
                da, db = sel[a].loc[idx], sel[b].loc[idx]
                m, lo, hi, n, ng = paired(da.err, db.err.reindex(da.index), da.group, rng)
                rows.append(dict(property=prop, gas=gas, slice="all", A=a, B=b, mean_diff=m,
                                 lo=lo, hi=hi, n_rows=n, n_groups=ng,
                                 verdict=("A better" if hi < 0 else "B better" if lo > 0 else "tie")))
    # ---- condition slices of the CO2 solubility cell
    co2 = {k: d[(d.index.get_level_values("property") == "solubility_molality")
                & (d.index.get_level_values("gas") == "co2")] for k, d in data.items()}
    co2 = {k: d for k, d in co2.items() if len(d) >= 30}
    for sname, (_, fn) in SLICES.items():
        sl = {}
        for k, d in co2.items():
            T = d.index.get_level_values("T_K").to_numpy(float)
            P = d.index.get_level_values("P_bar").to_numpy(float)
            m = sum(d.index.get_level_values(c).to_numpy(float) for c in ION)
            sl[k] = d[fn(T, P, m)]
        names = sorted(k for k, d in sl.items() if len(d) >= 30)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                idx = sl[a].index.intersection(sl[b].index)
                if len(idx) < 30:
                    continue
                da, db = sl[a].loc[idx], sl[b].loc[idx]
                m_, lo, hi, n, ng = paired(da.err, db.err.reindex(da.index), da.group, rng)
                rows.append(dict(property="solubility_molality", gas="co2", slice=sname, A=a, B=b,
                                 mean_diff=m_, lo=lo, hi=hi, n_rows=n, n_groups=ng,
                                 verdict=("A better" if hi < 0 else "B better" if lo > 0 else "tie")))
    res = pd.DataFrame(rows)
    res.to_csv(U / f"cv_paired_{OUT_TAG}.csv", index=False)
    for prop, gas in CELLS:
        r = res[(res.property == prop) & (res.gas == gas) & (res.slice == "all")]
        if r.empty:
            continue
        print(f"\n=== {prop} {gas}: paired held-out comparison (mean |dev|_A - |dev|_B in % points, 95% lab-bootstrap interval)")
        score = {}
        for _, x in r.iterrows():
            for me, other, sgn in ((x.A, x.B, 1), (x.B, x.A, -1)):
                s = score.setdefault(me, dict(win=0, loss=0, tie=0, adv=[]))
                better = (x.verdict == "A better") if sgn == 1 else (x.verdict == "B better")
                worse = (x.verdict == "B better") if sgn == 1 else (x.verdict == "A better")
                s["win" if better else "loss" if worse else "tie"] += 1
                s["adv"].append(-sgn * x.mean_diff)       # positive = me better
        order = sorted(score, key=lambda k: (-score[k]["win"] + score[k]["loss"], -np.mean(score[k]["adv"])))
        print(f"  {'model':22s} wins losses ties  mean advantage over the others (pts)")
        for k in order:
            s = score[k]
            print(f"  {k:22s} {s['win']:4d} {s['loss']:6d} {s['tie']:4d}   {np.mean(s['adv']):+6.2f}")
        print("  significant pairs (A better than B):")
        for _, x in r[r.verdict != "tie"].sort_values("mean_diff").iterrows():
            a, b, md, lo, hi = (x.A, x.B, x.mean_diff, x.lo, x.hi) if x.verdict == "A better" else (x.B, x.A, -x.mean_diff, -x.hi, -x.lo)
            print(f"    {a:20s} beats {b:20s} by {-md:5.2f} [{-hi:5.2f}, {-lo:5.2f}]  rows {x.n_rows}, labs {x.n_groups}")


if __name__ == "__main__":
    main()
