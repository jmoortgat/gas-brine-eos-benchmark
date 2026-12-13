"""Inter-source reproducibility (noise floor) of the benchmark data.

Motivation: published experimental papers routinely state small
uncertainties (1-3 %) while independent labs disagree by far more at
matched conditions. Model deviations cannot meaningfully be ranked
below that inter-source scatter. This follows the spirit of the
ARSD methodology of Pabsch/Held (J. Chem. Eng. Data 2020, eqs 19-21):
compare data sets from different sources at matched state points,
interpolating along isotherms in pressure where needed.

Method (solubility families):
  1. Convert xc_saltfree rows to molality so all solubility data share
     one basis.
  2. Group rows by (gas, rounded 6-ion vector, T bin of 1 K).
  3. Within a group, for every source with >= 2 points build a linear
     interpolant of molality vs pressure; evaluate it at every OTHER
     source's pressures that fall inside its range.
  4. Each (interpolated, observed) pair from two distinct sources
     yields a relative half-spread |a - b| / mean(a, b) -- the
     reproducibility of that state point across labs.
  5. Aggregate per gas and per water/brine slice: median and mean of
     the pairwise relative spreads, count of matched comparisons, and
     number of distinct source pairs.

Also reported: the median RELATIVE uncertainty STATED by the sources
themselves (where given), for the claimed-vs-actual contrast.

Usage:  PYTHONPATH=. python3 bench/noise_floor.py
Output: bench/results/noise_floor.csv + noise_floor.md + stdout.
"""
from __future__ import annotations

import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.core.conventions import (                       # noqa: E402
    EXCLUDED_TAGS, xc_saltfree_to_molality)

DATA = Path(__file__).resolve().parent / "data"
RESULTS = Path(__file__).resolve().parent / "results"

IONS = ("m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4")


def load_solubility():
    from bench.core.conventions import reliable_rows
    rel = reliable_rows()             # GasBrineBench v1.2: reliable points only
    rows = []
    with open(DATA / "solubility.csv", newline="") as f:
        for pos, r in enumerate(csv.DictReader(f)):
            if rel is not None and ("solubility.csv", pos) not in rel:
                continue
            # same default row set the scoring harness uses: the
            # liquid-liquid-regime hydrocarbon rows are a different
            # property and must not enter the gas-solubility floor
            if r["tag"] in EXCLUDED_TAGS:
                continue
            if r["property"] == "xc_saltfree":
                m = xc_saltfree_to_molality(float(r["value"]))
                u = r["uncertainty"]
                # relative uncertainty is basis-invariant to first order
                urel = (float(u) / float(r["value"])) if u else None
            elif r["property"] == "solubility_molality":
                m = float(r["value"])
                u = r["uncertainty"]
                urel = (float(u) / m) if (u and m > 0) else None
            else:
                continue
            mi = tuple(round(float(r[c]), 3) for c in IONS)
            rows.append({
                "source": r["source"], "gas": r["gas"],
                "T": float(r["T_K"]), "P": float(r["P_bar"]),
                "mi": mi, "m": m, "urel": urel,
            })
    return rows


def pairwise_spreads(rows, t_bin=1.0):
    """Yield dicts of matched cross-source comparisons."""
    groups = defaultdict(list)
    for r in rows:
        key = (r["gas"], r["mi"], round(r["T"] / t_bin))
        groups[key].append(r)
    out = []
    for (gas, mi, _), grp in groups.items():
        by_src = defaultdict(list)
        for r in grp:
            by_src[r["source"]].append(r)
        if len(by_src) < 2:
            continue
        srcs = sorted(by_src)
        for i, sa in enumerate(srcs):
            a = sorted(by_src[sa], key=lambda r: r["P"])
            if len(a) < 2:
                continue
            Pa = np.array([r["P"] for r in a])
            Ma = np.array([r["m"] for r in a])
            # collapse duplicate pressures within one source
            if len(np.unique(Pa)) < 2:
                continue
            for sb in srcs:
                if sb == sa:
                    continue
                for r in by_src[sb]:
                    if not (Pa.min() <= r["P"] <= Pa.max()):
                        continue
                    ma = float(np.interp(r["P"], Pa, Ma))
                    mb = r["m"]
                    mean = 0.5 * (ma + mb)
                    if mean <= 0:
                        continue
                    out.append({
                        "gas": gas, "brine": any(v > 0 for v in mi),
                        "molality": sum(mi[:2]) if any(mi) else 0.0,
                        "T": r["T"], "P": r["P"],
                        "src_interp": sa, "src_point": sb,
                        "rel_spread": abs(ma - mb) / mean,
                    })
    return out


def summarize(comps, rows):
    lines = ["# Inter-source reproducibility (noise floor)", ""]
    lines.append(
        "Pairwise cross-source comparisons on shared isotherms "
        "(same gas, same 6-ion composition, T within 1 K, molality "
        "interpolated linearly in P inside the overlapping range). "
        "rel_spread = |a-b|/mean(a,b) for one matched state point "
        "from two distinct sources.")
    lines.append("")
    lines.append("| slice | N comparisons | source pairs | median "
                 "spread | mean spread | p90 |")
    lines.append("|---|---|---|---|---|---|")
    rowsum = []
    slices = {}
    for c in comps:
        keys = [
            ("ALL", "all"),
            (f"{c['gas']} all", "gas"),
            (f"{c['gas']} water", None) if not c["brine"] else
            (f"{c['gas']} brine", None),
        ]
        for name, _ in keys:
            slices.setdefault(name, []).append(c)
    for name in sorted(slices):
        cs = slices[name]
        spreads = [c["rel_spread"] for c in cs]
        pairs = {tuple(sorted((c["src_interp"], c["src_point"])))
                 for c in cs}
        med = statistics.median(spreads)
        mean = statistics.fmean(spreads)
        p90 = sorted(spreads)[int(0.9 * (len(spreads) - 1))]
        lines.append(f"| {name} | {len(cs)} | {len(pairs)} | "
                     f"{100*med:.1f}% | {100*mean:.1f}% | "
                     f"{100*p90:.1f}% |")
        rowsum.append({"slice": name, "n": len(cs),
                       "n_source_pairs": len(pairs),
                       "median_rel_spread": med,
                       "mean_rel_spread": mean, "p90_rel_spread": p90})
    stated = [r["urel"] for r in rows if r["urel"] is not None]
    lines.append("")
    if stated:
        lines.append(
            f"Stated (claimed) relative uncertainty, where sources "
            f"give one: median {100*statistics.median(stated):.1f}%, "
            f"mean {100*statistics.fmean(stated):.1f}% "
            f"(n = {len(stated)} of {len(rows)} rows).")
    return lines, rowsum



def co2_by_brine(rows, t_bin=1.0):
    """Mean CO2-solubility disagreement between sources per brine type (pure water, NaCl,
    the other single salts, mixed), with the same pairing as pairwise_spreads; written to
    results/noise_floor_co2_by_brine.csv for fig_brine."""
    single = {frozenset({0, 1}): "NaCl", frozenset({2, 1}): "KCl", frozenset({3, 1}): "CaCl2",
              frozenset({4, 1}): "MgCl2", frozenset({0, 5}): "Na2SO4"}

    def cat(mi):
        ions = frozenset(i for i, v in enumerate(mi) if v > 0)
        if not ions:
            return "water"
        return single.get(ions, "mixed" if len(ions) > 2 else "other")
    groups = defaultdict(list)
    for r in rows:
        if r["gas"] == "co2":
            groups[(r["mi"], round(r["T"] / t_bin))].append(r)
    out = []
    for (mi, _), grp in groups.items():
        by_src = defaultdict(list)
        for r in grp:
            by_src[r["source"]].append(r)
        if len(by_src) < 2:
            continue
        for sa in by_src:
            a = sorted(by_src[sa], key=lambda r: r["P"])
            Pa = np.array([r["P"] for r in a])
            Ma = np.array([r["m"] for r in a])
            if len(a) < 2 or len(np.unique(Pa)) < 2:
                continue
            for sb in by_src:
                if sb == sa:
                    continue
                for r in by_src[sb]:
                    if not (Pa.min() <= r["P"] <= Pa.max()):
                        continue
                    ma = float(np.interp(r["P"], Pa, Ma))
                    mean = 0.5 * (ma + r["m"])
                    if mean > 0:
                        out.append({"brine": cat(mi), "pair": tuple(sorted((sa, sb))),
                                    "rel_spread": abs(ma - r["m"]) / mean})
    import pandas as pd
    d = pd.DataFrame(out)
    t = d.groupby("brine").agg(n_comparisons=("rel_spread", "size"),
                               source_pairs=("pair", "nunique"),
                               mean_pct=("rel_spread", lambda v: 100 * v.mean()),
                               median_pct=("rel_spread", lambda v: 100 * v.median())).reset_index()
    t.to_csv(Path(__file__).resolve().parent / "results" / "noise_floor_co2_by_brine.csv",
             index=False)
    return t


def main():
    rows = load_solubility()
    comps = pairwise_spreads(rows)
    lines, rowsum = summarize(comps, rows)
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "noise_floor.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comps[0].keys()))
        w.writeheader()
        w.writerows(comps)
    (RESULTS / "noise_floor.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nwrote {RESULTS/'noise_floor.csv'} "
          f"({len(comps)} comparisons) and noise_floor.md")
    print(co2_by_brine(rows).to_string(index=False))


if __name__ == "__main__":
    main()
