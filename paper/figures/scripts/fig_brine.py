"""fig_brine: CO2-solubility accuracy of every main-text entrant by brine type, after
re-optimization (fit to all data), in the format of fig_scorecard.

Columns: pure water, NaCl, the four other single salts of the database, and mixed brines.
Each cell: AAD [%] / ratio to the CO2-solubility reproducibility floor (4.6 %), colored by the
ratio; the bar is coverage (data points returned / data points of that brine type); a hatched
cell is a brine type the model does not cover.
Reads final_results/FINAL_v12 through bench.assemble_one.
"""
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "code"))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from bench.assemble_one import reliable, refit_path, NAMES  # noqa: E402
from fig_scorecard import ROWS, VMIN, VMAX  # noqa: E402

#: mean CO2-solubility disagreement between laboratories per brine type (bench/noise_floor.py
#: pairing, split by composition): only brine types with at least two independent source
#: pairs get a floor; MgCl2 and Na2SO4 have one pair, mixed brines none
_NF = pd.read_csv(HERE.parents[2] / "code" / "bench" / "results"
                  / "noise_floor_co2_by_brine.csv")
FLOORS = {r.brine: round(r.mean_pct, 1) for r in _NF.itertuples() if r.source_pairs >= 2}
ION = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
COLS = ["water", "NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4", "mixed"]
N_RATIO = 4
LABEL = {"water": "pure water", "NaCl": "NaCl", "KCl": "KCl", "CaCl2": "CaCl$_2$",
         "MgCl2": "MgCl$_2$", "Na2SO4": "Na$_2$SO$_4$", "mixed": "mixed\nbrines"}
SINGLE = {frozenset({"m_Na", "m_Cl"}): "NaCl", frozenset({"m_K", "m_Cl"}): "KCl",
          frozenset({"m_Ca", "m_Cl"}): "CaCl2", frozenset({"m_Mg", "m_Cl"}): "MgCl2",
          frozenset({"m_Na", "m_SO4"}): "Na2SO4"}


def brine(r):
    ions = frozenset(c for c in ION if float(r[c] or 0) > 0)
    if not ions:
        return "water"
    return SINGLE.get(ions, "mixed" if len(ions) > 2 else None)


def table():
    inv = {v: k for k, v in NAMES.items()}
    out = {}
    for m in ROWS:
        d = reliable(pd.read_csv(refit_path(inv[m]), low_memory=False, keep_default_na=False))
        x = d[(d["property"] == "solubility_molality") & (d["gas"] == "co2")].copy()
        x["brine"] = x.apply(brine, axis=1)
        for b in COLS:
            g = x[x["brine"] == b]
            ok = g[g["status"] == "ok"]
            aad = float(pd.to_numeric(ok["dev"]).abs().mean()) if len(ok) else float("nan")
            out[(m, b)] = (aad, len(ok) / len(g) if len(g) else 0.0, len(g))
    return out


def main():
    T = table()
    n_m, n_t = len(ROWS), len(COLS)
    fig, ax = plt.subplots(figsize=(11.0, 6.0))
    cmap = plt.get_cmap("cividis_r")
    norm = plt.matplotlib.colors.LogNorm(vmin=VMIN, vmax=VMAX)
    for i, m in enumerate(ROWS):
        y = n_m - 1 - i
        for j, b in enumerate(COLS):
            aad, cov, _ = T[(m, b)]
            if aad != aad or cov <= 0:
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor="0.94", edgecolor="black",
                                       lw=1.2, hatch="///"))
                ax.text(j + .5, y + .5, "not\ncovered", ha="center", va="center", fontsize=9,
                        color="0.25", fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
                continue
            if b in FLOORS:
                ratio = aad / FLOORS[b]
                c = cmap(norm(np.clip(ratio, VMIN, VMAX)))
                txt = f"{aad:.1f} / {ratio:.1f}"
            else:
                c = (1.0, 1.0, 1.0, 1.0)
                txt = f"{aad:.1f}"
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=c, edgecolor="black", lw=1.2))
            lum = .299 * c[0] + .587 * c[1] + .114 * c[2]
            tc = "white" if lum < 0.5 else "black"
            ax.text(j + .5, y + .60, txt, ha="center", va="center",
                    fontsize=11, fontweight="bold", color=tc)
            ax.add_patch(Rectangle((j + .15, y + .15), .70 * cov, .13, facecolor=tc,
                                   edgecolor="none"))
            ax.add_patch(Rectangle((j + .15, y + .15), .70, .13, facecolor="none",
                                   edgecolor=tc, lw=1.0))
    ax.axvline(N_RATIO, color="black", lw=3.0)
    ax.set_xlim(0, n_t)
    ax.set_ylim(0, n_m)
    ax.set_xticks(np.arange(n_t) + .5)
    ax.set_xticklabels([f"{LABEL[b]}\nN = {T[(ROWS[0], b)][2]}"
                        + (f"\nfloor {FLOORS[b]:.1f} %" if b in FLOORS else "\nno floor")
                        for b in COLS], fontsize=10)
    ax.set_yticks(np.arange(n_m) + .5)
    ax.set_yticklabels([style.MODEL_STYLE[m]["label"] for m in ROWS][::-1], fontsize=12)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, fraction=.032, pad=.02, extend="both")
    cb.set_label("ratio = AAD / inter-laboratory reproducibility", fontsize=12)
    cb.set_ticks([1, 2, 5, 10])
    cb.set_ticklabels(["1", "2", "5", "10"])
    cb.ax.minorticks_off()
    style.save(fig, FIGS / "fig_brine.pdf")
    for m in ROWS:
        print(f"{m:16s}", "  ".join(f"{T[(m, b)][0]:5.1f}({100 * T[(m, b)][1]:3.0f})" for b in COLS))


if __name__ == "__main__":
    main()
