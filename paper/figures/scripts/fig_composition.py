"""fig_composition: the scored gas data of GasBrineBench v1.2 as a grid of gas (rows) by brine
type (columns).  Each cell gives the number of gas-solubility data points (molality basis,
large) and of gas-phase water-content data points (small, "y:"), colored by the solubility
count.  Reliable (scored) points only, exact duplicates removed.

Usage: PYTHONPATH=../../../code python3 fig_composition.py
"""
import sys
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "code"))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from bench.core.scoring import load_rows  # noqa: E402

ION = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
SINGLE = {frozenset({"m_Na", "m_Cl"}): "NaCl", frozenset({"m_K", "m_Cl"}): "KCl",
          frozenset({"m_Ca", "m_Cl"}): "CaCl2", frozenset({"m_Mg", "m_Cl"}): "MgCl2",
          frozenset({"m_Mg", "m_SO4"}): "MgSO4", frozenset({"m_Na", "m_SO4"}): "Na2SO4"}
COLS = ["water", "NaCl", "KCl", "CaCl2", "MgCl2", "MgSO4", "Na2SO4", "mixed"]
COL_LABEL = {"water": "pure\nwater", "NaCl": "NaCl", "KCl": "KCl", "CaCl2": "CaCl$_2$",
             "MgCl2": "MgCl$_2$", "MgSO4": "MgSO$_4$", "Na2SO4": "Na$_2$SO$_4$",
             "mixed": "mixed\nsalts"}
ROWS = ["co2", "ch4", "h2", "n2", "o2", "c2h6", "c3h8"]
ROW_LABEL = {"co2": "CO$_2$", "ch4": "CH$_4$", "h2": "H$_2$", "n2": "N$_2$", "o2": "O$_2$",
             "c2h6": "C$_2$H$_6$", "c3h8": "C$_3$H$_8$"}


def brine(r):
    ions = frozenset(c for c in ION if float(r[c] or 0) > 0)
    return "water" if not ions else SINGLE.get(ions, "mixed")


def counts():
    d = load_rows()
    d = d[d["reliable"]].copy()
    key = ["source", "gas", "property", "T_K", "P_bar", "value"] + ION
    d = d.drop_duplicates(subset=key)
    d["brine"] = d.apply(brine, axis=1)
    out = {}
    for prop in ("solubility_molality", "y_h2o"):
        t = d[d["property"] == prop].groupby(["gas", "brine"]).size()
        out[prop] = {k: int(v) for k, v in t.items()}
    return out


def main():
    c = counts()
    sol, yw = c["solubility_molality"], c["y_h2o"]
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    cmap = plt.get_cmap("cividis_r")
    norm = LogNorm(vmin=5, vmax=1500)
    n_r, n_c = len(ROWS), len(COLS)
    for i, g in enumerate(ROWS):
        y = n_r - 1 - i
        for j, b in enumerate(COLS):
            ns, ny = sol.get((g, b), 0), yw.get((g, b), 0)
            if ns == 0 and ny == 0:
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor="white", edgecolor="0.6", lw=0.8))
                continue
            col = cmap(norm(max(ns, 5))) if ns else (1, 1, 1, 1)
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=col, edgecolor="black", lw=1.2))
            lum = .299 * col[0] + .587 * col[1] + .114 * col[2]
            tc = "white" if lum < 0.5 else "black"
            ax.text(j + .5, y + .60, f"{ns:,}" if ns else "–", ha="center", va="center",
                    fontsize=14, fontweight="bold", color=tc)
            if ny:
                ax.text(j + .5, y + .24, f"y: {ny:,}", ha="center", va="center",
                        fontsize=10.5, fontweight="bold", color=tc)
    ax.set_xlim(0, n_c)
    ax.set_ylim(0, n_r)
    ax.set_xticks(np.arange(n_c) + .5)
    ax.set_xticklabels([COL_LABEL[b] for b in COLS], fontsize=13)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n_r) + .5)
    ax.set_yticklabels([ROW_LABEL[g] for g in ROWS][::-1], fontsize=14)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=.03, pad=.02)
    cb.set_label("gas-solubility data points", fontsize=13)
    cb.set_ticks([10, 100, 1000])
    cb.set_ticklabels(["10", "100", "1000"])
    cb.ax.minorticks_off()
    fig.tight_layout()
    style.save(fig, FIGS / "fig_composition.pdf")
    tot_s = sum(sol.values()); tot_y = sum(yw.values())
    print("solubility", tot_s, {g: sum(v for (gg, _), v in sol.items() if gg == g) for g in ROWS})
    print("water content", tot_y)


if __name__ == "__main__":
    main()
