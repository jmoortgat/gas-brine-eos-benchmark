"""fig_transfer: solubility of the five gases beyond CO2 and CH4 (N2, H2, O2, C2H6, C3H8) on
held-out laboratories: every data point is predicted by the fit from which its laboratory was
excluded (bench/transfer_scores.py).

(a) every main-text model against every data slice of Table S9: held-out AAD [%] with a coverage
    bar, hatched where the model has no parameters for that gas.  Water slices on the left,
    brine slices right of the thick line.
(b-d) three brine data sets with the held-out predictions of the models that cover the gas.

Reads final_results/FINAL_v12 through bench.transfer_scores.
Usage: PYTHONPATH=../../../code python3 fig_transfer.py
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
from bench.assemble_one import NAMES  # noqa: E402
from bench import transfer_scores as TSC  # noqa: E402
from fig_scorecard import ROWS  # noqa: E402

UMANO = "UMANO(1958)"
#: (gas, water|brine, source filter, column label) -- the slices of Table S8
SLICES = [
    ("o2", "water", None, "O$_2$"),
    ("n2", "water", None, "N$_2$"),
    ("h2", "water", None, "H$_2$"),
    ("c2h6", "water", None, "C$_2$H$_6$"),
    ("c3h8", "water", ("!=", UMANO), "C$_3$H$_8$\n4–207 bar"),
    ("c3h8", "water", ("==", UMANO), "C$_3$H$_8$\n0.1–1 bar"),
    ("o2", "nacl", None, "O$_2$"),
    ("o2", "mixed", None, "O$_2$\nother salts"),
    ("n2", "brine", None, "N$_2$"),
    ("h2", "nacl", None, "H$_2$"),
    ("c3h8", "brine", ("==", UMANO), "C$_3$H$_8$\n0.1–1 bar"),
]
N_WATER = 6
#: example brine data sets: (gas, source prefix, T [K], molalities, panel tag)
EXAMPLES = [
    ("n2", "OSULLIVAN(1970)", 375.65, (1.0, 4.0), "N$_2$, 376 K"),
    ("h2", "Chabab2020", 323.2, (1.0, 5.0), "H$_2$, 323 K"),
    ("c3h8", UMANO, 293.15, (0.52, 3.35), "C$_3$H$_8$, 293 K"),
]
DATA_MARK = ("o", "D")


#: the main-text models with parameters for any transfer gas; the others are hatched throughout
HELD = ("ecpa_plus_v2", "sw_original", "e_pr_cpa")


def load():
    inv = {v: k for k, v in NAMES.items()}
    out = {}
    for m in ROWS:
        d = TSC.scores(inv[m], "held" if m in HELD else "pub")
        out[m] = d[d["property"] == "solubility_molality"].copy()
    return out


def slice_rows(d, gas, kind, src):
    sel = {"water": d["salts"] == "none", "brine": d["salts"] != "none",
           "nacl": d["salts"] == "Na+Cl", "mixed": ~d["salts"].isin(["none", "Na+Cl"])}[kind]
    g = d[(d["gas"] == gas) & sel]
    if src is not None:
        g = g[(g["source"] == src[1]) if src[0] == "==" else (g["source"] != src[1])]
    return g


def matrix(ax, S, cax):
    cmap = plt.get_cmap("cividis_r")
    norm = plt.matplotlib.colors.LogNorm(vmin=2.0, vmax=20.0)
    n_m, n_t = len(ROWS), len(SLICES)
    for i, m in enumerate(ROWS):
        y = n_m - 1 - i
        for j, (gas, kind, src, _) in enumerate(SLICES):
            g = slice_rows(S[m], gas, kind, src)
            ok = g[g["status"] == "ok"]
            if not len(ok):
                ax.add_patch(Rectangle((j, y), 1, 1, facecolor="0.94", edgecolor="black",
                                       lw=1.2, hatch="///"))
                continue
            aad, cov = float(ok["dev"].abs().mean()), len(ok) / len(g)
            c = cmap(norm(np.clip(aad, 2.0, 20.0)))
            ax.add_patch(Rectangle((j, y), 1, 1, facecolor=c, edgecolor="black", lw=1.2))
            tc = "white" if .299 * c[0] + .587 * c[1] + .114 * c[2] < 0.5 else "black"
            ax.text(j + .5, y + .60, f"{aad:.1f}", ha="center", va="center", fontsize=12,
                    fontweight="bold", color=tc)
            ax.add_patch(Rectangle((j + .15, y + .15), .70 * cov, .13, facecolor=tc,
                                   edgecolor="none"))
            ax.add_patch(Rectangle((j + .15, y + .15), .70, .13, facecolor="none",
                                   edgecolor=tc, lw=1.0))
    ax.axvline(N_WATER, color="black", lw=3.0)
    ax.set_xlim(0, n_t)
    ax.set_ylim(0, n_m)
    n = [len(slice_rows(S[ROWS[0]], *s[:3])) for s in SLICES]
    ax.set_xticks(np.arange(n_t) + .5)
    ax.set_xticklabels([f"{s[3]}\nN = {k}" for s, k in zip(SLICES, n)], fontsize=10.5)
    ax.set_yticks(np.arange(n_m) + .5)
    ax.set_yticklabels([style.MODEL_STYLE[m]["label"] for m in ROWS][::-1], fontsize=12)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for x, txt in ((N_WATER / 2, "salt-free water"),
                   ((N_WATER + n_t) / 2, "brine")):
        ax.text(x, n_m + 0.15, txt, ha="center", va="bottom", fontsize=13, fontweight="bold")
    cb = plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, extend="both")
    cb.set_label("AAD [%]", fontsize=12)
    cb.set_ticks([2, 5, 10, 20])
    cb.set_ticklabels(["2", "5", "10", "20"])
    cb.ax.minorticks_off()


def example(ax, S, gas, src, T, mols, tag):
    last = {}
    for k, mol in enumerate(mols):
        for m in ROWS:
            d = S[m]
            g = d[(d["gas"] == gas) & d["source"].str.startswith(src)
                  & (np.abs(d["T_K"] - T) < 0.2) & (np.abs(d["m_Na"] - mol) < 0.01)
                  & (d["status"] == "ok")].sort_values("P_bar")
            if not len(g):
                continue
            st = style.MODEL_STYLE[m]
            ax.plot(g["P_bar"], 1e3 * g["pred"], color=st["color"], linestyle=st["ls"],
                    marker=style.MODEL_MARKERS[m], ms=6, mec="black", mew=0.6,
                    label=st["label"] if k == 0 else None, zorder=3)
            x, y = float(g["P_bar"].iloc[-1]), 1e3 * float(g["pred"].iloc[-1])
            # a high-molality curve that lands on the low-molality one is named, so the
            # reader can tell the two apart
            if k == 1 and m in last and abs(y - last[m]) < 0.15 * last[m]:
                ax.annotate(f"{st['label']},\n{mol:g} mol/kg", xy=(x, y), xytext=(-16, -56),
                            textcoords="offset points", ha="right", va="center", fontsize=9.5,
                            fontweight="bold", color=st["color"],
                            arrowprops=dict(arrowstyle="-", color=st["color"], lw=1.2))
            if k == 0:
                last[m] = y
        # the data, the same for every model: take them from any score file
        d = S["ecpa_plus_v2"]
        g = d[(d["gas"] == gas) & d["source"].str.startswith(src)
              & (np.abs(d["T_K"] - T) < 0.2) & (np.abs(d["m_Na"] - mol) < 0.01)]
        ax.plot(g["P_bar"], 1e3 * g["value"], ls="none", marker=DATA_MARK[k], ms=9, mfc="none",
                mec="black", mew=1.6, label=f"data, {mol:g} mol/kg", zorder=4)
    ax.set_xlabel(r"$P$ [bar]")
    # condition tag above the frame, so the free upper-left corner holds the legend
    ax.text(0.5, 1.03, f"{tag}, NaCl brine", transform=ax.transAxes, va="bottom", ha="center",
            fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=9.5, handlelength=2.4)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.30 * (hi - lo))   # headroom: the legend clears every data point


def main():
    S = load()
    fig = plt.figure(figsize=(14.0, 10.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.42)
    top = gs[0].subgridspec(1, 2, width_ratios=[1, 0.025], wspace=0.03)
    matrix(fig.add_subplot(top[0]), S, fig.add_subplot(top[1]))
    bot = gs[1].subgridspec(1, 3, wspace=0.28)
    axes = [fig.add_subplot(bot[i]) for i in range(3)]
    for ax, ex in zip(axes, EXAMPLES):
        example(ax, S, *ex)
    axes[0].set_ylabel("gas solubility [mmol/kg]")
    for ax, t in zip([fig.axes[0]] + axes, "abcd"):
        ax.text(-0.02 if t == "a" else -0.12, 1.03, f"({t})", transform=ax.transAxes,
                fontsize=15, fontweight="bold", ha="right", va="bottom")
    style.save(fig, FIGS / "fig_transfer.pdf")


if __name__ == "__main__":
    main()
