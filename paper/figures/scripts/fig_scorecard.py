"""fig_scorecard: every model against every property family, in one
matrix, with the gaps drawn rather than left blank.

Each cell is the model's AAD for that family divided by the measured
experimental reproducibility of that family (scorelib), so 1.0 means
"indistinguishable from the data". The number is printed in every cell
-- the color is a second encoding, never the only one. The bar along
the bottom of a cell is coverage: the fraction of the family the model
returned. A hatched cell is a family the model cannot return at all,
which is a result and not missing data.

Reads bench/results/comparison_one.csv.
Usage: python3 fig_scorecard.py [--published]
"""
import sys
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import scorelib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
VMIN, VMAX = 0.8, 10.0

#: (model, property) pairs where the blank is OUR harness, not the
#: model: Papers II/III validate a brine density and osmotic
#: coefficients for ms-eCPA, but its colligative route is not wired
#: through the scoring adapter. Marked differently from a real
#: capability gap so the figure does not understate a competitor's
#: -- or in this case our own earlier model's -- capability.
ADAPTER_GAP = {("ecpa_paperII", "rho"), ("ecpa_paperII", "phi_osm")}


#: column order of this figure (indices into scorelib.TASKS): the two CO2
#: families every entrant returns first, then CH4 solubility, density,
#: vapor-pressure ratio and osmotic coefficient, so that families an entrant
#: does not return collect in the upper right
COLS = [0, 2, 1, 3, 5, 4]
#: families with a MEASURED cross-laboratory reproducibility: their cells show
#: AAD and AAD / reproducibility and are colored by the ratio.  For the other
#: families the floor would be an assumed instrument precision, so the cells
#: show the AAD alone and are not colored.
N_RATIO = 3
#: row order of this figure (scorelib.ORDER with the two gamma-phi models
#: swapped, so the entrant with the fewest families sits at the top)
ROWS = (["spycher_pruess", "duan"]
        + [m for m in scorelib.ORDER if m not in ("spycher_pruess", "duan")])
#: column labels with units
COL_LABEL = {0: "CO$_2$ solubility\nAAD [%] / ratio",
             2: "$y_{\\rm H_2O}$ (CO$_2$)\nAAD [%] / ratio",
             1: "CH$_4$ solubility\nAAD [%] / ratio",
             3: "brine density\nAAD [%]",
             5: "$p^{\\rm sat}$ ratio\nAAD [–]",
             4: "osmotic coef.\nAAD [–]"}


def _fmt_aad(a, j):
    """AAD as printed: percent families to 1 decimal (no decimals above 100),
    the absolute families (phi, psat ratio) to 3 decimals."""
    if scorelib.TASKS[j][0] in ("phi_osm", "psat_ratio"):
        return f"{a:.3f}"
    return f"{a:.0f}" if a >= 100 else f"{a:.1f}"


def draw(ax, R):
    n_m, n_t = len(ROWS), len(COLS)
    cmap = plt.get_cmap("cividis_r")
    norm = plt.matplotlib.colors.LogNorm(vmin=VMIN, vmax=VMAX)
    for i, m in enumerate(ROWS):
        y = n_m - 1 - i
        for jj, j in enumerate(COLS):
            ratio, cov = R[m][j]
            if ratio != ratio or cov <= 0:
                ax.add_patch(Rectangle(
                    (jj, y), 1, 1, facecolor="0.94", edgecolor="black",
                    lw=1.2, hatch="///"))
                ax.text(jj + .5, y + .5, "not\npredicted",
                        ha="center", va="center", fontsize=9,
                        color="0.25", fontweight="bold",
                        bbox=dict(boxstyle="square,pad=0.15",
                                  fc="white", ec="none", alpha=0.85))
                continue
            aad = ratio * scorelib.TASKS[j][3]
            if jj < N_RATIO:
                c = cmap(norm(np.clip(ratio, VMIN, VMAX)))
                rtxt = f"{ratio:.1f}" if ratio < 10 else f"{ratio:.0f}"
                txt = f"{_fmt_aad(aad, j)} / {rtxt}"
            else:
                c = (1.0, 1.0, 1.0, 1.0)
                txt = _fmt_aad(aad, j)
            ax.add_patch(Rectangle((jj, y), 1, 1, facecolor=c,
                                   edgecolor="black", lw=1.2))
            lum = .299 * c[0] + .587 * c[1] + .114 * c[2]
            tc = "white" if lum < 0.5 else "black"
            ax.text(jj + .5, y + .60, txt, ha="center", va="center",
                    fontsize=11.5, fontweight="bold", color=tc)
            ax.add_patch(Rectangle((jj + .15, y + .15), .70 * cov, .13,
                                   facecolor=tc, edgecolor="none"))
            ax.add_patch(Rectangle((jj + .15, y + .15), .70, .13,
                                   facecolor="none", edgecolor=tc,
                                   lw=1.0))
    # separate the ratio columns from the AAD-only columns
    ax.axvline(N_RATIO, color="black", lw=3.0)
    ax.set_xlim(0, n_t)
    ax.set_ylim(0, n_m)
    ax.set_xticks(np.arange(n_t) + .5)
    ax.set_xticklabels([COL_LABEL[j] for j in COLS], fontsize=10.5)
    ax.set_yticks(np.arange(n_m) + .5)
    ax.set_yticklabels([style.MODEL_STYLE[m]["label"]
                        for m in ROWS][::-1], fontsize=12)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return plt.cm.ScalarMappable(norm=norm, cmap=cmap)


def main():
    which = "pub" if "--published" in sys.argv else "r2"
    R = scorelib.load(which)
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    sm = draw(ax, R)
    cb = fig.colorbar(sm, ax=ax, fraction=.032, pad=.02, extend="both")
    cb.set_label("ratio = AAD / inter-laboratory reproducibility", fontsize=12)
    cb.set_ticks([1, 2, 5, 10])
    cb.set_ticklabels(["1", "2", "5", "10"])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=11)
    # coverage key, in the margin under the model names
    key = ("bar under each number: coverage of that property "
           "(full width = 100 %)")
    ax.text(-0.012, -0.105, key,
            transform=ax.transAxes, fontsize=10, fontweight="bold",
            color="0.30", ha="left", va="top", linespacing=1.45)
    suffix = "_published" if which == "pub" else ""
    style.save(fig, FIGS / f"fig_scorecard{suffix}.pdf")

    print(f"\n{which}: AAD / reproducibility  (coverage)")
    for m in ROWS:
        cells = "".join(
            "      not returned" if r != r
            else f"{r:10.1f} ({c*100:3.0f}%)" for r, c in R[m])
        print(f"  {style.MODEL_STYLE[m]['label']:<22}{cells}")


if __name__ == "__main__":
    main()
