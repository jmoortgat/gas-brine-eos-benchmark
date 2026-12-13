"""fig_profile: how many property families each model delivers within
a tolerance, as a performance profile.

x = tolerance tau in multiples of the measured experimental
reproducibility of each family (scorelib); y = the number of the six
property families the model returns within tau at >= COV_MIN coverage.
A family the model cannot answer, or answers on a subset, never
counts -- declining to answer is penalized exactly as much as
answering badly, which is the point of the construction.

This is the Dolan--More performance profile of optimization
benchmarking, applied to models rather than solvers. The curve that
is highest and furthest left is the best across the board; it
aggregates the property families without anyone choosing weights.

Left panel: published parameters. Right panel: round-2 re-optimized.
Reads bench/results/comparison_one.csv.
Usage: python3 fig_profile.py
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

FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
TAU_LO, TAU_HI = 0.6, 400.0


def curve(ax, which):
    n_fam = len(scorelib.TASKS)
    taus = np.logspace(np.log10(TAU_LO), np.log10(TAU_HI), 600)
    R = scorelib.load(which)
    n = len(scorelib.ORDER)
    for i, m in enumerate(scorelib.ORDER):
        vals = np.array(
            [r if (r == r and c >= scorelib.COV_MIN) else np.inf
             for r, c in R[m]], float)
        # a small vertical stagger: six entrants deliver exactly one
        # family and would otherwise be one indistinguishable line.
        # The steps are integers; the offset is cosmetic and stated in
        # the caption.
        off = (i - (n - 1) / 2) * 0.030
        y = np.array([(vals <= t).sum() for t in taus], float) + off
        st = style.MODEL_STYLE[m]
        # our two entrants sit on top of the pile: draw them last and
        # a little heavier so the reader can find them
        ours = m.startswith("ecpa")
        ax.step(taus, y, where="post", color=st["color"], ls=st["ls"],
                lw=3.0 if ours else 2.2, label=st["label"],
                zorder=6 if ours else 3,
                solid_capstyle="butt")
    ax.set_xscale("log")
    ax.set_xlim(TAU_LO, TAU_HI)
    ax.set_ylim(-0.4, n_fam + 1.0)
    ax.set_yticks(range(n_fam + 1))
    ax.axvline(1.0, color="0.45", ls=":", lw=1.6, zorder=1)
    # left of the line: nothing can happen below tau = 1, so this
    # strip is empty in both panels by construction
    ax.text(0.93, n_fam / 2.0, "data floor", fontsize=10.5,
            rotation=90, fontweight="bold", color="0.35",
            ha="center", va="center")
    ax.set_xlabel(r"tolerance $\tau$  [$\times$ data reproducibility]")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=True)
    for ax, which, tag in zip(axes, ("pub", "r2"),
                              ("published parameters",
                               "re-optimized")):
        curve(ax, which)
        ax.text(0.035, 0.965, tag, transform=ax.transAxes, ha="left",
                va="top", fontsize=12, fontweight="bold",
                bbox=dict(fc="white", ec="black", lw=1.2))
    axes[0].set_ylabel("property families delivered\n"
                       r"(of 6, at $\geq$90% coverage)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center left",
               bbox_to_anchor=(0.995, 0.5), fontsize=10.5,
               handlelength=2.8, borderaxespad=0.0)
    fig.tight_layout()
    style.save(fig, FIGS / "fig_profile.pdf")

    # the two statements the caption makes, recomputed here so they
    # cannot drift away from the figure
    for which in ("pub", "r2"):
        R = scorelib.load(which)
        print(f"\n{which}: families delivered at tau = 1.5 / 3.5")
        for m in scorelib.ORDER:
            v = np.array([r if (r == r and c >= scorelib.COV_MIN)
                          else np.inf for r, c in R[m]], float)
            print(f"  {style.MODEL_STYLE[m]['label']:<22}"
                  f"{(v <= 1.5).sum()}  {(v <= 3.5).sum()}"
                  f"    all-6 at tau = "
                  f"{('%.1f' % v.max()) if np.isfinite(v.max()) else 'never'}")


if __name__ == "__main__":
    main()
