"""fig_published_vs_refit: dumbbell chart of published vs round-2
(u2) re-optimized AAD per model, for CO2 solubility, CO2 water
content, and brine density. The refit collapse (solubility) and the
structural ceilings (the properties that do NOT collapse) in one
figure. Shaded band = measured cross-source reproducibility floor.

Reads bench/results/comparison_one.csv (written by bench/assemble_one.py).
Usage: python3 fig_pub_vs_refit.py
"""
import sys
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = HERE.parents[2] / "code" / "bench" / "results"
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent

# The density of sw_original and sw_msw is not in comparison_one,
# so the rho panel has no marker for them.
MODELS = ["duan", "spycher_pruess", "sw_original", "sw_msw",
          "e_pr_cpa", "epcsaft", "esaft_vr_mie", "ecpa_plus_v2"]
PANELS = [
    ("solubility_molality", "co2", r"CO$_2$ solubility AAD [%]", 4.6),
    ("y_h2o", "co2", r"$y_{\rm H_2O}$ (CO$_2$) AAD [%]", 14.4),
    ("rho", "-", r"$\rho$ AAD [%]", None),
]
# The published-side rho of the salted cubics and e-PR-CPA is a
# guard-released capability (never author-validated), so it is absent
# from the default scorecards and from comparison_v2. Read it from the
# rho_capability run instead of hardcoding one number: without it those
# entrants would show a re-optimized density marker with nothing to
# compare it against, which reads as an improvement from nowhere.
def _rho_capability():
    """Guard-released density AAD of the guarded entrants (final run, reliable points)."""
    import sys
    sys.path.insert(0, str(RESULTS.parents[1]))
    from bench import assemble_one as A1
    out = {}
    for f in sorted((A1.ONE / "rho_capability").glob("*_score.csv")):
        e = f.name.replace("_score.csv", "")
        d = A1.reliable(pd.read_csv(f, keep_default_na=False, low_memory=False))
        d = d[(d["property"] == "rho") & (d["status"] == "ok")]
        if len(d) and e in A1.NAMES:
            out[A1.NAMES[e]] = float(pd.to_numeric(d["dev"]).abs().mean())
    return out


#: top of the y axis: one model row per unit, plus an empty strip for
#: the "data floor" annotation so it cannot overlap the first row
TOP = len(MODELS) - 0.4 + 0.75


def main():
    cmp2 = pd.read_csv(RESULTS / "comparison_one.csv")
    RHO_CAPABILITY = _rho_capability()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
    ypos = {m: len(MODELS) - 1 - i for i, m in enumerate(MODELS)}

    for ax, (prop, gas, xlabel, floor) in zip(axes, PANELS):
        blk = cmp2[(cmp2["property"] == prop) & (cmp2["gas"] == gas)]
        for m in MODELS:
            r = blk[blk["model"] == m]
            pub = r["aad_pub"].iloc[0] if len(r) else float("nan")
            # main-text round 2 = uD2 (columns rD) since 2026-10-01
            ref = r["aad_rD"].iloc[0] if len(r) and "aad_rD" in r \
                else float("nan")
            if prop == "rho" and (pub != pub) and m in RHO_CAPABILITY:
                pub = RHO_CAPABILITY[m]
            y = ypos[m]
            st = style.MODEL_STYLE[m]
            if pub == pub and ref == ref:
                ax.plot([pub, ref], [y, y], color=st["color"], lw=2.0,
                        zorder=2)
            if pub == pub:
                ax.plot(pub, y, marker="o", mfc="none",
                        mec=st["color"], mew=2.0, ms=9, ls="none",
                        zorder=3)
            if ref == ref:
                ax.plot(ref, y, marker="o", color=st["color"], ms=9,
                        ls="none", zorder=4)
        if floor:
            ax.axvspan(0, floor, color="0.85", zorder=0)
            # one line in the reserved strip above the top row: the
            # two-line version at the old top limit ran down into the
            # first model's markers
            ax.text(floor, TOP - 0.12, " data floor",
                    fontsize=10, fontweight="bold", color="0.35",
                    va="top", ha="left")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylim(-0.6, TOP)
        if prop == "solubility_molality":
            ax.set_xticks([5, 7, 10, 15, 22])
        elif prop == "rho":
            # to 15 %: the salted cubics sit at 11 % on both sides
            # (untranslated PR liquid water), and a 10 % right edge
            # clipped them onto the frame
            ax.set_xticks([0.5, 1, 2, 5, 10])
            ax.set_xlim(0.45, 17.0)
        else:
            ax.set_xticks([20, 50, 100, 500, 1500])
        ax.get_xaxis().set_major_formatter(
            plt.matplotlib.ticker.ScalarFormatter())
        ax.minorticks_off()
    axes[0].set_yticks([ypos[m] for m in MODELS])
    axes[0].set_yticklabels([style.MODEL_STYLE[m]["label"]
                             for m in MODELS])
    # open = published, filled = re-optimized (legend on last panel)
    h_open = plt.Line2D([], [], marker="o", mfc="none", mec="black",
                        mew=2.0, ms=9, ls="none", label="published")
    h_fill = plt.Line2D([], [], marker="o", color="black", ms=9,
                        ls="none", label="re-optimized")
    # upper left of the rho panel: Duan returns no density, so that
    # corner is empty. Lower right sat a few points from eSAFT-VR
    # Mie's published marker.
    axes[2].legend(handles=[h_open, h_fill], loc="upper left",
                   fontsize=10.5, borderaxespad=0.4)
    fig.tight_layout()
    style.save(fig, FIGS / "fig_published_vs_refit.pdf")


if __name__ == "__main__":
    main()
