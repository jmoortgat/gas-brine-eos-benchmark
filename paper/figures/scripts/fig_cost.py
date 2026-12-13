"""fig_cost: cost vs accuracy. x = median wall time per CO2
equilibrium point on the common lattice and bare-VLE solver route
(cost_sweep_summary.csv, log scale); y = round-2 re-optimized CO2
solubility AAD on the full database (published AAD, open symbol, for
the published-only entrants). ms-eCPA+ is timed on the
route-parity bare-VLE entrant; its production stability+flash route
is the second annotated point at identical accuracy.

Reads bench/results/{cost_sweep_summary.csv, comparison_one.csv}.
Usage: python3 fig_cost.py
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

#: (timing entrant, accuracy model, refit?, label dx/dy in points)
POINTS = [
    # lifted clear of SW Liu-2022's label, which sat at the same height
    # one marker to the right and read as one run of text with it
    ("duan", "duan", True, (2, -20)),
    ("spycher_pruess", "spycher_pruess", True, (8, 6)),
    # sw_original stopped being published-only on 2026-09-14; it now
    # carries a round-2 optimum like every other timed entrant, so it
    # is plotted as a filled (re-optimized) point
    ("sw_original", "sw_original", True, (-10, 8)),
    ("sw_msw", "sw_msw", True, (10, -14)),
    ("epcsaft", "epcsaft", True, (-10, 2)),
    ("e_pr_cpa_nb", "e_pr_cpa", True, (8, 0)),
    ("ecpa_plus_v2_born_f", "ecpa_plus_v2", True, (10, 4)),
    ("esaft_vr_mie_teqp_nb", "esaft_vr_mie", True, (-14, -4)),
]
ENGINE_NOTE = {}
#: one marker per model class, so the classes separate without color
CLASS_MARKER = {"C": "o", "B": "s", "A": "^"}
CLASS_OF = {"duan": "C", "spycher_pruess": "C", "sw_original": "B", "sw_msw": "B",
            "epcsaft": "A", "e_pr_cpa": "A", "ecpa_plus_v2": "A", "esaft_vr_mie": "A"}


def main():
    cost = pd.read_csv(RESULTS / "cost_sweep_summary.csv")
    cmp2 = pd.read_csv(RESULTS / "comparison_one.csv")
    sol = cmp2[(cmp2["property"] == "solubility_molality")
               & (cmp2["gas"] == "co2")]

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    for timing, model, refit, (dx, dy) in POINTS:
        c = cost[(cost["model"] == timing) & (cost["gas"] == "co2")]
        r = sol[sol["model"] == model]
        if not len(c) or not len(r):
            print("skip", timing, model)
            continue
        t = float(c["t_med_s"].iloc[0])
        # main-text round 2 = uD2 (columns rD) since 2026-10-01
        aad = float(r["aad_rD"].iloc[0]) if refit \
            else float(r["aad_pub"].iloc[0])
        st = style.MODEL_STYLE[model]
        kw = dict(color=st["color"]) if refit else \
            dict(mfc="none", mec=st["color"], mew=2.0)
        ax.plot(t, aad, marker=CLASS_MARKER[CLASS_OF[model]], ms=11, mec="black", mew=1.0,
                ls="none", zorder=4, **kw)
        note = ENGINE_NOTE.get(model)
        text = st["label"] + (f"\n({note})" if note else "")
        ax.annotate(text, (t, aad), textcoords="offset points",
                    xytext=(dx, dy), fontsize=10.5, fontweight="bold",
                    ha="left" if dx > 0 else "right")
        if False:   # the retired Python stability-route markers
            cp = cost[(cost["model"] == model)
                      & (cost["gas"] == "co2")]
            tp = float(cp["t_med_s"].iloc[0])
            ax.plot(tp, aad, marker="D", ms=8, ls="none",
                    color=st["color"], zorder=4)
            ax.plot([t, tp], [aad, aad], color=st["color"], lw=1.2,
                    ls=":", zorder=2)
            if timing != "ecpa_plus_v2_vle":
                continue
            ax.annotate("+ stability\nanalysis", (tp, aad),
                        textcoords="offset points", xytext=(0, 10),
                        fontsize=10, fontweight="bold", ha="center")
    ax.axhspan(0, 4.6, color="0.85", zorder=0)   # CO2 mean cross-source spread (noise_floor.md)
    # low in the band, where it is clear of the two entrants that sit
    # inside it: at the top of the band it ran into e-PR-CPA's label
    # and reached the right spine
    ax.text(0.97, 2.2, "data reproducibility floor",
            transform=ax.get_yaxis_transform(), fontsize=10.5,
            fontweight="bold", color="0.35", ha="right", va="center")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker=CLASS_MARKER[k], ls="none", ms=10, mfc="0.6", mec="black",
                label=lab) for k, lab in (("C", r"Class C ($\gamma$–$\varphi$)"), ("B", "Class B (cubic)"),
                                          ("A", "Class A (electrolyte EoS)"))]
    ax.legend(handles=h, loc="upper left", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlabel(r"$t_{\rm med}$ per point [s]")
    ax.set_ylabel(r"CO$_2$ solubility AAD [%]")
    ax.set_ylim(0, 16.0)
    fig.tight_layout()
    style.save(fig, FIGS / "fig_cost.pdf")


if __name__ == "__main__":
    main()
