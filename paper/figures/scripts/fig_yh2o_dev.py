"""fig_yh2o_dev: water content of the gas-rich phase as a RELATIVE
DEVIATION from the measurements, rather than as an absolute value.

The absolute version (fig_yh2o) needs a logarithmic ordinate, because
y_H2O spans three decades across these panels, and a log ordinate
flatters and punishes models unevenly: a factor-of-two miss looks
small where the values are large and large where they are small.
Plotting (model - data) / data removes the scale entirely, so every
model is judged on the same quantity the AAD is computed from, and the
14.4 % cross-source reproducibility of this family
(Section on the noise floor) becomes a band of constant width that
either contains a curve or does not.

Shares its panels, its curves and its style with fig_yh2o.
Usage: python3 fig_yh2o_dev.py
"""
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CODE = HERE.parents[2] / "code"
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
DATA = HERE.parent / "data"   # inputs stay in paper/figures/data; only outputs follow PAPERV_OUT

#: measured cross-source reproducibility of the water-content family
FLOOR = 14.4
YLO, YHI = -110.0, 170.0

STYLE_KEY = {}
PANELS = [
    ("A", "298 K, water", lambda d: (d.gas == "co2")
     & (d.m_Na + d.m_K + d.m_Ca + d.m_Mg == 0)
     & (d.T_K > 297.0) & (d.T_K < 299.0)),
    ("B", "373 K, water", lambda d: (d.gas == "co2")
     & (d.m_Na + d.m_K + d.m_Ca + d.m_Mg == 0)
     & (d.T_K > 372.5) & (d.T_K < 373.7) & (d.P_bar <= 1000.0)),
    ("C", "358 K, 2.56 mol/kg NaCl", lambda d: (d.gas == "co2")
     & (d.m_Na > 2.4) & (d.m_Na < 2.7)
     & (d.T_K > 357.0) & (d.T_K < 359.0)),
]


sys.path.insert(0, str(CODE))


def main():
    from bench.core.scoring import load_rows   # GasBrineBench v1.2 as vendored in the bench
    exp = load_rows(props=["y_h2o"])
    exp = exp[exp["reliable"]].copy()           # reliable points only
    curves = pd.concat(
        [pd.read_csv(DATA / f"yh2o_curves_{g}.csv")
         for g in ("system", "venv")
         if (DATA / f"yh2o_curves_{g}.csv").exists()],
        ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True)
    for ax, (panel, label, sel) in zip(axes, PANELS):
        d = exp[sel(exp)].sort_values("P_bar")
        ax.axhspan(-FLOOR, FLOOR, color="0.87", zorder=0)
        ax.axhline(0.0, color="0.35", lw=1.4, zorder=1)
        for name, g in curves[curves["panel"] == panel].groupby("model"):
            st = style.MODEL_STYLE[STYLE_KEY.get(name, name)]
            g = g.dropna(subset=["y"]).sort_values("P_bar")
            g = g[g["y"] > 0]
            if not len(g):
                continue
            dev = np.array([100.0 * (np.interp(P, g["P_bar"], g["y"]) - v)
                            / v for P, v in zip(d["P_bar"], d["value"])])
            # values above YHI are drawn but cut off by the frame: the curve
            # visibly leaves through the top (the text gives the range)
            ax.plot(d["P_bar"], dev, color=st["color"],
                    linestyle=st["ls"], marker=style.MODEL_MARKERS[name], ms=6, mec="black", mew=0.6,
                    label=st["label"], zorder=3,
                    lw=2.8 if name.startswith("ecpa") else 2.2)
            # nothing may leave the panel silently
        ax.set_xlabel(r"$P$ [bar]")
        ax.set_ylim(YLO, YHI)
        ax.text(0.5, 0.035, label, transform=ax.transAxes, ha="center",
                va="bottom", fontweight="bold", fontsize=12,
                bbox=dict(fc="white", ec="black", lw=1.2))
    axes[0].set_ylabel(r"$(y_{\rm H_2O}^{\rm mod}-y_{\rm H_2O}^{\rm exp})"
                       r"/y_{\rm H_2O}^{\rm exp}$  [%]")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center",
               bbox_to_anchor=(0.5, 1.09), ncol=len(labels),
               fontsize=11, handlelength=2.6)
    fig.tight_layout()
    style.save(fig, FIGS / "fig_yh2o_dev.pdf")

    # the numbers the caption and the text lean on
    print("\nms-eCPA+ deviation by panel:")
    for panel, label, sel in PANELS:
        d = exp[sel(exp)].sort_values("P_bar")
        g = curves[(curves["panel"] == panel)
                   & (curves["model"] == "ecpa_plus_v2")]
        g = g.dropna(subset=["y"]).sort_values("P_bar")
        dev = np.array([100.0 * (np.interp(P, g["P_bar"], g["y"]) - v) / v
                        for P, v in zip(d["P_bar"], d["value"])])
        hi = d["P_bar"] > 70
        print(f"  {label:<26} all: {np.abs(dev).mean():6.1f}%   "
              f"P>70 bar: {dev[hi].mean():+7.1f}% (n={hi.sum()})")


if __name__ == "__main__":
    main()
