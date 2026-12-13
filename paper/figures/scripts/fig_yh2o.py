"""fig_yh2o: water content of the gas-rich phase vs pressure.

Three panels: (a) CO2/water 298 K, (b) CO2/water 373 K,
(c) CO2 / 2.56 mol/kg NaCl 358 K (Jooss 2026). Open symbols =
experimental sources; lines = model predictions computed by
compute_yh2o_curves.py (run in both interpreters first).

Usage: python3 fig_yh2o.py
"""
import sys
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import style  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

CODE = HERE.parents[2] / "code"
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
DATA = HERE.parent / "data"   # inputs stay in paper/figures/data; only outputs follow PAPERV_OUT

#: pretty names for experimental sources
SRC_LABEL = {
    "HOU": "Hou 2013", "Valtz": "Valtz 2004", "king": "King 1992",
    "MULLER": "Müller 1988", "TODHEIDE": "Tödheide 1963",
    "JOOSS(2026)": "Jooss 2026", "KING(1971)": "King 1971",
    "ZAWISZA(1981)": "Zawisza 1981", "WANG(2013)": "Wang 2013",
}
#: curve entrant -> style key (teqp backend draws as eSAFT-VR Mie)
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

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    for ax, (panel, label, sel) in zip(axes, PANELS):
        d = exp[sel(exp)]
        for i, (src, g) in enumerate(sorted(d.groupby("source"),
                                            key=lambda kv: -len(kv[1]))):
            ax.plot(g["P_bar"], 100.0 * g["value"],
                    label=SRC_LABEL.get(src, src), **style.data_kw(i))
        for name, g in curves[curves["panel"] == panel].groupby("model"):
            st = style.MODEL_STYLE[STYLE_KEY.get(name, name)]
            g = g.dropna(subset=["y"]).sort_values("P_bar")
            g = g[g["y"] > 0]
            if not len(g):
                continue
            ax.plot(g["P_bar"], 100.0 * g["y"], color=st["color"],
                    linestyle=st["ls"], label=st["label"], zorder=3,
                    marker=style.MODEL_MARKERS[name], ms=6, mec="black", mew=0.6,
                    markevery=0.14)  # evenly spaced along the drawn curve
        ax.set_yscale("log")
        ax.set_xlabel(r"$P$ [bar]")
        ax.text(0.97, 0.97, label, transform=ax.transAxes,
                ha="right", va="top", fontweight="bold", fontsize=12,
                bbox=dict(fc="white", ec="black", lw=1.2))
    axes[0].set_ylabel(r"$y_{\rm H_2O}$ [mol %]")
    # split legends: data sources in a reserved one-row band at the
    # bottom of each panel (never over curves); models once, on top
    for ax in axes:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo * 0.52, hi)
        # the reserved band can leave a decade tick sitting on the
        # bottom spine, which clips its label in half
        style.trim_edge_ticks(ax, "y")
        handles, labels = ax.get_legend_handles_labels()
        dat = [(h, l) for h, l in zip(handles, labels)
               if l in SRC_LABEL.values()]
        if dat:
            style.legend_fit(
                ax, [h for h, _ in dat], [l for _, l in dat],
                loc="lower center", ncol=len(dat),
                columnspacing=0.7, handletextpad=0.1,
                borderpad=0.25, borderaxespad=0.45)
    handles, labels = axes[1].get_legend_handles_labels()
    mod = [(h, l) for h, l in zip(handles, labels)
           if l not in SRC_LABEL.values()]
    fig.legend([h for h, _ in mod], [l for _, l in mod],
               loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=min(len(mod), 5), fontsize=11.5,
               handlelength=2.6)
    # reserve a band above the panels for the two-row figure legend, so it
    # never sits on the curves or the panel labels
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    style.save(fig, FIGS / "fig_yh2o.pdf")


if __name__ == "__main__":
    main()
