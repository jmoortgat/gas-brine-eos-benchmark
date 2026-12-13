"""fig_stress: what the two kinds of validity guard hide.

(a) e-PR-CPA CO2 solubility vs NaCl molality at 100 bar, 323 K and
    373 K -- in-domain prediction (solid) and beyond-validity
    extrapolation (dashed, guards released), with the 3.5 mol/kg
    gas-brine guard marked.
(b) Duan-Sun CO2 solubility vs NaCl molality over the same and a
    geothermal condition, carried far past the authors' own
    4.3 mol/kg ionic-strength limit. The correlation is a polynomial
    in the molalities: extrapolated far enough it turns around and
    predicts salting-IN. The turning point is marked per isotherm; at
    423 K / 500 bar it sits at 6.9 mol/kg, within a factor 1.6 of the
    stated limit.

Panel (a) is the case where the guard protects the user from a large
one-signed error; panel (b) is the case where the guard protects the
user from a qualitatively wrong trend. Open symbols in (a) =
experimental data (sources pooled per isotherm; P within 100 +- 15 bar).

Usage: python3 fig_stress.py   (system python)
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
sys.path.insert(0, str(CODE))
from bench.models import get_model  # noqa: E402
from bench.models.correlations.duan_sun_co2 import (  # noqa: E402
    MAX_IONIC_STRENGTH as DUAN_I_MAX)

FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
P0 = 100.0
M_GUARD = 3.5
ISOTHERMS = [(323.15, "#0072B2", "s"), (373.15, "#000000", "o")]

#: panel (b) conditions: the storage window and a geothermal point
DUAN_CONDS = [(323.15, 100.0, "#0072B2", "-"),
              (373.15, 200.0, "#000000", "--"),
              (423.15, 500.0, "#D55E00", "-.")]
M_MAX_B = 20.0


def panel_eprcpa(ax, s):
    model = get_model("e_pr_cpa_nb")      # the final-run entrant, published parameters
    handles = []
    for T, color, marker in ISOTHERMS:
        d = s[(abs(s.T_K - T) < 2.0) & (abs(s.P_bar - P0) < 15.0)]
        h, = ax.plot(d["m_Na"], d["value"], marker=marker, mfc="none",
                     mec=color, mew=1.6, ls="none", ms=7, zorder=5,
                     label=f"exp. {T:.0f} K")
        handles.append(h)
        mgrid = np.linspace(0.0, 6.0, 25)
        model.stress = True   # release POLICY validity guards
        y = []
        for m in mgrid:
            try:
                y.append(model.solubility("co2", T, P0,
                                          (m, m, 0, 0, 0, 0)))
            except Exception:  # noqa: BLE001
                y.append(np.nan)
        y = np.array(y)
        inside = mgrid <= M_GUARD + 1e-9
        ax.plot(mgrid[inside], y[inside], color=color, ls="-")
        ax.plot(mgrid[mgrid >= M_GUARD], y[mgrid >= M_GUARD],
                color=color, ls="--", lw=2.2)
    handles.append(plt.Line2D([], [], color="0.3", ls="-",
                              label="e-PR-CPA, in domain"))
    handles.append(plt.Line2D([], [], color="0.3", ls="--",
                              label="beyond validity"))
    ax.axvline(M_GUARD, color="0.4", lw=1.6, ls=":", zorder=0)
    # anchored at the TOP: growing up from the axis ran the label
    # straight through both solubility curves
    ax.text(M_GUARD - 0.12, 0.97, "validity boundary",
            transform=ax.get_xaxis_transform(), rotation=90,
            va="top", ha="right", fontsize=11, fontweight="bold",
            color="0.25",
            bbox=dict(boxstyle="square,pad=0.12", fc="white",
                      ec="none"))
    ax.set_xlabel(r"NaCl molality [mol/kg]")
    ax.set_ylabel(r"CO$_2$ solubility [mol/kg]")
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0.25, 1.6)
    return handles


def panel_duan(ax):
    model = get_model("duan")
    model.stress = True             # release the salinity POLICY guard
    mgrid = np.linspace(0.05, M_MAX_B, 200)
    handles = []
    for T, P, color, ls in DUAN_CONDS:
        y = []
        for m in mgrid:
            try:
                y.append(model.solubility("co2", T, P,
                                          (m, m, 0, 0, 0, 0)))
            except Exception:  # noqa: BLE001
                y.append(np.nan)
        y = np.array(y)
        inside = mgrid <= DUAN_I_MAX + 1e-9
        h, = ax.plot(mgrid[inside], y[inside], color=color, ls=ls,
                     lw=2.4, label=f"{T:.0f} K, {P:.0f} bar")
        ax.plot(mgrid[~inside], y[~inside], color=color, ls=ls,
                lw=1.8, alpha=0.75)
        handles.append(h)
        k = int(np.nanargmin(y))
        ax.plot([mgrid[k]], [y[k]], marker="v", ms=9, color=color,
                mec="black", mew=1.2, zorder=6, clip_on=False)
    ax.axvline(DUAN_I_MAX, color="0.4", lw=1.6, ls=":", zorder=0)
    ax.text(DUAN_I_MAX - 0.35, 0.97,
            f"stated limit {DUAN_I_MAX} mol/kg",
            transform=ax.get_xaxis_transform(), rotation=90,
            va="top", ha="right", fontsize=10, fontweight="bold",
            color="0.25",
            bbox=dict(boxstyle="square,pad=0.12", fc="white",
                      ec="none"))
    handles.append(plt.Line2D([], [], marker="v", ls="none", ms=9,
                              color="0.3", mec="black", mew=1.2,
                              label="salting-in onset"))
    ax.set_xlabel(r"NaCl molality [mol/kg]")
    ax.set_ylabel(r"CO$_2$ solubility [mol/kg]")
    ax.set_xlim(0, M_MAX_B)
    ax.set_yscale("log")
    return handles


def main():
    from bench.core.scoring import load_rows   # GasBrineBench v1.2 as vendored in the bench
    s = load_rows(props=["solubility_molality"])
    s = s[s["reliable"]]                        # reliable points only
    s = s[(s.gas == "co2") & (s.property == "solubility_molality")
          & (s.m_Na > 0)
          & (s[["m_K", "m_Ca", "m_Mg", "m_SO4"]].abs().sum(axis=1)
             < 1e-12)]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    h_a = panel_eprcpa(axes[0], s)
    h_b = panel_duan(axes[1])
    for ax, tag in zip(axes, "ab"):
        ax.text(0.02, 0.97, f"({tag})", transform=ax.transAxes,
                va="top", ha="left", fontsize=15, fontweight="bold")
    # Legends sit ABOVE their axes: both panels' data sweep from the
    # upper left to the lower right and back, so every in-axes corner
    # is occupied at some (T, P) and loc='best' lands on a curve.
    axes[0].legend(handles=h_a, loc="lower center", ncol=2,
                   fontsize=9.5, bbox_to_anchor=(0.5, 1.01))
    axes[1].legend(handles=h_b, loc="lower center", ncol=2,
                   fontsize=9.5, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout()
    style.save(fig, FIGS / "fig_stress.pdf")


if __name__ == "__main__":
    main()
