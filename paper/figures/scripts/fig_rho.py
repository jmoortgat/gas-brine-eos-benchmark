"""fig_rho: brine-density deviation vs T for the density-capable
models, at three NaCl molalities (Al Ghafri 2012 data), with
re-optimized parameters.

Deviation plot: the experimental data are the zero line; model
deviations are lines+markers (no experimental scatter symbols here,
so markers on model lines are allowed by the repo conventions).

Usage: python3 fig_rho.py   (system python; reads bench/results/)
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

RESULTS = HERE.parents[2] / "code" / "bench" / "results"
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent

# density is a policy-guarded capability for the salted cubic and
# e-PR-CPA (available but not author-validated): their rho scores live
# in FINAL_v12/rho_capability/ (guard-released, NaCl points only)
MODELS = ["sw_msw", "e_pr_cpa", "epcsaft", "esaft_vr_mie", "ecpa_plus_v2"]
CAPABILITY_DIR = {"sw_msw", "e_pr_cpa"}
#: one marker per model, so the curves separate without color
MARKERS = style.MODEL_MARKERS
P_TARGET = 400.0     # bar: one isobar per (T, m) group
M_TARGETS = [1.0, 3.0, 6.0]


sys.path.insert(0, str(HERE.parents[2] / "code"))
from bench import assemble_one as A1  # noqa: E402  (the final run, GasBrineBench v1.2)

ENTRANT = {v: k for k, v in A1.NAMES.items()}


def _al_ghafri_nacl(df):
    """Al Ghafri et al. (2012) density rows in NaCl brine (reliable, scored)."""
    df = A1.reliable(df)
    df = df[(df["property"] == "rho") & (df["status"] == "ok")]
    df = df[df["source"].str.startswith("ALGHAFRI(2012)")]
    return df[(df["m_Na"] > 0)
              & (df[["m_K", "m_Ca", "m_Mg", "m_SO4"]].abs().sum(axis=1) < 1e-12)]


def load_rho(model):
    """Re-optimized parameters (all-data fit of the final run).  For the guarded models
    (density not validated by their authors, so absent from the default scores) the density
    is computed here with the re-fitted parameters and the guard released, at the points of
    their guard-released published-parameter score (FINAL_v12/rho_capability)."""
    import json
    from bench.models import get_model
    e = ENTRANT[model]
    if model not in CAPABILITY_DIR:
        return _al_ghafri_nacl(pd.read_csv(A1.refit_path(e), keep_default_na=False,
                                           na_values=["nan", "NaN", ""], low_memory=False))
    df = _al_ghafri_nacl(pd.read_csv(A1.ONE / "rho_capability" / f"{e}_score.csv",
                                     keep_default_na=False, na_values=["nan", "NaN", ""],
                                     low_memory=False)).copy()
    ck = json.loads((A1.ONE / f"refit_{e}_G2_{A1.START_OF.get(e, A1.START)}.json").read_text())
    mod = get_model(e)
    mod.set_params(dict(ck["x_best"]))
    mod.stress = True
    ion = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
    pred = [mod.rho_brine(float(r.T_K), float(r.P_bar), [float(getattr(r, c)) for c in ion])
            for r in df.itertuples()]
    df["dev"] = 100.0 * (np.array(pred) - df["value"].astype(float)) / df["value"].astype(float)
    return df


def main():
    base = load_rho("ecpa_plus_v2")
    mols = sorted(base["m_Na"].unique())
    panels = [min(mols, key=lambda m: abs(m - t)) for t in M_TARGETS]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=True)
    for ax, m in zip(axes, panels):
        for name in MODELS:
            df = load_rho(name)
            df = df[np.isclose(df["m_Na"], m, atol=1e-6)]
            if not len(df):
                continue
            rows = []
            for T, g in df.groupby("T_K"):
                r = g.iloc[(g["P_bar"] - P_TARGET).abs().argsort()[:1]]
                rows.append((T, float(r["dev"].iloc[0])))
            rows.sort()
            T = [r[0] for r in rows]
            d = [r[1] for r in rows]
            st = style.MODEL_STYLE[name]
            ax.plot(T, d, color=st["color"], linestyle=st["ls"],
                    marker=MARKERS[name], ms=6, label=st["label"])
        ax.axhline(0.0, color="0.4", lw=1.2, zorder=0)
        ax.set_xlabel(r"$T$ [K]")
        ax.set_xticks([300, 350, 400, 450])
    # A headroom strip for the condition tag. At the bottom left it
    # sat on the SW-modified curve, hid two of its markers, and hung
    # over the bottom spine; the top left is empty in all three panels
    # (every curve starts near zero at 300 K). sharey: set once.
    lo, hi = axes[0].get_ylim()
    axes[0].set_ylim(lo, hi + 0.16 * (hi - lo))
    for ax, m in zip(axes, panels):
        ax.text(0.04, 0.96, f"{m:.2f} mol/kg", transform=ax.transAxes,
                va="top", ha="left", fontweight="bold", fontsize=13,
                bbox=dict(fc="white", ec="black", lw=1.2))
    axes[0].set_ylabel(r"$(\rho_{\rm mod}-\rho_{\rm exp})/\rho_{\rm exp}$  [%]")
    handles, labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6,
               fontsize=11.5, bbox_to_anchor=(0.5, 1.07),
               handlelength=2.4, columnspacing=1.0)
    fig.tight_layout()
    style.save(fig, FIGS / "fig_rho.pdf")


if __name__ == "__main__":
    main()
