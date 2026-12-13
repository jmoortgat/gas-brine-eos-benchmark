"""Pairwise (paired, leave-laboratories-out) comparison, drawn as a ranked staircase.

Reads final_results/cv_paired_G2.csv (bench/cv_paired.py).  For one (property, gas) cell:
  * the models are sorted best to worst (significant wins minus significant losses, ties
    broken by the mean advantage over the others);
  * each cell above the diagonal gives the ADVANTAGE of the model on the y axis over the
    model on the x axis, mean(|dev_x| - |dev_y|) in % points, over the held-out points
    both evaluate (positive = the y-axis model is closer to the data), with its 95 %
    laboratory-bootstrap interval underneath;
  * coloured cells: the interval excludes zero (a significant difference); gray cells: no
    significant difference.  White: no common points.
Because the models are sorted, the first row is the best model's record against all others.

  python3 fig_paired_matrix.py   -> ../fig_paired_main.{pdf,png}, ../fig_paired_si.{pdf,png}
The figures are built at their FINAL printed size (about 6.5 in wide): do not rescale in LaTeX.
"""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

mpl.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
    "axes.linewidth": 1.2, "axes.edgecolor": "black", "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42})

HERE = Path(__file__).resolve().parent
import os
FIGS = Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT") else HERE.parent
#: FIG_CV=ONE: the full one-commit rerun (2026-10-02); default: the G2 campaign
CSV = HERE.parents[2] / "final_results" / f"cv_paired_{os.environ.get('FIG_CV', 'G2')}.csv"
SHORT = {"ms-eCPA+ (SRK)": "ms-eCPA+", "ms-eCPA+ (PR)": "ms-eCPA+(PR)", "SW original": "SW-92",
         "SW modified": "SW-C19", "SW Liu2022 printed": "SW-L22 as published", "SW Liu2022 computed": "SW-L22 recovered",
         "Duan-Sun/Mao": "Duan–Sun/Mao", "Spycher-Pruess": "Spycher–Pruess"}
PANELS = {"co2_sol": ("solubility_molality", "co2", "CO$_2$ solubility", 6.0),
          "ch4_sol": ("solubility_molality", "ch4", "CH$_4$ solubility", 6.0),
          "h2_sol": ("solubility_molality", "h2", "H$_2$ solubility", 10.0),
          "co2_y": ("y_h2o", "co2", "water content, CO$_2$", 15.0),
          "ch4_y": ("y_h2o", "ch4", "water content, CH$_4$", 15.0),
          # condition slices of the CO2 solubility cell (bench/cv_paired.py SLICES)
          "sl_storage": ("solubility_molality", "co2", "CO$_2$ solubility, storage window (297-433 K, $P \\geq 50$ bar)", 6.0, "storage"),
          "sl_hot": ("solubility_molality", "co2", "CO$_2$ solubility, hot ($T \\geq 373$ K)", 8.0, "hot"),
          "sl_high_m": ("solubility_molality", "co2", "CO$_2$ solubility, high salinity (total ion molality $\\geq 4$ mol/kg)", 8.0, "high_m"),
          "sl_low_P": ("solubility_molality", "co2", "CO$_2$ solubility, low pressure ($P < 50$ bar)", 8.0, "low_P")}
_PUOR = plt.get_cmap("PuOr")
#: entrants shown only in the SI figures
SI_ONLY = ("ms-eCPA", "ms-eCPA+ (PR)", "SW Liu2022 printed", "SW Liu2022 computed")


def _tinted(v, vmax):
    """Colour of a SIGNIFICANT cell: purple (y-axis model closer) / orange (farther); the tint
    starts at 30 % so that even a small significant difference is clearly coloured."""
    s = np.sign(v) if v != 0 else 1.0
    tint = 0.30 + 0.70 * min(abs(v) / vmax, 1.0)
    return _PUOR(0.5 + 0.5 * s * tint)


def tinted_cmap(vmax, n=256):
    vals = np.linspace(-vmax, vmax, n)
    return mpl.colors.ListedColormap([_tinted(v, vmax) for v in vals])


CMAP = None            # set per figure from tinted_cmap(vmax)
NS_FACE, NS_EDGE, NS_TEXT = "white", "#c8c8c8", "#6e6e6e"   # not significant: white, thin gray edge


def cell_data(df, prop, gas, exclude=SI_ONLY, sl="all"):
    """Ranked models and (advantage, lo, hi, significant) for the pairs (i better-ranked than j)."""
    r = df[(df.property == prop) & (df.gas == gas) & (df.slice == sl)]
    models = sorted((set(r.A) | set(r.B)) - set(exclude))
    adv = {}                                          # (me, other) -> (mean, lo, hi)
    for _, x in r.iterrows():
        if x.A in models and x.B in models:
            adv[(x.B, x.A)] = (x.mean_diff, x.lo, x.hi)          # B's advantage over A = A - B
            adv[(x.A, x.B)] = (-x.mean_diff, -x.hi, -x.lo)
    score = {m: [0, 0.0, 0] for m in models}                      # wins - losses, mean adv, n
    for (me, other), (m, lo, hi) in adv.items():
        score[me][0] += (1 if lo > 0 else -1 if hi < 0 else 0)
        score[me][1] += m
        score[me][2] += 1
    order = sorted(models, key=lambda k: (-score[k][0], -score[k][1] / max(score[k][2], 1)))
    return order, adv


def staircase(fig, ox, oy, order, adv, vmax, cell_w, cell_h, tag, label, W, H, fs=(6.6, 4.6)):
    """Draw one staircase panel with its upper-left corner of the grid at (ox, oy) inches
    (oy measured from the BOTTOM of the figure)."""
    n = len(order)
    nc, nr = n - 1, n - 1                       # columns: models 2..n, rows: models 1..n-1
    ax = fig.add_axes([ox / W, (oy - nr * cell_h) / H, nc * cell_w / W, nr * cell_h / H])
    ax.set_xlim(0, nc); ax.set_ylim(nr, 0)
    for i in range(nr):
        for j in range(nc):
            jj = j + 1                              # model index of the column
            if jj <= i:
                continue                            # below / on the diagonal: not drawn
            key = (order[i], order[jj])
            if key not in adv:
                ax.add_patch(Rectangle((j, i), 1, 1, fc="white", ec="#bbbbbb", lw=0.6, hatch="////"))
                continue
            m, lo, hi = adv[key]
            sig = lo > 0 or hi < 0
            if sig:                                    # filled, outlined, bold
                r_, g_, b_, _ = _tinted(m, vmax)
                lum = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
                tc = "white" if lum < 0.45 else "black"
                ax.add_patch(Rectangle((j, i), 1, 1, fc=(r_, g_, b_), ec="black", lw=1.8, zorder=3))
                ax.text(j + 0.5, i + 0.36, f"{m:.1f}", ha="center", va="center", fontsize=7.2, color=tc, zorder=4)
                ax.text(j + 0.5, i + 0.72, f"[{lo:.1f}, {hi:.1f}]", ha="center", va="center",
                        fontsize=5.5, color=tc, fontweight="normal", zorder=4)
            else:                                      # white, thin gray edge, gray text
                ax.add_patch(Rectangle((j, i), 1, 1, fc=NS_FACE, ec=NS_EDGE, lw=0.8, zorder=1))
                ax.text(j + 0.5, i + 0.36, f"{m:.1f}", ha="center", va="center", fontsize=7.2,
                        color=NS_TEXT, fontweight="normal")
                ax.text(j + 0.5, i + 0.72, f"[{lo:.1f}, {hi:.1f}]", ha="center", va="center",
                        fontsize=5.5, color=NS_TEXT, fontweight="normal")
    ax.set_xticks(np.arange(nc) + 0.5); ax.set_yticks(np.arange(nr) + 0.5)
    ax.set_xticklabels([SHORT.get(k, k) for k in order[1:]], rotation=45, ha="left", rotation_mode="anchor")
    ax.set_yticklabels([SHORT.get(k, k) for k in order[:-1]])
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.0, 1.0, "", transform=ax.transAxes)
    fig.text((ox - 1.05) / W, (oy + 0.78) / H, f"({tag}) {label}", fontsize=9, fontweight="bold", va="bottom")
    return ax


def colorbar(fig, x, y, w, h, vmax, W, H, horizontal=True):
    cax = fig.add_axes([x / W, y / H, w / W, h / H])
    sm = mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(-vmax, vmax), cmap=tinted_cmap(vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal" if horizontal else "vertical")
    cb.outline.set_linewidth(1.0); cb.ax.tick_params(labelsize=7, width=1.0)
    return cb


def legend_box(fig, x, y, W, H):
    fig.text(x / W, y / H,
             "y-axis model's advantage over the\nx-axis model [% pts], 95 % interval below\nfilled, outlined, bold: significant difference\nwhite, gray text: no significant difference",
             fontsize=6.6, va="top", fontweight="bold", linespacing=1.35)


def build(df, spec, path, W=6.5, H=7.8, cw=0.52, ch=0.40, top=1.55, left=1.2, exclude=SI_ONLY):
    """spec: list of (key, x_in, ytop_in) in inches (ytop measured from the TOP of the figure)."""
    fig = plt.figure(figsize=(W, H))
    out = []
    for tag, (key, x, ytop) in zip("abcdef", spec):
        prop, gas, label, vmax, *rest = PANELS[key]
        order, adv = cell_data(df, prop, gas, exclude=exclude, sl=rest[0] if rest else "all")
        staircase(fig, x, H - ytop, order, adv, vmax, cw, ch, tag, label, W, H)
        out.append((key, order))
    return fig, out


def main():
    def key_block(H, vmax):
        # key + colour bar in the empty lower-left triangle of panel (a), clear of the row labels
        legend_box(fig, 1.6, H - (Ha_top + 2.05), W, H)
        fig.text(1.65 / W, (H - (Ha_top + 3.05) + 0.30) / H, "advantage [% points]", fontsize=7.5, fontweight="bold")
        colorbar(fig, 1.65, H - (Ha_top + 3.05), 2.0, 0.15, vmax, W, H)
    W, Ha_top = 6.5, 1.35
    df = pd.read_csv(CSV)

    def lower_top(key):
        """top (inches from the figure top) of the second row of panels: below panel (a)
        plus room for the panel label and the rotated column labels"""
        prop, gas, *_ = PANELS[key]
        n = len(cell_data(df, prop, gas, exclude=EXC[key])[0])
        return Ha_top + (n - 1) * 0.40 + 1.15

    # ---- main figure: CO2 solubility (a), CH4 solubility (b)
    EXC = {"co2_sol": SI_ONLY, "co2_y": ()}
    yb = lower_top("co2_sol")
    nb = len(cell_data(df, "solubility_molality", "ch4")[0])
    H = yb + (nb - 1) * 0.40 + 0.25
    fig, out = build(df, [("co2_sol", 1.25, Ha_top), ("ch4_sol", 1.25, yb)], None, W=W, H=H)
    key_block(H, 6.0)
    fig.savefig(FIGS / "fig_paired_main.pdf"); fig.savefig(FIGS / "fig_paired_main.png")
    plt.close(fig)
    print("main:", out)
    # ---- SI: water content CO2 (a), H2 solubility (b), water content CH4 (c)
    # SI figures include ms-eCPA and ms-eCPA+(PR); the main-text figure does not
    yb = lower_top("co2_y")
    nc = len(cell_data(df, "y_h2o", "ch4", exclude=())[0])
    H = yb + (nc - 1) * 0.40 + 0.25
    fig, out = build(df, [("co2_y", 1.25, Ha_top), ("h2_sol", 1.25, yb), ("ch4_y", 4.0, yb)], None,
                     W=W, H=H, exclude=())
    key_block(H, 15.0)
    fig.savefig(FIGS / "fig_paired_si.pdf"); fig.savefig(FIGS / "fig_paired_si.png")
    plt.close(fig)
    print("si:", out)
    # ---- condition slices of CO2 solubility (two figures, two panels each; compact rows)
    Hs, chs = 8.0, 0.33
    for name, keys in (("fig_paired_slices_1", ["sl_storage", "sl_hot"]),
                       ("fig_paired_slices_2", ["sl_high_m", "sl_low_P"])):
        # panel (b) starts below panel (a)'s last row plus room for (b)'s title and its
        # rotated column labels; the figure height follows from both panels' row counts
        na = len(cell_data(df, *PANELS[keys[0]][:2], exclude=(), sl=PANELS[keys[0]][4])[0])
        nb = len(cell_data(df, *PANELS[keys[1]][:2], exclude=(), sl=PANELS[keys[1]][4])[0])
        ya = 1.3
        yb = ya + (na - 1) * chs + 1.55
        Hs = yb + (nb - 1) * chs + 0.35
        fig, out = build(df, [(keys[0], 1.25, ya), (keys[1], 1.25, yb)], None, W=W, H=Hs, ch=chs, exclude=())
        legend_box(fig, 1.3, Hs - 2.82, W, Hs)
        fig.text(1.35 / W, (Hs - 3.72 + 0.20) / Hs, "advantage [% points]", fontsize=7.5, fontweight="bold")
        colorbar(fig, 1.35, Hs - 3.72, 2.0, 0.13, 8.0, W, Hs)
        fig.savefig(FIGS / f"{name}.pdf"); fig.savefig(FIGS / f"{name}.png")
        plt.close(fig)
        print(name, out)


if __name__ == "__main__":
    main()
