"""Styled variants of the nested-ellipse taxonomy figure.

Fixes over fig_taxonomy_ellipse v3 (user critique): generous padding
(no text touching borders), cost tick-labels rotated along the axis
well clear of the ellipses, selective bolding (heads only), muted
palette, outer ellipse SOLID with dashed/dotted inner rings.
Two styles: 'avenir' (refined sans) and 'serif' (Charter).
"""
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

STYLES = {
    "avenir": dict(
        family="Avenir Next", head_w="demibold", body_w="medium",
        fills=("#F9F1E9", "#EDF3EC", "#E6EDF5"),
        edges=("#C26E4B", "#6D9B7B", "#56789E"),
        heads=("#A34F2C", "#4C7A5A", "#3D5F86"),
        txt="#2E2A26", axis="#4A4540"),
    "serif": dict(
        family="Charter", head_w="bold", body_w="regular",
        fills=("#F7EFE7", "#EBF1EA", "#E7EDF4"),
        edges=("#B05C3B", "#5F8F6E", "#4A6D96"),
        heads=("#96431F", "#3F7050", "#33547E"),
        txt="#26221E", axis="#45403A"),
}

CONTENT = dict(
    A_head="CLASS A +",
    A_lines=["ions as species  ·  multi-salt brines where parameterized",
             "osmotic coefficient  ·  caloric$^{\\dagger}$"],
    A_models="e-PR-CPA · ePC-SAFT · eSAFT-VR Mie · ms-eCPA+",
    B_head="CLASS B +",
    B_lines=["flash  ·  fugacity derivatives",
             "density$^{\\ast}$  ·  $p^{\\rm sat}$ ratio (NaCl)"],
    B_models="SW-92 · SW-C19",
    C_head="CLASS C",
    C_lines=["gas solubility  ·  $y_{\\rm H_2O}$"],
    C_models=["Duan–Sun (CO$_2$)", "Duan–Mao (CH$_4$)", "Spycher–Pruess (CO$_2$)"],
    foot="$^{\\ast}$ not validated by the authors of SW-92, SW-C19 and e-PR-CPA        "
         "$^{\\dagger}$ ms-eCPA+ only",
)


def build(style_name, st):
    mpl.rcParams.update({
        "font.family": st["family"], "savefig.dpi": 300,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
        "mathtext.fontset": "stixsans" if style_name == "avenir"
        else "stix",
    })
    fig, ax = plt.subplots(figsize=(11.6, 6.8))
    ax.set_xlim(-1.75, 14.25)
    ax.set_ylim(-0.65, 8.35)
    ax.axis("off")

    def ell(cx, cy, w, h, i, ls, lw):
        ax.add_patch(Ellipse((cx, cy), w, h, facecolor=st["fills"][i],
                             edgecolor=st["edges"][i], linestyle=ls,
                             linewidth=lw, zorder=1))

    # outer SOLID, middle dashed, inner dotted
    ell(7.3, 4.05, 13.4, 8.0, 0, "-", 2.8)
    ell(7.1, 3.35, 10.4, 4.6, 1, (0, (7, 4)), 2.6)
    ell(4.30, 3.35, 4.3, 3.1, 2, (0, (2, 2.4)), 2.6)

    def t(x, y, s, size, color, weight, style="normal"):
        ax.text(x, y, s, ha="center", va="center", fontsize=size,
                color=color, fontweight=weight, style=style, zorder=5)

    C = CONTENT
    # Class A band
    t(7.3, 7.42, C["A_head"], 17.5, st["heads"][0], st["head_w"])
    t(7.3, 6.92, C["A_lines"][0], 12.5, st["txt"], st["body_w"])
    t(7.3, 6.47, C["A_lines"][1], 12.5, st["txt"], st["body_w"])
    t(7.3, 5.99, C["A_models"], 12.5, st["heads"][0], st["body_w"],
      "italic")
    # Class B lobe
    t(9.55, 4.48, C["B_head"], 17.5, st["heads"][1], st["head_w"])
    t(9.55, 3.99, C["B_lines"][0], 12, st["txt"], st["body_w"])
    t(9.55, 3.56, C["B_lines"][1], 12, st["txt"], st["body_w"])
    t(9.55, 3.10, C["B_models"], 12, st["heads"][1], st["body_w"],
      "italic")
    # Class C
    t(4.30, 4.45, C["C_head"], 17.5, st["heads"][2], st["head_w"])
    t(4.30, 3.97, C["C_lines"][0], 12, st["txt"], st["body_w"])
    for k, name in enumerate(C["C_models"]):
        t(4.30, 3.50 - 0.42 * k, name, 12, st["heads"][2], st["body_w"],
          "italic")
    # cost axis: arrow + rotated tick labels, well clear of ellipses
    ax.annotate("", xy=(-1.05, 7.8), xytext=(-1.05, 0.35),
                arrowprops=dict(arrowstyle="-|>", lw=2.2,
                                color=st["axis"]))
    ax.text(-1.45, 4.05, "cost per calculation", rotation=90,
            ha="center", va="center", fontsize=13, color=st["axis"],
            fontweight=st["head_w"])
    for y, lab in ((1.15, "5–22 µs"), (4.05, "~0.1 ms"),
                   (6.95, "1–82 ms")):
        ax.text(-0.72, y, lab, rotation=90, ha="center", va="center",
                fontsize=11.5, color=st["axis"],
                fontweight=st["body_w"])
    # footnote
    t(7.3, -0.5, C["foot"], 11, "#6B655E", st["body_w"])

    # PAPERV_OUT: write into another manuscript folder, as the other figure scripts do
    figs = (Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT")
            else Path(__file__).resolve().parents[1])
    out = str(figs / f"fig_taxonomy_{style_name}")
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png")
    plt.close(fig)
    print("written", style_name)


for name, st in STYLES.items():
    build(name, st)
