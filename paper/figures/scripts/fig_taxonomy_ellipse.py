"""Nested-ellipse Euler taxonomy figure (composition after the Gemini
draft the user liked): C offset left inside B, B's text in its free
right lobe, A's text in the top band, single cost arrow at left.
Vector, bold, Wong palette, grayscale-safe border styles.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

mpl.rcParams.update({
    "font.size": 13, "font.weight": "bold",
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "mathtext.default": "bf",
})

fig, ax = plt.subplots(figsize=(11.2, 6.6))
ax.set_xlim(-1.1, 14.0)
ax.set_ylim(-0.55, 8.25)
ax.axis("off")
ax.set_aspect("auto")


def ell(cx, cy, w, h, face, edge, ls, lw):
    e = Ellipse((cx, cy), w, h, facecolor=face, edgecolor=edge,
                linestyle=ls, linewidth=lw, zorder=1)
    ax.add_patch(e)


# outer A / middle B / inner C
ell(7.2, 4.10, 13.2, 7.9, "#FBEADB", "#D55E00", (0, (6, 2, 1, 2)), 3.0)
ell(7.0, 3.45, 10.6, 4.7, "#E6F2E3", "#009E73", (0, (6, 3)), 3.0)
ell(4.35, 3.45, 4.5, 3.3, "#D7E6F4", "#0072B2", "-", 3.2)

TXT = "0.12"


def line(x, y, s, size=13, color=TXT, style="normal", weight="bold"):
    ax.text(x, y, s, ha="center", va="center", fontsize=size,
            color=color, style=style, fontweight=weight, zorder=5)


# ---- Class A (top band of outer ellipse)
line(7.2, 7.52, "CLASS A +", 16, "#B34B00")
line(7.2, 7.04, "ions as species  →  multi-salt brines", 12.5)
line(7.2, 6.58, r"water activity ($\phi_{\rm osm}$, "
                r"$\Delta p_{\rm sat}$) $\cdot$ validated density"
                r" $\cdot$ caloric$^{\dagger}$", 12.5)
line(7.2, 6.10, "e-PR-CPA · ePC-SAFT · eSAFT-VR Mie · "
                "ms-eCPA(+)", 12.5, "#B34B00", "italic")

# ---- Class B (free right lobe of middle ellipse)
line(9.45, 4.55, "CLASS B +", 16, "#00734F")
line(9.45, 4.07, r"flash $\cdot$ $y_{\rm H_2O}$ $\cdot$"
                 r" fugacity derivatives", 12)
line(9.45, 3.63, r"density$^{\ast}$", 12)
line(9.45, 3.17, "Søreide–Whitson · m-SW · "
                 "Liu 2022", 12, "#00734F", "italic")

# ---- Class C (inner ellipse)
line(4.35, 4.30, "CLASS C", 16, "#0B4E8A")
line(4.35, 3.82, "gas solubility only", 12)
line(4.35, 3.37, "Duan–Sun (CO$_2$)", 12, "#0B4E8A", "italic")
line(4.35, 2.95, "Duan–Mao (CH$_4$)", 12, "#0B4E8A", "italic")

# ---- cost arrow (single) with three tick labels
ax.annotate("", xy=(-0.55, 7.7), xytext=(-0.55, 0.6),
            arrowprops=dict(arrowstyle="-|>", lw=2.6, color="0.15"))
ax.text(-0.95, 4.15, "cost per calculation", rotation=90,
        ha="center", va="center", fontsize=13.5, fontweight="bold",
        color="0.15")
for y, t in ((1.35, "~10 µs"), (3.95, "~0.1 ms"),
             (6.60, "20 ms–10 s")):
    ax.text(-0.05, y, t, ha="left", va="center", fontsize=12.5,
            fontweight="bold", color="0.15")

# ---- footnote
ax.text(7.2, -0.42,
        r"$^{\ast}$ not validated by original authors"
        "        "
        r"$^{\dagger}$ ms-eCPA(+) only",
        ha="center", va="center", fontsize=11.5, fontweight="bold",
        color="0.3")

out = __file__.replace("scripts/fig_taxonomy_ellipse.py",
                       "fig_taxonomy_ellipse")
fig.savefig(out + ".pdf")
fig.savefig(out + ".png")
print("written")
