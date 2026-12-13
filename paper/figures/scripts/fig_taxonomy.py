"""Nested-capability (Euler) diagram of the three model classes.

Class capability sets are nested (A superset of B superset of C), so the
honest 'Venn' is an onion: each ring lists the capabilities it ADDS and
the benchmarked models that live there. Cost-per-point gradient runs
along the nesting. Conventions: bold text, Wong palette, thick black
frame, no title, vector output.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update({
    "font.size": 14, "axes.labelsize": 16,
    "font.weight": "bold", "axes.labelweight": "bold",
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})

WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73",
        "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]

FIG_W, FIG_H = 10.6, 6.4
fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
ax.set_xlim(0, 10.6)
ax.set_ylim(0, 6.4)
ax.axis("off")

# ---------------------------------------------------------------- rings
# bottom-aligned nesting: inner box C at bottom, B wraps it, A wraps B.
# Each ring keeps an exposed band on top for its own content.


def ring(x0, y0, w, h, face, edge, lw, ls="-"):
    p = FancyBboxPatch((x0, y0), w, h,
                       boxstyle="round,pad=0.02,rounding_size=0.22",
                       linewidth=lw, edgecolor=edge, facecolor=face,
                       linestyle=ls, zorder=1)
    ax.add_patch(p)


# Class A (outer)
ring(0.25, 0.25, 10.1, 5.75, "#E8F1F8", WONG[5], 2.6)
# Class B (middle)
ring(0.85, 0.85, 8.9, 3.3, "#FDF3E3", WONG[1], 2.4, "--")
# Class C (inner)
ring(1.45, 1.45, 7.7, 1.35, "#EDEDED", WONG[0], 2.2, ":")


def head(x, y, txt, color):
    ax.text(x, y, txt, fontsize=17, fontweight="bold",
            color=color, ha="left", va="top", zorder=5)


def cap(x, y, txt):
    ax.text(x, y, txt, fontsize=12.5, fontweight="bold",
            color="0.15", ha="left", va="top", zorder=5)


def models(x, y, txt, color):
    ax.text(x, y, txt, fontsize=13, fontweight="bold", style="italic",
            color=color, ha="right", va="top", zorder=5)


# ------------------------------------------------------------- Class C
head(1.75, 2.66, "CLASS C", WONG[0])
cap(1.75, 2.22, r"gas solubility in brine (fitted $T$–$P$–$m$ window)")
models(8.95, 2.66, "Duan–Sun (CO$_2$)  •  Duan–Mao (CH$_4$)", "0.1")

# ------------------------------------------------------------- Class B
head(1.15, 4.00, "CLASS B  adds:", "#B37700")
cap(1.15, 3.56,
    "two-phase flash   •   water content ($y_{\\rm H_2O}$)\n"
    "fugacity derivatives   •   liquid density (untranslated$^{\\ast}$)")
models(9.55, 4.00,
       "SW-92  •  SW-C19\nSW-L22 (×2)",
       "#B37700")

# ------------------------------------------------------------- Class A
head(0.55, 5.90, "CLASS A  adds:", WONG[5])
cap(0.55, 5.46,
    "ions as species  →  multi-salt & mixed brines\n"
    "water activity: $\\phi_{\\rm osm}$, $\\Delta p_{\\rm sat}$"
    "   •   validated density   •   caloric$^{\\dagger}$")
models(10.15, 5.90,
       "e-PR-CPA  •  ePC-SAFT\neSAFT-VR Mie  •  "
       "ms-eCPA(+)", WONG[5])

# --------------------------------------------------------- cost gradient
# vertical arrow left of the rings
ax.annotate("", xy=(0.0, 6.1), xytext=(0.0, 0.4),
            arrowprops=dict(arrowstyle="-|>", lw=2.4, color="0.2"))
for y, t in ((0.85, "~10 µs"), (3.0, "~0.1 ms"), (5.45, "20 ms – 10 s")):
    ax.text(-0.16, y, t, fontsize=11.5, fontweight="bold", color="0.25",
            rotation=90, ha="center", va="center")
ax.text(-0.52, 3.2, "cost per equilibrium point", fontsize=12,
        fontweight="bold", color="0.25", rotation=90,
        ha="center", va="center")

# ------------------------------------------------------------ footnotes
ax.text(0.3, 0.02,
        r"$^{\ast}$ not validated by the original authors"
        r"      $^{\dagger}$ ms-eCPA(+) only",
        fontsize=10.5, fontweight="bold", color="0.35",
        ha="left", va="bottom")

ax.set_xlim(-0.75, 10.6)
fig.savefig(__file__.replace("scripts/fig_taxonomy.py",
                             "fig_taxonomy.pdf"))
fig.savefig(__file__.replace("scripts/fig_taxonomy.py",
                             "fig_taxonomy.png"))
print("written")
