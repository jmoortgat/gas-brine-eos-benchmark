"""'Anatomy of an EoS' figure: master residual-Helmholtz pseudo-
equation as column headers; grid below shows which of the benchmarked
models includes each physics term and in which formulation. Colored
cells (tint of the term color) = present; gray dash = absent. Charter
serif style matching fig_taxonomy_serif.
"""
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

mpl.rcParams.update({
    "font.family": "Charter", "savefig.dpi": 300,
    "savefig.bbox": "tight", "pdf.fonttype": 42,
    "mathtext.fontset": "stix",
})

# term columns: (header math, color)
TERMS = [
    (r"$a_{\rm rep+disp}$", "#B05C3B"),      # backbone
    (r"$a_{\rm assoc}$",    "#5F8F6E"),      # self-association
    (r"$a_{\rm cross}$",    "#7A9A3D"),      # gas-water cross-assoc
    (r"$a_{\rm ion\!-\!ion}$", "#4A6D96"),   # electrostatics
    (r"$a_{\rm Born}$",     "#7B5EA7"),      # ion solvation
    (r"$\varepsilon(T,\rho,x)$", "#B8860B"), # permittivity closure
    (r"$k_{ij}$ / mixing",  "#946B54"),      # gas-ion & mixing
]
HEAD_SUB = ["backbone", "water assoc.", "gas–H$_2$O", "electrostatics",
            "ion solvation", "permittivity", "gas–ion"]

ROWS = [
    # gamma-phi models: one spanning note instead of term cells
    ("Duan", "no Helmholtz energy — $\\gamma$–$\\phi$: "
             "Pitzer activity polynomial + gas fugacity correlation"),
    ("Spycher–Pruess", "no Helmholtz energy — $\\gamma$–$\\phi$: "
                       "equilibrium constants + Redlich–Kwong gas + "
                       "salting-out activity coefficients"),
    ("SW-92, SW-C19",
     ["PR + brine $\\alpha(T,m)$", "—", "—", "—", "—", "—",
      "two-sided\n$k_{ij}(T,m)$"]),
    ("e-PR-CPA",
     ["PR", "Wertheim 4C", "CO$_2$ site", "MSA", "Born",
      "$\\varepsilon_w(T,\\rho_w)$\n– salt decrement",
      "$k_{ij}(m)$ per gas"]),
    ("ePC-SAFT",
     ["PC-SAFT", "Wertheim\n(water)", "—", "Debye–Hückel", "—",
      "$\\varepsilon_w(T,p)$", "$k_{ij}$ CO$_2$–ion"]),
    ("eSAFT-VR Mie",
     ["SAFT-VR Mie", "Dufal TPT1", "CO$_2$ site", "Debye–Hückel",
      "Born", "$\\varepsilon(T)$ only",
      "gas–ion disp.\n+ $k_{ij}(T)$"]),
    ("ms-eCPA+",
     ["SRK (CPA)", "Wertheim 4C\n+ hydration eq.",
      "CO$_2$ site\n$S_{13}(T)$", "Debye–Hückel", "Born",
      "$\\varepsilon(T,\\rho,x)$\n+ hydration",
      "HV $\\Delta U$ +\nvan 't Hoff $T$-law"]),
]


def tint(hexcol, f=0.88):
    h = hexcol.lstrip("#")
    r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    return tuple((c + (255 - c) * f) / 255 for c in (r, g, b))


LBL_W = 1.60            # row-label column width
CW = 1.70               # term column width
RH = 0.78               # row height
X0 = LBL_W + 0.15
NROW = len(ROWS)
W = X0 + 7 * CW + 0.1
EQ_Y = NROW * RH + 1.28  # equation baseline
H = EQ_Y + 0.95

fig, ax = plt.subplots(figsize=(W * 0.92, H * 0.92))
ax.set_xlim(0, W)
ax.set_ylim(-1.42, H)
ax.axis("off")

# ---------------- pseudo-equation header (terms above their columns)
ax.text(X0 - 0.22, EQ_Y, r"$\dfrac{A^{\rm res}}{Nk_BT} \;=\;$",
        ha="right", va="center", fontsize=17, color="#26221E")
for j, (term, col) in enumerate(TERMS):
    xc = X0 + (j + 0.5) * CW
    ax.text(xc, EQ_Y, term, ha="center", va="center", fontsize=15.5,
            color=col, fontweight="bold")
    ax.text(xc, EQ_Y - 0.52, HEAD_SUB[j], ha="center", va="center",
            fontsize=10, color=col, style="italic")
    if 0 < j < 5:
        ax.text(X0 + j * CW, EQ_Y, "+", ha="center", va="center",
                fontsize=15, color="#26221E")
# separators before the two constitutive columns
ax.text(X0 + 5 * CW, EQ_Y, r"$|$", ha="center", va="center",
        fontsize=17, color="#999")
ax.text(X0 + 6 * CW, EQ_Y, r"$|$", ha="center", va="center",
        fontsize=17, color="#999")

# ---------------------------------------------------------- grid rows
for i, (name, cells) in enumerate(ROWS):
    y0 = (NROW - 1 - i) * RH
    ax.text(LBL_W, y0 + RH / 2, name, ha="right", va="center",
            fontsize=12.5, color="#26221E",
            fontweight="bold" if "ms-eCPA" in name else "normal")
    if isinstance(cells, str):              # gamma-phi note
        ax.add_patch(FancyBboxPatch(
            (X0 + 0.06, y0 + 0.07), 7 * CW - 0.12, RH - 0.14,
            boxstyle="round,pad=0.015,rounding_size=0.09",
            facecolor="#F1EDE7", edgecolor="#B9B0A3",
            linewidth=1.1, linestyle=(0, (3, 2))))
        ax.text(X0 + 3.5 * CW, y0 + RH / 2, cells,
                ha="center", va="center", fontsize=11.5,
                style="italic", color="#5B544B")
        continue
    for j, cell in enumerate(cells):
        xc0 = X0 + j * CW
        present = cell != "—"
        fc = tint(TERMS[j][1]) if present else "#F4F2EF"
        ec = TERMS[j][1] if present else "#CFC9C0"
        ax.add_patch(FancyBboxPatch(
            (xc0 + 0.06, y0 + 0.07), CW - 0.12, RH - 0.14,
            boxstyle="round,pad=0.015,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.2))
        ax.text(xc0 + CW / 2, y0 + RH / 2, cell, ha="center",
                va="center", fontsize=10.0,
                color="#26221E" if present else "#A39C91")

# ------------------------------------------------------------ footnote
for yy, txt in (
        (-0.42, "Duan = Duan–Sun (CO$_2$) and Duan–Mao (CH$_4$). "
                "SW-L22 (scored in the SI) has the same terms as SW-92 and SW-C19."),
        (-0.80, "ms-eCPA (SI) has no explicit hydration and no van 't Hoff $T$-law; "
                "ms-eCPA+(PR) (SI) uses a Peng–Robinson cubic term."),
        (-1.18, "$\\varepsilon$ and $k_{ij}$/mixing enter the terms "
                "above; they are not additional terms.")):
    ax.text(X0, yy, txt, ha="left", va="center", fontsize=10,
            style="italic", color="#6B655E")

# PAPERV_OUT: write into another manuscript folder, as the other figure scripts do
FIGS = (Path(os.environ["PAPERV_OUT"]) / "figures" if os.environ.get("PAPERV_OUT")
        else Path(__file__).resolve().parents[1])
out = str(FIGS / "fig_anatomy")
fig.savefig(out + ".pdf")
fig.savefig(out + ".png")
print("written")
