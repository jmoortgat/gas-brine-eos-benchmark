"""Shared figure style for the benchmark paper.

Conventions (repo-wide, journal figures rendered small):
- no figure titles; all in-figure text bold; fonts large; black thick
  frames; curves thicker than default; dpi=300 / vector output
- colorblind-safe Wong palette PAIRED with line styles (never color
  alone); open symbols = experimental data, lines = model predictions
"""
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

mpl.rcParams.update({
    "font.size": 14, "axes.labelsize": 16,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
    "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.6, "axes.edgecolor": "black",
    "xtick.major.width": 1.6, "ytick.major.width": 1.6,
    "xtick.major.size": 6, "ytick.major.size": 6,
    "xtick.color": "black", "ytick.color": "black",
    "xtick.direction": "in", "ytick.direction": "in",
    "lines.linewidth": 2.2, "lines.markersize": 7,
    "legend.frameon": True, "legend.edgecolor": "black",
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "mathtext.default": "bf",
})

# Wong (2011) 8-color palette + matched line-style cycler
WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73",
        "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1, 1, 1))]

#: one fixed (color, linestyle) identity per model across ALL figures
#: (yellow #F0E442 skipped for curves: too light on white)
#: Black is reserved for our own two entrants, so that a figure
#: carrying all ten is readable: ms-eCPA+ solid, ms-eCPA dashed. Duan
#: therefore moved from black to dark gray (it used to collide with
#: ms-eCPA+ exactly). The two Liu-2022 readings share a color, because
#: they are the same equations with different coefficients, and are
#: separated by line style.
MODEL_STYLE = {
    "duan":         dict(color="#555555", ls=(0, (6, 2)),
                         label="Duan–Sun/Mao"),
    # Spycher-Pruess: wine from Tol's colorblind-safe set (every usable
    # Wong color is taken), long-dash/dot so it separates in grayscale
    "spycher_pruess": dict(color="#882255", ls=(0, (5, 1.5, 1, 1.5)),
                           label="Spycher–Pruess"),
    "sw_original":  dict(color="#E69F00", ls="--", label="SW-92"),
    "sw_msw":       dict(color="#CC79A7", ls=(0, (3, 1, 1, 1, 1, 1)),
                         label="SW-C19"),
    "sw_liu2022":   dict(color="#56B4E9", ls="-.", label="SW-L22"),
    "sw_liu2022_ascomputed":
                    dict(color="#56B4E9", ls=(0, (1, 1)),
                         label="SW-L22 (comp.)"),
    "e_pr_cpa":     dict(color="#009E73", ls=":", label="e-PR-CPA"),
    "epcsaft":      dict(color="#0072B2", ls="--", label="ePC-SAFT"),
    "esaft_vr_mie": dict(color="#D55E00", ls="-.",
                         label="eSAFT-VR Mie"),
    "ecpa_paperII": dict(color="#000000", ls=(0, (4, 1.5)),
                         label="ms-eCPA"),
    # ecpa_plus_v2 is the hydration-extended parameterization, which the
    # paper calls ms-eCPA+ -- "multi-salt eCPA" was ambiguous between
    # it and the ms-eCPA entrant of Papers II/III
    "ecpa_plus_v2":    dict(color="#000000", ls="-",
                         label="ms-eCPA+"),
    # ms-eCPA+(PR): same model with the Peng-Robinson cubic term; black
    # like its SRK twin (our own entrants are black), dash-dot so the
    # pair separates in grayscale and from ms-eCPA's dashes
    "ecpa_plus_pr":    dict(color="#000000", ls=(0, (6, 1.5, 1.5, 1.5)),
                         label="ms-eCPA+(PR)"),
}

#: open-symbol cycle for experimental sources (data = open symbols)
#: one marker per model, shared by every figure that marks model curves
MODEL_MARKERS = {"ecpa_plus_v2": "v", "e_pr_cpa": "s", "epcsaft": "D", "esaft_vr_mie": "^",
                 "sw_msw": "o", "sw_original": "X", "spycher_pruess": "P", "duan": "<"}
DATA_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]


def data_kw(i):
    """Open-symbol kwargs for the i-th experimental source."""
    return dict(marker=DATA_MARKERS[i % len(DATA_MARKERS)],
                mfc="none", mec="black", mew=1.6, ls="none",
                ms=7, zorder=5)


def trim_edge_ticks(ax, axis="both", frac=0.035):
    """Drop major ticks sitting within `frac` of an axis limit.

    A tick label centered on the frame is cut in half by it. This
    happens whenever a panel's limits are stretched to reserve space
    (for a legend, say) and the stretch lands just past a decade. The
    tick is removed rather than the limit moved, so the reserved space
    keeps the size it was chosen to have.
    """
    for name in (("x", "y") if axis == "both" else (axis,)):
        a = ax.xaxis if name == "x" else ax.yaxis
        lo, hi = ax.get_xlim() if name == "x" else ax.get_ylim()
        is_log = (ax.get_xscale() if name == "x"
                  else ax.get_yscale()) == "log"
        import math
        f = (lambda v: math.log10(v)) if is_log else (lambda v: v)
        lo_t, hi_t, = f(lo), f(hi)
        span = hi_t - lo_t
        a.set_ticks([t for t in a.get_majorticklocs()
                     if (not is_log or t > 0)
                     and lo_t + frac * span <= f(t) <= hi_t - frac * span])


def legend_fit(ax, handles, labels, sizes=(9.5, 9, 8.5, 8, 7.5, 7),
               max_height=0.20, **kw):
    """Draw a legend inside `ax`, shrinking its font until it fits.

    Matplotlib places a legend at the requested `loc` whether or not it
    is wider than the axes; an over-wide one-row legend overhangs both
    spines and lands on the corner tick labels. Try decreasing font
    sizes and keep the first that fits within the axes box (and within
    `max_height` of its height, so it cannot swallow the panel).
    """
    fig = ax.figure
    leg = None
    for fs in sizes:
        if leg is not None:
            leg.remove()
        leg = ax.legend(handles, labels, fontsize=fs, **kw)
        fig.canvas.draw()
        bb = leg.get_window_extent(fig.canvas.get_renderer())
        if (bb.width <= ax.bbox.width
                and bb.height <= max_height * ax.bbox.height):
            break
    return leg


def save(fig, path_pdf):
    """Save PDF (paper) + PNG preview (inspection) side by side."""
    fig.savefig(path_pdf)
    fig.savefig(str(path_pdf).replace(".pdf", ".png"), dpi=150)
    print("wrote", path_pdf)
