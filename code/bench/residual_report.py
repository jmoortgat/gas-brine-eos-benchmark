"""Residual report for the eCPA models on GasBrineBench v1.2: where, by property, salt,
temperature and molality, the deviations sit, and whether refitting removes them.

    python3 bench/residual_report.py          (from code/)
        -> bench/results/residual_v12/residual_report.md and fig_residual_*.pdf/png

Inputs: the final run (final_results/FINAL_v12, GasBrineBench v1.2 a2ed9a7, reliable points
only), through bench/assemble_one.py: published (for the ms-eCPA+ Born(T) entrants, which have
no other parameters, the all-data fit), all-data refit, and leave-laboratories-out held-out.
Deviation conventions are the benchmark's: relative % except phi_osm and psat_ratio (absolute).
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import cv_aggregate as A       # noqa: E402
from bench.core import cv                 # noqa: E402
from bench import assemble_one as A1      # noqa: E402

UR = Path(__file__).resolve().parents[2] / "final_results"
OUT = Path(__file__).resolve().parent / "results" / "residual_v12"
MODELS = {"ecpa_plus_v2_born_f": "ms-eCPA+", "ecpa_plus_pr_born_f": "ms-eCPA+(PR)",
          "ecpa_paperII_f2": "ms-eCPA"}
ION = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
FAMS = [("solubility_molality", "co2", "CO2 solubility [%]"),
        ("solubility_molality", "ch4", "CH4 solubility [%]"),
        ("solubility_molality", "h2", "H2 solubility [%]"),
        ("y_h2o", "co2", "water content, CO2 phase [%]"),
        ("y_h2o", "ch4", "water content, CH4 phase [%]"),
        ("rho", "", "brine density [%]"),
        ("phi_osm", "", "osmotic coefficient [abs]"),
        ("psat_ratio", "", "vapor-pressure ratio [abs]")]
#: rows set aside before any statistic: data issues reported to the data-paper chat
#: (paper/SciData/ISSUES_from_PaperV_2026-10-03.md)
EXCLUDE_SOURCES = {("h2", "KISHIMA(1984)")}
T_BANDS = [0, 323.15, 373.15, 423.15, 473.15, 2000]
T_LAB = ["<323", "323-373", "373-423", "423-473", ">=473"]
M_BANDS = [-1e-9, 1e-9, 1, 3, 6, 100]
M_LAB = ["water", "0-1", "1-3", "3-6", ">=6"]


def _prep(d):
    d = A1.reliable(d).drop_duplicates(["row_id", "property"]).copy()
    d["gas"] = d["gas"].fillna("").replace("-", "")
    for c in ION + ["dev", "T_K", "P_bar", "value", "pred"]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d[ION] = d[ION].fillna(0.0)
    d = d[~d.apply(lambda r: (r["gas"], r["source"]) in EXCLUDE_SOURCES, axis=1)]
    d["salt"] = d[ION].gt(0).apply(
        lambda r: "+".join(c[2:] for c in ION if r[c]) or "water", axis=1)
    d["salt"] = d["salt"].replace({"Na+Cl": "NaCl", "Cl+K": "KCl", "Cl+Ca": "CaCl2",
                                   "Cl+Mg": "MgCl2", "Na+SO4": "Na2SO4", "K+SO4": "K2SO4"})
    d.loc[d.salt.str.count(r"\+") >= 1, "salt"] = "mixed"
    # salt molality: total ion molality / ions per formula unit (2 for 1:1, 3 for 2:1 / 1:2)
    tot = d[ION].sum(axis=1)
    nu = np.where(d[["m_Ca", "m_Mg", "m_SO4"]].sum(axis=1) > 0, 3.0, 2.0)
    d["m_salt"] = tot / nu
    d["Tband"] = pd.cut(d.T_K, T_BANDS, labels=T_LAB, right=False)
    d["mband"] = pd.cut(d.m_salt, M_BANDS, labels=M_LAB)
    return d


def _read(path):
    return _prep(pd.read_csv(path, keep_default_na=False,
                             na_values=["nan", "NaN", ""], low_memory=False))


def _maps():
    return cv.source_group_map(), cv.fold_map()     # the vendored v1.2 data of the bench


def _held(m, gmap, fmap):
    parts, cvc = [], None
    for f in range(10):
        df = A._prep(A1.reliable(pd.read_csv(A1.fold_path(m, f), keep_default_na=False,
                                             low_memory=False)), gmap)
        if cvc is None:
            cg = df.groupby(["cell_fam", "gas"]).group.nunique()
            cvc = {c for c, n in cg.items() if n >= cv.MIN_GROUPS}
        parts.append(df[A.heldout_mask(df, f, fmap, cvc)])
    return _prep(pd.concat(parts))


def _fam(d, p, g):
    return None if d is None else d[(d.property == p) & (d.gas == g)]


def _ok(d):
    return d[d.status == "ok"]


def _stat(x, absolute):
    if not len(x):
        return "--"
    a, s = x.dev.abs().mean(), x.dev.mean()
    return (f"{a:.3f} ({s:+.3f})" if absolute else f"{a:.1f} ({s:+.1f})")


def _table(md, title, d, by, absolute):
    """AAD (mean signed) and n, rows = first key, columns = second key."""
    o = _ok(d)
    if not len(o):
        return
    k1, k2 = by
    rows = [r for r in o[k1].astype(str).unique()]
    cols = [c for c in (T_LAB if k2 == "Tband" else M_LAB) if (o[k2].astype(str) == c).any()]
    md.append(f"\n{title}\n")
    md.append("| " + k1 + " | " + " | ".join(cols) + " | all |")
    md.append("|---" * (len(cols) + 2) + "|")
    for r in sorted(rows, key=lambda r: -len(o[o[k1].astype(str) == r])):
        sub = o[o[k1].astype(str) == r]
        cells = []
        for c in cols:
            x = sub[sub[k2].astype(str) == c]
            cells.append(f"{_stat(x, absolute)} n={len(x)}" if len(x) else "")
        md.append(f"| {r} | " + " | ".join(cells) + f" | {_stat(sub, absolute)} n={len(sub)} |")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    gmap, fmap = _maps()
    md = [f"# Residual report, eCPA models on GasBrineBench v1.2 ({A1.GBB_SHA}), reliable points", "",
          "Final run. ms-eCPA+ and ms-eCPA+(PR) have no parameters other than this run's "
          "all-data fit, so their 'published' column is that fit.",
          "Cells: AAD (mean signed deviation) and the number of converged data points.",
          "Signed deviation is model minus data: positive = the model is too high.",
          "KISHIMA(1984) H2 rows are excluded (data issue, see paper/SciData/ISSUES_from_PaperV_2026-10-03.md).",
          ""]
    data = {}
    for m, lab in MODELS.items():
        pub = _read(A1.pub_path(m))
        ref = _read(A1.refit_path(m))
        data[m] = (pub, ref, _held(m, gmap, fmap))

    # ---- 1. overview: every family, published / refit / held-out
    md += ["## 1. Overview", "",
           "| family | model | N | published | coverage | refit | held-out |",
           "|---|---|---|---|---|---|---|"]
    for p, g, name in FAMS:
        ab = p in ("phi_osm", "psat_ratio")
        for m, lab in MODELS.items():
            pub, ref, held = data[m]
            f = _fam(pub, p, g)
            if not len(_ok(f)):
                continue
            cov = 100 * len(_ok(f)) / len(f)
            md.append(f"| {name} | {lab} | {len(f)} | {_stat(_ok(f), ab)} | {cov:.0f} % | "
                      f"{_stat(_ok(_fam(ref, p, g)), ab) if ref is not None else '--'} | "
                      f"{_stat(_ok(_fam(held, p, g)), ab) if held is not None else '--'} |")

    # ---- 2. by salt x temperature and salt x molality, published, ms-eCPA+ and PR
    for p, g, name in FAMS:
        ab = p in ("phi_osm", "psat_ratio")
        md += ["", f"## {name}"]
        for m in ("ecpa_plus_v2_born_f", "ecpa_plus_pr_born_f"):
            pub, ref, held = data[m]
            f = _fam(pub, p, g)
            if not len(_ok(f)):
                continue
            _table(md, f"**{MODELS[m]}, published: salt x temperature [K]**", f,
                   ("salt", "Tband"), ab)
            _table(md, f"**{MODELS[m]}, published: salt x salt molality [mol/kg]**", f,
                   ("salt", "mband"), ab)
        # what refitting and holding out change, by salt (ms-eCPA+)
        pub, ref, held = data["ecpa_plus_v2_born_f"]
        if ref is not None and len(_ok(_fam(ref, p, g))):
            md.append(f"\n**ms-eCPA+, by salt: published / refit / held-out**\n")
            md.append("| salt | published | refit | held-out |")
            md.append("|---|---|---|---|")
            fp, fr = _ok(_fam(pub, p, g)), _ok(_fam(ref, p, g))
            fh = _ok(_fam(held, p, g)) if held is not None else fr.iloc[0:0]
            for s in fp.salt.value_counts().index:
                md.append(f"| {s} | {_stat(fp[fp.salt == s], ab)} n={len(fp[fp.salt == s])} | "
                          f"{_stat(fr[fr.salt == s], ab)} | {_stat(fh[fh.salt == s], ab)} |")
        # worst sources (ms-eCPA+, published)
        fp = _ok(_fam(pub, p, g))
        if len(fp):
            ws = (fp.groupby("source").agg(n=("dev", "size"), aad=("dev", lambda x: x.abs().mean()),
                                            bias=("dev", "mean"), Tmin=("T_K", "min"),
                                            Tmax=("T_K", "max"), mmax=("m_salt", "max"))
                  .query("n >= 3").sort_values("aad", ascending=False).head(6))
            md.append(f"\n**ms-eCPA+, published: sources with the largest AAD (n >= 3)**\n")
            md.append("| source | n | AAD | mean signed | T [K] | max salt molality |")
            md.append("|---|---|---|---|---|---|")
            for s, r in ws.iterrows():
                fmt = (lambda v: f"{v:.3f}") if ab else (lambda v: f"{v:.1f}")
                md.append(f"| {s} | {int(r.n)} | {fmt(r.aad)} | {fmt(r.bias)} | "
                          f"{r.Tmin:.0f}-{r.Tmax:.0f} | {r.mmax:.2f} |")
    (OUT / "residual_report.md").write_text("\n".join(md) + "\n")
    print("wrote", OUT / "residual_report.md")
    _figures(data)


def _figures(data):
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.size": 14, "axes.labelsize": 16,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
        "font.weight": "bold", "axes.labelweight": "bold", "axes.titleweight": "bold",
        "axes.linewidth": 1.6, "axes.edgecolor": "black",
        "xtick.major.width": 1.6, "ytick.major.width": 1.6,
        "xtick.major.size": 6, "ytick.major.size": 6,
        "xtick.color": "black", "ytick.color": "black",
        "xtick.direction": "in", "ytick.direction": "in",
        "lines.linewidth": 2.2, "lines.markersize": 7,
        "legend.frameon": True, "legend.edgecolor": "black",
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    WONG = ["#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00",
            "#CC79A7"]
    MARK = {"NaCl": "o", "KCl": "s", "CaCl2": "^", "MgCl2": "v", "Na2SO4": "D",
            "mixed": "P", "K2SO4": "X", "water": "*"}
    pub = data["ecpa_plus_v2_born_f"][0]
    for p, ylab, tag in [("phi_osm", r"$\Delta\phi$ (model - data)", "phi"),
                         ("psat_ratio", r"$\Delta (p/p_w)$ (model - data)", "psat"),
                         ("rho", r"$\Delta\rho$ [%]", "rho")]:
        f = _ok(pub[pub.property == p])
        if not len(f):
            continue
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for ax, x, xl in ((axes[0], "m_salt", r"$m$ [mol/kg]"), (axes[1], "T_K", "T [K]")):
            for i, (s, mk) in enumerate(MARK.items()):
                g = f[f.salt == s]
                if len(g):
                    ax.scatter(g[x], g.dev, s=30, marker=mk, facecolors="none",
                               edgecolors=WONG[i % len(WONG)], linewidths=1.4, label=s)
            ax.axhline(0.0, color="black", linewidth=1.6)
            ax.set_xlabel(xl)
        axes[0].set_ylabel(ylab)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.08))
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"fig_residual_{tag}_msecpaplus.{ext}")
        plt.close(fig)
        print("wrote", OUT / f"fig_residual_{tag}_msecpaplus.pdf")


if __name__ == "__main__":
    main()
