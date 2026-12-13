"""Generate the paper's LaTeX tables from the assembled results.

Inputs (bench/results/): comparison_one.csv and comparison_one_common.csv (bench/assemble_one.py,
the final run on GasBrineBench v1.2), cost_sweep_summary.csv; score files of the final run.
Outputs (paper/tables/): tab_capabilities.tex, tab_published.tex,
tab_refit.tex, tab_common.tex, tab_properties.tex, tab_transfer.tex,
tab_cost.tex, and the SI stub content paper/SI_tables.tex.

Design rules: booktabs, no vertical rules; numbers on each family's
native basis (rel% except phi_osm/psat_ratio absolute); dagger = the
capability exists but was released from a policy guard for scoring
(density of the salted cubic and e-PR-CPA: available but not
author-validated); published-only entrants marked. Regenerate with:

    PYTHONPATH=. python3 bench/make_paper_tables.py

**Coverage travels with every accuracy number.** A bare AAD
systematically flatters the models that answer fewest points: a mean
taken over the 70 % of conditions where a model converges is not the
same quantity as a mean over the whole family, and printed side by
side without a coverage indicator the two are read as comparable.
Every accuracy cell produced here therefore carries a parenthetical
integer percentage,

    coverage = 100 * (rows scored ok) / (rows of that family in the
               database),

so the denominator is identical for every entrant and the numbers ARE
comparable as coverages. The shortfall has two causes, which the
percentage deliberately merges because both make the AAD partial in
the same way: rows the model declines (no parameterization for the
species, or a validity guard) and rows on which the equilibrium
calculation did not converge. Coverage below :data:`COV_FLAG` is set
in bold; Table 1 (capabilities) and the released per-row score files
separate declines from failures.

:func:`cell` is the single formatter for those cells -- route every
accuracy number through it rather than :func:`fmt`, so the columns
cannot drift back to bare AADs.

**Coverage is necessary but not sufficient.** Printing the coverage
next to the AAD warns the reader that two numbers are not comparable;
it does not give them the comparable pair. :func:`tab_common` does --
every entrant's AAD on the per-family intersection of the rows all
entrants return. It is the only table here whose numbers may be
compared down a column without further qualification, and it is
deliberately the ONLY one exempt from the coverage parenthetical,
because its coverage is 100 % of the subset by construction.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.core.scoring import RESULTS_DIR  # noqa: E402

import os
#: PAPERV_OUT: write into another manuscript folder (the revision); default paper/
PAPER = Path(os.environ.get("PAPERV_OUT") or Path(__file__).resolve().parents[2] / "paper")
#: every table comes from the final run on GasBrineBench v1.2 (bench/assemble_one.py ->
#: results/comparison_one.csv, reliable points only) and is written to paper/tables/
SET = "one"
TABLES = PAPER / "tables"

LABEL = {
    "duan": r"Duan--Sun/Mao",
    "spycher_pruess": r"Spycher--Pruess",
    "sw_original": r"SW-92",
    "sw_msw": r"SW-C19",
    "sw_liu2022": r"SW-L22 (as published)",
    "sw_liu2022_ascomputed": r"SW-L22 (recovered)",
    "e_pr_cpa": r"e-PR-CPA",
    "epcsaft": r"ePC-SAFT",
    "esaft_vr_mie": r"eSAFT-VR Mie",
    "ecpa_paperII": r"ms-eCPA",
    "ecpa_plus_v2": r"ms-eCPA+",
    "ecpa_plus_pr": r"ms-eCPA+(PR)",
}
#: main-text entrants (author decision 2026-10-05): Spycher-Pruess joins; ms-eCPA and
#: ms-eCPA+(PR) are in the SI
ORDER = ["duan", "spycher_pruess", "sw_original", "sw_msw", "e_pr_cpa", "epcsaft",
         "esaft_vr_mie", "ecpa_plus_v2"]
#: every entrant, for the SI tables
ORDER_ALL = ORDER[:-1] + ["ecpa_paperII"] + ORDER[-1:] + ["ecpa_plus_pr"]
#: the main-text re-optimization round (uD2 since 2026-10-01) and the
#: sigma-floored round kept for the SI sensitivity check
RD = "rD"
RSIG = "r2"
CLASS = {"duan": "C", "spycher_pruess": "C", "sw_original": "B", "sw_msw": "B",
         "sw_liu2022": "B", "sw_liu2022_ascomputed": "B",
         "e_pr_cpa": "A", "epcsaft": "A", "esaft_vr_mie": "A",
         "ecpa_paperII": "A", "ecpa_plus_v2": "A", "ecpa_plus_pr": "A"}
IONS = {"duan": "6-ion (Pitzer)", "spycher_pruess": r"chlorides (Pitzer)", "sw_original": "salinity scalar",
        "sw_msw": "salinity scalar", "sw_liu2022": "salinity scalar",
        "sw_liu2022_ascomputed": "salinity scalar",
        "e_pr_cpa": r"\ce{Na+}/\ce{Cl-}",
        "epcsaft": r"5 ions (no \ce{SO4^2-})",
        "esaft_vr_mie": "6-ion", "ecpa_paperII": "6-ion",
        "ecpa_plus_v2": "6-ion", "ecpa_plus_pr": "6-ion"}
#: density (and for e_pr_cpa also parts of phi/psat coverage) sits
#: behind a policy guard because the capability was never
#: author-validated; scored guard-released in rho_capability/
GUARDED_RHO = {"sw_original", "sw_msw", "sw_liu2022",
               "sw_liu2022_ascomputed", "e_pr_cpa"}


#: coverage (%) at or above which a cell is NOT flagged in bold.  90 %
#: is the point below which the omitted rows can move a family AAD by
#: more than the differences the paper discusses.
COV_FLAG = 90


def fmt(x, nd=1):
    """Bare number.  For ACCURACY numbers use :func:`cell` instead --
    an AAD printed without its coverage is the defect this module
    exists to prevent (see the module docstring)."""
    if x is None or x != x:
        return "--"
    return f"{x:.{nd}f}"


def cov(n_ok, n_rows):
    """Coverage [%] = scored rows / the family's database rows."""
    if (n_ok is None or n_ok != n_ok or n_rows is None
            or n_rows != n_rows or n_rows <= 0):
        return float("nan")
    return 100.0 * float(n_ok) / float(n_rows)


def cell(x, c, nd=1, mark="", n_fail=None):
    """One accuracy cell: ``AAD<mark><failures> (coverage)``.

    ``mark`` is any marker that belongs to the value itself (the
    guard-released dagger).  The coverage is bold below
    :data:`COV_FLAG`, which is what makes a partial-coverage number
    impossible to read as a full-coverage one.

    ``n_fail`` (when nonzero) adds the superscript ``nf``: rows the
    model accepted and then failed to converge on.  Coverage alone
    does not separate those from rows the model declines by
    construction, and they are the more alarming of the two -- the
    SW Liu-2022 water-content AAD is a mean over the 66 % of the
    family that still converges once a clamp fixed-point bug is
    fixed, which a bare AAD would report as an improvement.
    """
    if x is None or x != x:
        return "--"
    # Markers are merged into ONE superscript group rather than
    # concatenated: two adjacent $^{}$ groups set as "7.1*60f", which
    # reads as a single token and hides that two different things are
    # being flagged.
    sups, tail = [], ""
    if mark:
        if mark.startswith("$^{") and mark.endswith("}$"):
            sups.append(mark[3:-2])
        else:
            tail = mark
    if n_fail is not None and n_fail == n_fail and int(n_fail) > 0:
        sups.append(f"{int(n_fail)}f")
    s = f"{x:.{nd}f}{tail}"
    if sups:
        s += "$^{" + ",".join(sups) + "}$"
    if c != c:
        return s
    ci = int(round(c))
    ctxt = str(ci) if ci >= COV_FLAG else rf"\textbf{{{ci}}}"
    return f"{s}~({ctxt})"


def note(ncols, *texts):
    """Formerly one in-table ``\\multicolumn`` note row per string.  Since 2026-10-07 the
    conventions are stated in the SI captions instead: a long note row set the width of the
    whole table and left most columns empty.  Kept as a no-op so callers need not change."""
    return []


def get(cmp2, model, prop, gas, col):
    r = cmp2[(cmp2["model"] == model) & (cmp2["property"] == prop)
             & (cmp2["gas"] == gas)]
    if not len(r) or col not in r:
        return float("nan")
    return r[col].iloc[0]


def acc(cmp2, model, prop, gas, tag="pub", nd=1, mark="",
        n_rows=None):
    """Accuracy cell for one (model, property, gas) and one column of
    the comparison table (``pub`` / ``r1`` / ``r2``)."""
    v = get(cmp2, model, prop, gas, f"aad_{tag}")
    n_ok = get(cmp2, model, prop, gas, f"n_ok_{tag}")
    n_fail = get(cmp2, model, prop, gas, f"n_failed_{tag}")
    if n_rows is None:
        n_rows = get(cmp2, model, prop, gas, "n_rows")
    return cell(v, cov(n_ok, n_rows), nd, mark, n_fail)


def write(name, lines):
    TABLES.mkdir(exist_ok=True)
    (TABLES / name).write_text("\n".join(lines) + "\n")
    print("wrote", TABLES / name)


# ------------------------------------------------------------- tables
def tab_capabilities(cmp2):
    """What each model predicts, portrait: the gas list wraps in a fixed-width column and the
    ms-eCPA+ remark on how its extra gases are parameterized is a table footnote (a)."""
    props = [("solubility_molality", "co2", r"$m_{\rm CO_2}$"),
             ("solubility_molality", "ch4", r"$m_{\rm CH_4}$"),
             ("y_h2o", "co2", r"$y_{\rm H_2O}$"),
             ("rho", "-", r"$\rho$"),
             ("phi_osm", "-", r"$\phi$"),
             ("psat_ratio", "-", r"$p^{\rm sat}$")]
    gases = {"duan": r"\ce{CO2}, \ce{CH4}", "spycher_pruess": r"\ce{CO2}",
             # S&W 1992 eq. (12) is generic in the hydrocarbon's acentric factor, so C2H6 and
             # C3H8 are part of the 1992 parameterization
             "sw_original": r"\ce{CO2}, \ce{CH4}, \ce{N2}, \ce{C2H6}, \ce{C3H8}",
             "sw_msw": r"\ce{CO2}", "sw_liu2022": r"\ce{CO2}",
             "e_pr_cpa": r"\ce{CO2}, \ce{CH4}, \ce{H2}, \ce{O2}",
             "epcsaft": r"\ce{CO2}", "esaft_vr_mie": r"\ce{CO2}, \ce{CH4}",
             "ecpa_plus_v2": r"\ce{CO2}, \ce{CH4}, \ce{N2}, \ce{H2}, \ce{O2}, \ce{C2H6}, "
                             r"\ce{C3H8}$^{a}$"}
    ions = {"duan": "6 ions (Pitzer)", "spycher_pruess": "chlorides (Pitzer)",
            "sw_original": r"salinity (\ce{NaCl})", "sw_msw": r"salinity (\ce{NaCl})", "e_pr_cpa": r"\ce{NaCl}",
            "epcsaft": r"5 ions (no \ce{SO4^2-})", "esaft_vr_mie": "6 ions",
            "ecpa_plus_v2": "6 ions"}
    lines = [r"\begin{tabular}{lc>{\raggedright\arraybackslash}p{2.1cm}>{\raggedright\arraybackslash}p{3.2cm}"
             + "c" * len(props) + "}",
             r"\toprule",
             r"model & class & ions & gases & " + " & ".join(p[2] for p in props) + r" \\",
             r"\midrule"]
    for m in ORDER:
        cells = []
        for prop, gas, _ in props:
            n_ok = get(cmp2, m, prop, gas, "n_ok_pub")
            if prop == "rho" and m in GUARDED_RHO:
                cells.append(r"$(\bullet)$")
            elif n_ok == n_ok and n_ok > 0:
                cells.append(r"$\bullet$")
            else:
                cells.append("--")
        lines.append(f"{LABEL[m]} & {CLASS[m]} & {ions[m]} & {gases[m]} & "
                     + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_capabilities.tex", lines)


def tab_published(cmp2, rho_cap):
    """Published-parameter scores of the gas properties.  The brine properties (density,
    osmotic coefficient, vapor-pressure ratio) are in tab_properties."""
    cols = [("solubility_molality", "co2"), ("solubility_molality", "ch4"),
            ("y_h2o", "co2"), ("y_h2o", "ch4")]
    ntot = {(prop, gas): float(cmp2[(cmp2["property"] == prop) & (cmp2["gas"] == gas)]
                               ["n_rows"].max()) for prop, gas in cols}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{gas solubility [\%]} & "
             r"\multicolumn{2}{c}{$y_{\rm H_2O}$ [\%]} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"model & \ce{CO2} & \ce{CH4} & \ce{CO2} & \ce{CH4} \\", r"\midrule"]
    for m in ORDER:
        cells = [cell(get(cmp2, m, p, g, "aad_pub"),
                      cov(get(cmp2, m, p, g, "n_ok_pub"), ntot[(p, g)]), 1, "",
                      get(cmp2, m, p, g, "n_failed_pub")) for p, g in cols]
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_published.tex", lines)


def provisional_set(meta):
    """{(model, round)} whose fit had not converged when the paper
    numbers were assembled.

    A provisional optimum is an interim iterate of a running fit: it
    is a lower bound on what the structure can do, it may still move,
    and it must not be printed as though the optimizer had stopped on
    its own criterion.  :func:`cell` marks every such number with
    :data:`PROV_MARK` and the tables carry the note.
    """
    if "provisional" not in meta:
        return set()
    p = meta[meta["provisional"].astype(str).str.lower() == "true"]
    return {(r["model"], r["round"]) for _, r in p.iterrows()}


#: marker appended to any accuracy number computed from a fit that was
#: still running.  A superscript star, not a bold or a footnote
#: symbol already in use for coverage or non-convergence.
PROV_MARK = r"$^{\ast}$"

PROV_NOTE = (r"$^{\ast}$ = fit still running when these numbers were "
             r"assembled: an interim iterate, not a converged "
             r"optimum, and the value may move.")


def tab_refit(cmp2, meta):
    # sw_original and sw_msw joined on 2026-09-14: they were absent
    # for a mechanical reason (no free_param_spec), not a scientific
    # one, which left three of the ten entrants without a re-optimized
    # column. Since the uniform campaign (2026-09-15) all ten entrants
    # carry both rounds, so nothing is filtered out here any more --
    # the filter is kept because an entrant vanishing from this table
    # must remain a visible consequence of missing metadata rather
    # than a silently short table.
    models = [m for m in ORDER
              if len(meta[(meta["model"] == m)
                          & (meta["round"] == RD)])]
    prov = provisional_set(meta)
    ntot = {(prop, gas): float(cmp2[(cmp2["property"] == prop)
                                    & (cmp2["gas"] == gas)]
                               ["n_rows"].max())
            for prop, gas in (("solubility_molality", "co2"),
                              ("solubility_molality", "ch4"),
                              ("y_h2o", "co2"))}
    lines = [r"\begin{tabular}{lrrrrrrrrr}", r"\toprule",
             r"model & $p$ & \multicolumn{4}{c}{\ce{CO2} solubility "
             r"[\%]} & \multicolumn{2}{c}{\ce{CH4} sol.\ [\%]} & "
             r"\multicolumn{2}{c}{$y_{\rm H_2O}$ \ce{CO2} [\%]} \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r" & & pub.\ & R1 & R2 & R2 hold. & pub.\ & R2 & "
             r"pub.\ & R2 \\"]
    notes = [
        r"every AAD carries its (coverage \%) = data points scored / "
        r"data points of that property, \textbf{bold} below "
        + str(COV_FLAG) + r"\,\%,",
        r"$^{nf}$: of the points not scored, $n$ failed to converge;",
        r"the holdout column covers a different set of points and "
        r"carries its count $[N]$;",
        r"no round-1 fit was run for ms-eCPA+(PR), which entered the "
        r"benchmark after that round"]
    if prov:
        notes.append(PROV_NOTE)
    lines += note(10, *notes)
    lines += [r"\midrule"]
    for m in models:
        mm = meta[(meta["model"] == m) & (meta["round"] == RD)]
        p = int(mm["n_free_params"].iloc[0]) if len(mm) else 0
        # The holdout column is scored on the held-out rows ONLY, so
        # the family denominator of the other columns does not apply
        # to it; it carries the number of rows behind the mean
        # instead, which is the same information in the only form
        # that is not misread as a coverage.
        n_hold = get(cmp2, m, "solubility_molality", "co2",
                     f"n_{RD}_holdout")
        aad_hold = get(cmp2, m, "solubility_molality", "co2",
                       f"aad_{RD}_holdout")
        # every number derived from a still-running fit carries the
        # mark, whichever round and whichever column it appears in
        mk1 = PROV_MARK if (m, "r1") in prov else ""
        mk2 = PROV_MARK if (m, RD) in prov else ""
        hold_cell = ("--" if aad_hold != aad_hold else
                     f"{aad_hold:.1f}{mk2}~[{int(n_hold)}]")
        cells = [
            str(p),
            acc(cmp2, m, "solubility_molality", "co2", "pub",
                n_rows=ntot[("solubility_molality", "co2")]),
            acc(cmp2, m, "solubility_molality", "co2", "r1", mark=mk1,
                n_rows=ntot[("solubility_molality", "co2")]),
            acc(cmp2, m, "solubility_molality", "co2", RD, mark=mk2,
                n_rows=ntot[("solubility_molality", "co2")]),
            hold_cell,
            acc(cmp2, m, "solubility_molality", "ch4", "pub",
                n_rows=ntot[("solubility_molality", "ch4")]),
            acc(cmp2, m, "solubility_molality", "ch4", RD, mark=mk2,
                n_rows=ntot[("solubility_molality", "ch4")]),
            acc(cmp2, m, "y_h2o", "co2", "pub",
                n_rows=ntot[("y_h2o", "co2")]),
            acc(cmp2, m, "y_h2o", "co2", RD, mark=mk2,
                n_rows=ntot[("y_h2o", "co2")]),
        ]
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_refit.tex", lines)


def tab_common(common, prov=frozenset()):
    r"""Same-points comparison: every entrant's AAD on the per-family
    intersection of the rows ALL entrants return.

    Why the paper needs this table, and not just the coverage
    percentages it already prints: coverage tells the reader that
    e-PR-CPA's \ce{CO2} number is a mean over 15 % of the family, but
    it does not tell them that the 15 % is systematically the EASY
    15 % -- \ce{NaCl} only, below 3.5 mol/kgw -- while the
    full-coverage entrants are additionally averaging over mixed
    brines, divalent ions and saturated brines. Two numbers at
    different coverage are not comparable even when both coverages are
    printed, and a reader who compares them anyway concludes that the
    narrowest model is the most accurate one. This table removes the
    confound arithmetically instead of asking the reader to.

    The intersection is computed PER FAMILY
    (:func:`bench.common_points.common_subset`): the binding
    constraint is not the same for \ce{CO2} solubility, \ce{CH4}
    solubility and water content, so one global subset would be the
    intersection of three different restrictions and needlessly small.

    Entrants with NO parameterization for a family are shown ``--``
    and are excluded from that family's intersection: an entrant that
    answers none of a family cannot constrain a comparison on it, and
    including it would collapse the \ce{CH4} intersection to zero rows.
    """
    fams = [("solubility_molality", "co2", r"\ce{CO2} solubility"),
            ("solubility_molality", "ch4", r"\ce{CH4} solubility"),
            ("y_h2o", "co2", r"$y_{\rm H_2O}$ (\ce{CO2})")]
    head = {}
    for prop, gas, _ in fams:
        blk = common[(common["property"] == prop) & (common["gas"] == gas)]
        head[(prop, gas)] = blk.iloc[0] if len(blk) else None

    def cellv(prop, gas, model, side):
        blk = common[(common["property"] == prop)
                     & (common["gas"] == gas)
                     & (common["model"] == model)
                     & (common["side"] == side)]
        if not len(blk):
            return "--"
        v = blk["aad"].iloc[0]
        mk = PROV_MARK if (side != "pub" and (model, side) in prov) else ""
        return "--" if v != v else f"{v:.1f}{mk}"

    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"model & " + " & ".join(
                 rf"\multicolumn{{2}}{{c}}{{{lbl}}}" for _, _, lbl in fams)
             + r" \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r" & " + " & ".join([r"pub.\ & R2"] * len(fams)) + r" \\"]
    n_line = " & ".join(
        (rf"\multicolumn{{2}}{{c}}{{$N={int(head[(p, g)]['n_common'])}$ "
         rf"of ${int(head[(p, g)]['n_family'])}$}}"
         if head[(p, g)] is not None else r"\multicolumn{2}{c}{--}")
        for p, g, _ in fams)
    lines.append(r"data points in common & " + n_line + r" \\")
    notes = []
    for p, g, lbl in fams:
        h = head[(p, g)]
        if h is None:
            continue
        ms = h["m_salt_max"]
        salt = (rf"\ce{{NaCl}} $\le$ {ms:.1f}\,molal" if ms == ms
                else rf"total ion molality $\le$ {h['m_max']:.1f}\,mol/kg")
        water = "water and " if "none" in str(h["salts"]) else ""
        notes.append(
            rf"{lbl}: {int(h['n_common'])} points, {water}{salt}, "
            rf"{h['t_lo']:.0f}--{h['t_hi']:.0f}\,K, "
            rf"{h['p_lo']:.0f}--{h['p_hi']:.0f}\,bar.")
    lines += note(7, *notes)
    tail = [r"AADs in one column are means over ONE identical set of data points, so "
            r"they are directly comparable;",
            r"-- = the entrant has no parameterization for that property "
            r"(excluded from that intersection)."]
    if any(r == "r2" for _, r in prov):
        tail.append(PROV_NOTE)
    lines += note(7, *tail)
    lines += [r"\midrule"]
    for m in ORDER:
        cells = []
        for prop, gas, _ in fams:
            cells.append(cellv(prop, gas, m, "pub"))
            cells.append(cellv(prop, gas, m, RD))
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_common.tex", lines)


def tab_properties(cmp2, rho_cap):
    """Brine properties (density, osmotic coefficient, vapor-pressure ratio): published and
    re-optimized, one block per property (the layout of Table S6), with the number of data
    points behind the means."""
    models = [m for m in ORDER if m not in
              ("duan", "spycher_pruess", "sw_liu2022", "sw_liu2022_ascomputed")]
    props = (("rho", "-", 2, r"brine density $\rho$ [\%]"),
             ("phi_osm", "-", 3, r"osmotic coefficient $\phi$ [--]"),
             ("psat_ratio", "-", 3, r"$p^{\rm sat}$ ratio [--]"))
    ntot = {prop: float(cmp2[(cmp2["property"] == prop)
                             & (cmp2["gas"] == gas)]["n_rows"].max())
            for prop, gas, _, _ in props}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"model & published & re-optimized & held-out & $N$ \\"]
    for prop, gas, nd, lbl in props:
        lines += [r"\midrule",
                  rf"\multicolumn{{5}}{{l}}{{\emph{{{lbl}}}: {int(ntot[prop]):,} data points}} \\"]
        for m in models:
            cells, n_show = [], None
            for tag in ("pub", RD):
                v = get(cmp2, m, prop, gas, f"aad_{tag}")
                n = get(cmp2, m, prop, gas, f"n_ok_{tag}")
                n_fail = get(cmp2, m, prop, gas, f"n_failed_{tag}")
                if prop == "rho" and v != v and m in rho_cap and tag == "pub":
                    v, n, n_fail = rho_cap[m], 189, 0
                dag = (prop == "rho" and v == v and m in GUARDED_RHO)
                cells.append(cell(v, cov(n, ntot[prop]), nd,
                                  r"$^{\dagger}$" if dag else "", n_fail))
                if n == n and n > 0:
                    n_show = int(n)
            if all(c == "--" for c in cells):
                continue                    # the model does not predict this property
            cells.append(_hold(cmp2, m, prop, gas, nd))   # "--" where not cross-validated
            lines.append(f"{LABEL[m]} & " + " & ".join(cells) + " & "
                         + (str(n_show) if n_show else "--") + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_properties.tex", lines)


def _pub_score_path(m):
    """Published per-row score file (ms-eCPA: the re-pinned ms-eCPA
    kernel score)."""
    from bench.assemble_one import NAMES, pub_path
    return pub_path({v: k for k, v in NAMES.items()}[m])


def tab_transfer(models=None, name="tab_transfer.tex"):
    """Transfer-gas solubility (N2, H2, O2, C2H6, C3H8) with published parameters, the all-data
    fit and held-out laboratories, one block per gas and system (the layout of Table S6).  The
    held-out scores are those of bench/transfer_scores.py: the fold fits, with ms-eCPA+'s
    water-gas kij(T) and O2 salting factor re-fitted inside each fold
    (bench/transfer_heldout.py).  Cells: AAD (coverage %) for published and re-optimized,
    AAD [N] for held-out, as in Table S6.  The block header gives the slice's data points
    and the number of laboratories that measured them.  Rows whose hydrocarbon-rich phase is a
    liquid never reach this table: the scoring loader drops the lle-regime tag
    (bench/data/QUALITY.md Sec. 7)."""
    from bench import transfer_scores as TSC
    from bench.assemble_one import NAMES
    from bench.core import cv
    inv = {v: k for k, v in NAMES.items()}
    gmap = cv.source_group_map()
    if models is None:
        models = ["ecpa_plus_v2", "sw_original", "e_pr_cpa"]
    S = {(m, w): TSC.scores(inv[m], w) for m in models for w in ("pub", "refit", "held")}
    S = {k: d[d["property"] == "solubility_molality"] for k, d in S.items()}

    # the C3H8 rows span two disjoint pressure regimes measured by different laboratories:
    # the high-pressure binary sets (Kobayashi-Katz, Chapoy) and the sub-atmospheric
    # Umano-Nakano block.  They are reported apart.
    UMANO = "UMANO(1958)"
    slices = [
        ("o2", "water", None, r"\ce{O2} in water"),
        ("o2", "nacl", None, r"\ce{O2} in \ce{NaCl}, 0.5--4\,mol/kg"),
        ("o2", "mixed", None, r"\ce{O2} in other salts, 278--318\,K"),
        ("n2", "water", None, r"\ce{N2} in water"),
        ("n2", "brine", None, r"\ce{N2} in \ce{NaCl}, 1--4\,mol/kg"),
        ("h2", "water", None, r"\ce{H2} in water"),
        ("h2", "nacl", None, r"\ce{H2} in \ce{NaCl}, 1--5\,mol/kg"),
        ("c2h6", "water", None, r"\ce{C2H6} in water, 3.7--685\,bar"),
        ("c3h8", "water", ("!=", UMANO), r"\ce{C3H8} in water, 3.9--207\,bar"),
        ("c3h8", "water", ("==", UMANO), r"\ce{C3H8} in water, 0.1--1\,bar"),
        ("c3h8", "brine", ("==", UMANO), r"\ce{C3H8} in \ce{NaCl}, 0.5--5.3\,mol/kg, 0.1--1\,bar"),
    ]

    def slice_rows(df, gas, kind, src):
        sel = {"water": df["salts"] == "none", "brine": df["salts"] != "none",
               "nacl": df["salts"] == "Na+Cl",
               "mixed": ~df["salts"].isin(["none", "Na+Cl"])}[kind]
        g = df[(df["gas"] == gas) & sel]
        if src is not None:
            op, nm = src
            g = g[(g["source"] == nm) if op == "==" else (g["source"] != nm)]
        return g

    def acc_cell(g, n_slice):
        ok = g[g["status"] == "ok"]
        if not len(g) or (g["status"] == "unsupported").all():
            return "--"
        aad = float(ok["dev"].abs().mean()) if len(ok) else float("nan")
        return cell(aad, cov(len(ok), n_slice), 1, n_fail=int((g["status"] == "failed").sum()))

    def held_cell(g):
        ok = g[g["status"] == "ok"]
        return "--" if not len(ok) else f"{float(ok['dev'].abs().mean()):.1f}~[{len(ok)}]"

    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"model & published & re-optimized & held-out \\"]
    for gas, kind, src, lbl in slices:
        ref = slice_rows(S[(models[0], "pub")], gas, kind, src)
        n_slice, n_lab = len(ref), ref["source"].map(gmap).nunique()
        lab = "laboratory" if n_lab == 1 else "laboratories"
        lines += [r"\midrule",
                  rf"\multicolumn{{4}}{{l}}{{\emph{{{lbl}}}: {n_slice} data points, "
                  rf"{n_lab} {lab}}} \\"]
        for m in models:
            row = [acc_cell(slice_rows(S[(m, "pub")], gas, kind, src), n_slice),
                   acc_cell(slice_rows(S[(m, "refit")], gas, kind, src), n_slice),
                   held_cell(slice_rows(S[(m, "held")], gas, kind, src))]
            if row[0] == "--" and row[1] == "--":
                continue                    # no parameters for this gas
            lines.append(f"{LABEL[m]} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(name, lines)


def tab_cost():
    cost = pd.read_csv(RESULTS_DIR / "cost_sweep_summary.csv")
    show = [("duan", "duan"), ("spycher_pruess", "spycher_pruess"),
            ("sw_original", "sw_original"),
            ("sw_msw", "sw_msw"),
            ("epcsaft", "epcsaft"), ("e_pr_cpa_nb", "e_pr_cpa"),
            ("ecpa_plus_v2_born_f", "ecpa_plus_v2"),
            ("esaft_vr_mie_teqp_nb", "esaft_vr_mie")]

    def t(m, gas, col="t_med_s"):
        r = cost[(cost["model"] == m) & (cost["gas"] == gas)]
        return float(r[col].iloc[0]) if len(r) and r[col].notna().all() \
            else float("nan")

    def sci(x):
        if x != x:
            return "--"
        if x >= 0.1:
            return f"{x:.2f}\\,s"
        if x >= 1e-3:
            return f"{1e3 * x:.1f}\\,ms"
        return f"{1e6 * x:.0f}\\,$\\mu$s"

    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"model & engine & $t_{\rm med}$ \ce{CO2} & "
             r"$t_{\rm med}$ \ce{CH4} & $t$/kernel eval "
             r"[$\mu$s] \\",
             r"\midrule"]
    eng = {"duan": "Python (closed form)",
           "spycher_pruess": "Python", "sw_original": "Python",
           "sw_msw": "Python", "sw_liu2022": "Python",
           "epcsaft": "C++ core", "e_pr_cpa": "Numba",
           "ecpa_plus_v2": "Fortran", "ecpa_plus_pr": "Fortran",
           "esaft_vr_mie": "C++ (teqp) + Numba"}
    for tm, m in show:
        te = t(tm, "co2", "t_per_helmholtz_eval_us")
        lines.append(
            f"{LABEL[m]} & {eng[m]} & {sci(t(tm, 'co2'))} & "
            f"{sci(t(tm, 'ch4'))} & "
            f"{fmt(te, 0) if te == te else '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_cost.tex", lines)


def si_tables(c4):
    lines = [
        "% SI tables stub -- compiled separately from main.tex.",
        "% Full per-family, per-gas, per-slice detail lives in",
        "% code/bench/results/comparison_v2.csv (+ _meta, stats_v2).",
        "",
        r"\section*{S1: the weighting-failure exhibit (rejected "
        r"round-2 attempt)}",
        "",
        "Re-fitting the multi-property models with per-laboratory "
        "stated uncertainties as weights (no reproducibility floors) "
        "lets the numerically noisy water-content family dominate "
        "the objective. The resulting optima were rejected; they are "
        "retained as the demonstration of the failure mode (paper "
        "Section on the re-optimization protocol):",
        "",
        "Both AADs in a row are computed over the same $N$ data points "
        "--- the points of that family the checkpoint's objective could "
        "evaluate --- so the published/rejected comparison within a row "
        "is like-for-like. $N$ is not the family's total number of data "
        "points, and AADs are not comparable ACROSS rows of this table; the "
        "coverage-carrying versions of those numbers are in the "
        "main-text tables.",
        "",
        r"\begin{tabular}{llrrr}", r"\toprule",
        r"model & family & AAD published & AAD rejected refit & $N$ \\",
        r"\midrule"]
    fam_label = {"solubility_molality": "solubility (molality)",
                 "xc_saltfree": r"solubility (salt-free $x$)",
                 "y_h2o": r"$y_{\rm H_2O}$"}
    ck_label = {                "esaft_vr_mie_teqp_c4": "esaft_vr_mie"}
    keep = c4[c4["family"].isin(fam_label)]
    for _, r in keep.iterrows():
        key = ck_label.get(r["checkpoint"],
                           r["checkpoint"].replace("_c4", ""))
        lines.append(f"{LABEL.get(key, key)} & "
                     f"{fam_label[r['family']]} & "
                     f"{fmt(r['aad_pub'])} & {fmt(r['aad_c4'])} & "
                     f"{int(r['n']) if r['n'] == r['n'] else '--'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "SI_tables.tex").write_text("\n".join(lines) + "\n")
    print("wrote", PAPER / "SI_tables.tex")

def tab_si_sigma(cmp2):
    r"""SI sensitivity check: the sigma-floored, family-balanced
    least-squares round (u2, ``r2``) against the main-text round
    (uD2, ``rD``), per entrant and family.  Same database rows; the two
    rounds differ in the objective only (and in the warm start: uD2
    also starts from the u2 optimum and keeps the lower objective)."""
    fams = [("solubility_molality", "co2", r"\ce{CO2} sol.\ [\%]", 1),
            ("solubility_molality", "ch4", r"\ce{CH4} sol.\ [\%]", 1),
            ("y_h2o", "co2", r"$y_{\rm H_2O}$ \ce{CO2} [\%]", 1),
            ("rho", "-", r"$\rho$ [\%]", 2),
            ("phi_osm", "-", r"$\phi$ [--]", 3),
            ("psat_ratio", "-", r"$p^{\rm sat}$ ratio [--]", 3)]
    n = 1 + 2 * len(fams)
    lines = [r"\begin{tabular}{l" + "r" * (n - 1) + "}", r"\toprule",
             r"model & " + " & ".join(
                 rf"\multicolumn{{2}}{{c}}{{{lbl}}}"
                 for _, _, lbl, _ in fams) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}"
                     for i in range(len(fams))),
             r" & " + " & ".join([r"R2$_\sigma$ & R2"] * len(fams))
             + r" \\"]
    lines += note(n,
                  r"AAD over the full database; coverages as in the "
                  r"main-text tables; -- = family not returned;",
                  r"R2$_\sigma$ = round~2 with reproducibility-floored "
                  r"weights; R2 = round~2 as reported in the main text")
    lines += [r"\midrule"]
    for m in ORDER_ALL:
        if get(cmp2, m, "solubility_molality", "co2", "aad_r2") != \
                get(cmp2, m, "solubility_molality", "co2", "aad_r2") \
                and get(cmp2, m, "y_h2o", "co2", "aad_r2") != \
                get(cmp2, m, "y_h2o", "co2", "aad_r2"):
            continue
        cells = []
        for prop, gas, _, nd in fams:
            for tag in (RSIG, RD):
                cells.append(fmt(get(cmp2, m, prop, gas, f"aad_{tag}"),
                                 nd))
        lines.append(f"{LABEL[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_si_sigma.tex", lines)


def tab_si_msecpa(cmp2, common):
    r"""SI: ms-eCPA (Papers II/III) under the same protocol as the
    main-text entrants, with ms-eCPA+ alongside.  Full-database rows per
    family, then the three common-points families on the main-ten
    intersection (ms-eCPA scored on the same points without entering
    the intersection)."""
    fams = [("solubility_molality", "co2", r"\ce{CO2} solubility [\%]", 1),
            ("solubility_molality", "ch4", r"\ce{CH4} solubility [\%]", 1),
            ("y_h2o", "co2", r"$y_{\rm H_2O}$, \ce{CO2} [\%]", 1),
            ("y_h2o", "ch4", r"$y_{\rm H_2O}$, \ce{CH4} [\%]", 1),
            ("psat_ratio", "-", r"$p^{\rm sat}$ ratio [--]", 3),
            ("solubility_molality", "n2", r"\ce{N2} solubility [\%]", 1),
            ("solubility_molality", "h2", r"\ce{H2} solubility [\%]", 1),
            ("solubility_molality", "c2h6", r"\ce{C2H6} solubility [\%]",
             1),
            ("solubility_molality", "c3h8", r"\ce{C3H8} solubility [\%]",
             1)]
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{5}{c}{ms-eCPA} & "
             r"\multicolumn{2}{c}{ms-eCPA+} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}",
             r"property & pub.\ & R1 & R2$_\sigma$ & R2 & R2 hold.\ & "
             r"pub.\ & R2 \\"]
    lines += note(8,
                  r"AAD~(coverage \%), \textbf{bold} below "
                  + str(COV_FLAG) + r"\,\%; $^{nf}$: $n$ points failed "
                  r"to converge; holdout column: AAD~$[N]$;",
                  r"common points: AAD on the data points all eight "
                  r"main-text entrants return (same sets as the "
                  r"main-text common-points table)")
    lines += [r"\midrule"]
    for prop, gas, lbl, nd in fams:
        nh = get(cmp2, "ecpa_paperII", prop, gas, f"n_{RD}_holdout")
        ah = get(cmp2, "ecpa_paperII", prop, gas, f"aad_{RD}_holdout")
        hold = "--" if ah != ah else f"{ah:.{nd}f}~[{int(nh)}]"
        cells = [acc(cmp2, "ecpa_paperII", prop, gas, t, nd)
                 for t in ("pub", "r1", RSIG, RD)]
        cells.append(hold)
        cells += [acc(cmp2, "ecpa_plus_v2", prop, gas, t, nd)
                  for t in ("pub", RD)]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule"]

    def cv(prop, gas, m, side):
        b = common[(common["property"] == prop) & (common["gas"] == gas)
                   & (common["model"] == m) & (common["side"] == side)]
        return "--" if not len(b) or b["aad"].iloc[0] != b["aad"].iloc[0] \
            else f"{b['aad'].iloc[0]:.1f}"
    for prop, gas, lbl, _ in fams[:3]:
        b = common[(common["property"] == prop) & (common["gas"] == gas)]
        if not len(b):
            continue
        nc = int(b["n_common"].iloc[0])
        lines.append(
            rf"{lbl}, common points ($N={nc}$) & "
            + " & ".join([cv(prop, gas, "ecpa_paperII", "pub"), "--",
                          cv(prop, gas, "ecpa_paperII", RSIG),
                          cv(prop, gas, "ecpa_paperII", RD), "--",
                          cv(prop, gas, "ecpa_plus_v2", "pub"),
                          cv(prop, gas, "ecpa_plus_v2", RD)]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_si_msecpa.tex", lines)


def _rho_cap_one():
    """Guarded brine density (the dagger cells): AAD of the stress-mode published score,
    guard released, from the rerun (PUB_one/<entrant>_stress_score.csv)."""
    from bench.assemble_one import NAMES, pub_path, reliable
    inv = {v: k for k, v in NAMES.items()}
    out = {}
    for m in GUARDED_RHO:
        f = pub_path(inv[m], stress=True)
        if f is not None and f.exists():
            d = reliable(pd.read_csv(f, keep_default_na=False, low_memory=False))
            d = d[(d["property"] == "rho") & (d["status"] == "ok")]
            if len(d):
                out[m] = float(pd.to_numeric(d["dev"]).abs().mean())
    return out


def _nparams(m):
    from bench.assemble_one import NAMES
    from bench.campaign import N_FREE_PARAMS
    inv = {v: k for k, v in NAMES.items()}
    return N_FREE_PARAMS.get(inv[m], 0)


def _hold(cmp2, m, prop, gas, nd=1):
    a = get(cmp2, m, prop, gas, "aad_rD_holdout")
    n = get(cmp2, m, prop, gas, "n_rD_holdout")
    return "--" if a != a else f"{a:.{nd}f}~[{int(n)}]"


REFIT_CV_FAMS = (("solubility_molality", "co2", r"\ce{CO2} solubility [\%]"),
                 ("solubility_molality", "ch4", r"\ce{CH4} solubility [\%]"),
                 ("y_h2o", "co2", r"$y_{\rm H_2O}$, \ce{CO2} [\%]"))


def tab_refit_cv(cmp2):
    """Published -> all-data refit -> held-out, one block per property (portrait)."""
    ntot = {(p, g): float(cmp2[(cmp2["property"] == p) & (cmp2["gas"] == g)]["n_rows"].max())
            for p, g, _ in REFIT_CV_FAMS}
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"model & $p$ & published & re-optimized & held-out \\"]
    for prop, gas, lbl in REFIT_CV_FAMS:
        lines += [r"\midrule", rf"\multicolumn{{5}}{{l}}{{\emph{{{lbl}}}}} \\"]
        for m in ORDER:
            row = [acc(cmp2, m, prop, gas, "pub", n_rows=ntot[(prop, gas)]),
                   acc(cmp2, m, prop, gas, RD, n_rows=ntot[(prop, gas)]),
                   _hold(cmp2, m, prop, gas)]
            if all(c == "--" for c in row):
                continue                    # the model does not cover this property
            lines.append(f"{LABEL[m]} & {_nparams(m)} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_refit.tex", lines)


def tab_common_cv(common, models=None, name="tab_common.tex"):
    """Same-points comparison, one block per property; the block header gives the number of
    common data points and the conditions they span."""
    models = models or ORDER
    def cellv(prop, gas, m, side):
        b = common[(common["property"] == prop) & (common["gas"] == gas)
                   & (common["model"] == m) & (common["side"] == side)]
        return "--" if not len(b) or b["aad"].iloc[0] != b["aad"].iloc[0] \
            else f"{b['aad'].iloc[0]:.1f}"
    lines = [r"\begin{tabular}{lrrr}", r"\toprule",
             r"model & published & re-optimized & held-out \\"]
    for prop, gas, lbl in REFIT_CV_FAMS:
        b = common[(common["property"] == prop) & (common["gas"] == gas)]
        if not len(b):
            continue
        h = b.iloc[0]
        ms = h["m_salt_max"]
        salt = (rf"\ce{{NaCl}} $\le$ {ms:.1f}\,mol/kg" if ms == ms
                else rf"ion molality $\le$ {h['m_max']:.1f}\,mol/kg")
        water = "water and " if "none" in str(h["salts"]) else ""
        lines += [r"\midrule",
                  rf"\multicolumn{{4}}{{l}}{{\emph{{{lbl}}}: {int(h['n_common']):,} of "
                  rf"{int(h['n_family']):,} data points}} \\",
                  rf"\multicolumn{{4}}{{l}}{{\footnotesize {water}{salt}, "
                  rf"{h['t_lo']:.0f}--{h['t_hi']:.0f}\,K, {h['p_lo']:.0f}--{h['p_hi']:.0f}\,bar}} \\"]
        for m in models:
            row = [cellv(prop, gas, m, "pub"), cellv(prop, gas, m, "r2"),
                   cellv(prop, gas, m, "rD")]
            if all(c == "--" for c in row):
                continue
            lines.append(f"{LABEL[m]} & " + " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(name, lines)


#: the SI comparison of our three models
SI_TRIO = ("ecpa_paperII", "ecpa_plus_v2", "ecpa_plus_pr")


def tab_si_msecpa_cv(cmp2, common):
    """SI: ms-eCPA beside ms-eCPA+ and ms-eCPA+(PR).  The two newer models have no parameters
    other than their fit to this database, so they get one 'fit' column; cells carry the
    failure count only (coverage follows from it, see the caption)."""
    fams = [("solubility_molality", "co2", r"\ce{CO2} solubility [\%]", 1),
            ("solubility_molality", "ch4", r"\ce{CH4} solubility [\%]", 1),
            ("solubility_molality", "h2", r"\ce{H2} solubility [\%]", 1),
            ("solubility_molality", "n2", r"\ce{N2} solubility [\%]", 1),
            ("solubility_molality", "c2h6", r"\ce{C2H6} solubility [\%]", 1),
            ("solubility_molality", "c3h8", r"\ce{C3H8} solubility [\%]", 1),
            ("y_h2o", "co2", r"$y_{\rm H_2O}$, \ce{CO2} [\%]", 1),
            ("y_h2o", "ch4", r"$y_{\rm H_2O}$, \ce{CH4} [\%]", 1),
            ("psat_ratio", "-", r"$p^{\rm sat}$ ratio [--]", 3)]
    def aad(m, prop, gas, tag, nd):
        v = get(cmp2, m, prop, gas, f"aad_{tag}")
        return cell(v, float("nan"), nd, "", get(cmp2, m, prop, gas, f"n_failed_{tag}"))
    from bench import transfer_scores as TSC
    from bench.assemble_one import NAMES
    inv = {v: k for k, v in NAMES.items()}

    def hold(m, prop, gas, nd):
        # ms-eCPA+ and ms-eCPA+(PR) fitted their transfer-gas kij to all laboratories before the
        # cross-validation: their held-out transfer-gas scores re-fit those inside each fold
        if m in ("ecpa_plus_v2", "ecpa_plus_pr") and gas in TSC.GASES:
            d = TSC.scores(inv[m], "held")
            d = d[(d["property"] == prop) & (d["gas"] == gas) & (d["status"] == "ok")]
            return "--" if not len(d) else f"{float(d['dev'].abs().mean()):.{nd}f}"
        a = get(cmp2, m, prop, gas, "aad_rD_holdout")
        return "--" if a != a else f"{a:.{nd}f}"
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{ms-eCPA} & \multicolumn{2}{c}{ms-eCPA+}"
             r" & \multicolumn{2}{c}{ms-eCPA+(PR)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"property & publ. & re-opt. & held-out & fit & held-out & fit & held-out \\",
             r"\midrule"]
    for prop, gas, lbl, nd in fams:
        cells = [aad("ecpa_paperII", prop, gas, "pub", nd),
                 aad("ecpa_paperII", prop, gas, RD, nd), hold("ecpa_paperII", prop, gas, nd)]
        for m in SI_TRIO[1:]:
            cells += [aad(m, prop, gas, RD, nd), hold(m, prop, gas, nd)]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", r"\multicolumn{8}{l}{\emph{common data points}} \\"]
    def cv(prop, gas, m, side):
        b = common[(common["property"] == prop) & (common["gas"] == gas)
                   & (common["model"] == m) & (common["side"] == side)]
        return "--" if not len(b) or b["aad"].iloc[0] != b["aad"].iloc[0] \
            else f"{b['aad'].iloc[0]:.1f}"
    for prop, gas, lbl, _ in [fams[0], fams[1], fams[6]]:
        b = common[(common["property"] == prop) & (common["gas"] == gas)]
        if not len(b):
            continue
        cells = [cv(prop, gas, "ecpa_paperII", sd) for sd in ("pub", "r2", "rD")]
        for m in SI_TRIO[1:]:
            cells += [cv(prop, gas, m, "r2"), cv(prop, gas, m, "rD")]
        lines.append(rf"{lbl} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_si_msecpa.tex", lines)


def tab_si_liu(cmp2, common):
    """SI: the Liu et al. (2022) re-parameterization of the S-W aqueous kij, with the
    coefficients reconstructed from the paper's tabulated results (the printed set does not
    reproduce them; its published score is shown for reference)."""
    fams = [("solubility_molality", "co2", r"\ce{CO2} solubility [\%]", 1),
            ("y_h2o", "co2", r"$y_{\rm H_2O}$, \ce{CO2} [\%]", 1)]
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & as published & \multicolumn{3}{c}{recovered coefficients} \\",
             r"\cmidrule(lr){3-5}",
             r"property & published & published & re-optimized & held-out \\"]
    lines += note(5, r"AAD~(coverage \%), \textbf{bold} below " + str(COV_FLAG)
                  + r"\,\%; $^{nf}$: $n$ points failed to converge;",
                  r"held-out: AAD~$[N]$; common points: the sets of the main-text "
                  r"common-points table")
    lines += [r"\midrule"]
    for prop, gas, lbl, nd in fams:
        cells = [acc(cmp2, "sw_liu2022", prop, gas, "pub", nd),
                 acc(cmp2, "sw_liu2022_ascomputed", prop, gas, "pub", nd),
                 acc(cmp2, "sw_liu2022_ascomputed", prop, gas, RD, nd),
                 _hold(cmp2, "sw_liu2022_ascomputed", prop, gas, nd)]
        lines.append(f"{lbl} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{\emph{common data points}} \\"]

    def cv(prop, gas, m, side):
        b = common[(common["property"] == prop) & (common["gas"] == gas)
                   & (common["model"] == m) & (common["side"] == side)]
        return "--" if not len(b) or b["aad"].iloc[0] != b["aad"].iloc[0] \
            else f"{b['aad'].iloc[0]:.1f}"
    for prop, gas, lbl, _ in fams:
        b = common[(common["property"] == prop) & (common["gas"] == gas)]
        if not len(b):
            continue
        lines.append(rf"{lbl} ($N={int(b['n_common'].iloc[0])}$) & "
                     + " & ".join([cv(prop, gas, "sw_liu2022", "pub")]
                                  + [cv(prop, gas, "sw_liu2022_ascomputed", sd)
                                     for sd in ("pub", "r2", "rD")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write("tab_si_liu.tex", lines)


def main_one():
    """Every table from the final run (GasBrineBench v1.2): published, the all-data refit
    and the leave-laboratories-out held-out score; the cost table from cost_sweep_summary."""
    cmp2 = pd.read_csv(RESULTS_DIR / "comparison_one.csv")
    common = pd.read_csv(RESULTS_DIR / "comparison_one_common.csv", keep_default_na=False,
                         na_values=["nan", "NaN", ""])
    rho_cap = _rho_cap_one()
    tab_capabilities(cmp2)
    tab_published(cmp2, rho_cap)
    tab_refit_cv(cmp2)
    tab_common_cv(common)
    tab_properties(cmp2, rho_cap)
    tab_transfer()
    tab_cost()
    tab_si_msecpa_cv(cmp2, common)
    tab_si_liu(cmp2, common)


def main():
    return main_one()


def _main_v2_retired():
    """The older two-round protocol (GasBrineBench v1.1.1); not used by the paper."""
    cmp2 = pd.read_csv(RESULTS_DIR / "comparison_v2.csv")
    meta = pd.read_csv(RESULTS_DIR / "comparison_v2_meta.csv")
    c4 = pd.read_csv(RESULTS_DIR / "comparison_v2_c4_exhibit.csv")
    common = pd.read_csv(RESULTS_DIR / "comparison_v2_common.csv",
                         keep_default_na=False,
                         na_values=["nan", "NaN", ""])
    rho_cap = {}
    for m in GUARDED_RHO:
        p = RESULTS_DIR / "rho_capability" / f"{m}_summary.csv"
        if p.exists():
            s = pd.read_csv(p)
            row = s[(s["slice"] == "all") & (s["property"] == "rho")
                    & (s["gas"] == "ALL") & (s["salts"] == "ALL")
                    & (s["source"] == "ALL")]
            if len(row):
                rho_cap[m] = float(row["aad"].iloc[0])
    tab_capabilities(cmp2)
    tab_published(cmp2, rho_cap)
    tab_refit(cmp2, meta)
    tab_common(common, provisional_set(meta))
    tab_properties(cmp2, rho_cap)
    tab_transfer()
    tab_cost()
    tab_si_sigma(cmp2)
    tab_si_msecpa(cmp2, common)
    si_tables(c4)


if __name__ == "__main__":
    main()
