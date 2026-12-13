"""Same-points comparison: every model scored on the data points that all main-text models
predict, per property (solubility of CO2 and CH4, water content of the CO2-rich phase).

Called by bench/assemble_one.py, which writes bench/results/comparison_one_common.csv
(sides: pub = published parameters, r2 = all-data refit, rD = leave-laboratories-out
held-out score).
"""
from __future__ import annotations

import pandas as pd

#: all published models, presentation order
ALL_MODELS = [
    "duan", "spycher_pruess",
    "sw_original", "sw_msw", "sw_liu2022", "sw_liu2022_ascomputed",
    "e_pr_cpa", "epcsaft", "esaft_vr_mie",
    "ecpa_paperII", "ecpa_plus_v2", "ecpa_plus_pr",
]
#: models reported in the SI only
SI_MODELS = ("ecpa_paperII", "ecpa_plus_pr", "sw_liu2022", "sw_liu2022_ascomputed")
#: main-text models
MAIN_MODELS = [m for m in ALL_MODELS if m not in SI_MODELS]

COMMON_FAMILIES = [
    ("solubility_molality", "co2"),
    ("solubility_molality", "ch4"),
    ("y_h2o", "co2"),
]

#: entrants entering the intersection. All ten, including both
#: Liu-2022 readings: they decline identical rows, so keeping both
#: costs the intersection nothing and dropping one would be a choice
#: the reader cannot check.
COMMON_MODELS = list(MAIN_MODELS)

#: scored on the main-ten intersection without constraining it (SI)
COMMON_EXTRA = list(SI_MODELS)


def _describe_subset(rows_meta):
    """Human-readable restriction of an intersection row set:
    which salts, which salinity range, which T/P range."""
    if not len(rows_meta):
        return dict(salts="-", m_max=float("nan"),
                m_salt_max=float("nan"), t_lo=float("nan"),
                    t_hi=float("nan"), p_lo=float("nan"),
                    p_hi=float("nan"))
    ion_cols = [c for c in rows_meta.columns if c.startswith("m_")]
    labels = sorted(set(rows_meta["salts"]))
    m_tot = rows_meta[ion_cols].sum(axis=1)
    # Salt molality, not summed ion molality: "total ion molality
    # <= 6 mol/kg" and "NaCl <= 3 molal" are the same statement and
    # only the second is the one a reader checks against a brine.
    # Reported only where the subset is a single 1:1 salt (which all
    # three intersections are); elsewhere it is NaN and the total
    # stands on its own.
    # `salts` is the scoring layer's ion-join string, e.g. "Na+Cl"
    single_11 = set(labels) <= {"none", "Na+Cl", "Cl+K"}
    return dict(
        salts="+".join(labels),
        m_max=float(m_tot.max()),
        m_salt_max=(float(0.5 * m_tot.max()) if single_11
                    else float("nan")),
        t_lo=float(rows_meta["T_K"].min()),
        t_hi=float(rows_meta["T_K"].max()),
        p_lo=float(rows_meta["P_bar"].min()),
        p_hi=float(rows_meta["P_bar"].max()))


def common_subset(scores_pub, scores_r2, scores_rd=None):
    """Per-family intersection of the rows EVERY entrant scores ``ok``,
    with every entrant's AAD on that identical row set.

    Why this exists
    ---------------
    ``tab_refit`` and ``tab_published`` put AADs side by side at
    coverages from 15 % to 100 %. Coverage is printed with every
    number, but a reader still has to do the correction in their head,
    and the correction is not small: the narrow-coverage entrants are
    narrow because they are parameterized for \\ce{NaCl} only and
    (e-PR-CPA) capped at 3.5 mol/kgw, i.e. their means are taken over
    an easier, single-salt, low-salinity slice while the full-coverage
    entrants are additionally scored on mixed brines, divalent ions and
    high salinity. Reported without a like-for-like column, the table
    reads as a ranking in which the least capable model wins.

    The intersection removes the confound exactly: same rows, same
    denominator, for every entrant. It is computed PER FAMILY, because
    the binding constraint differs by family -- the gas each entrant
    carries, the salts, the salinity cap, and, for water content, which
    entrants implement the property at all.

    What it costs
    -------------
    Everything the intersection excludes is the part of the benchmark
    that discriminates: mixed brines, divalent ions, salinity above the
    narrowest cap. So the intersection is the FLOOR of the comparison,
    not its conclusion: agreement there is agreement on the easy rows.
    Both numbers are reported, and the excluded set is described
    (:func:`_describe_subset`) so the reader can see what was given up.

    Returns a long DataFrame: one row per (property, gas, model, side).
    ``side`` is ``pub`` or ``r2``.
    """
    out = []
    for prop, gas in COMMON_FAMILIES:
        blocks, absent = {}, []
        for m in COMMON_MODELS:
            df = scores_pub.get(m)
            if df is None:
                continue
            g = df[(df["property"] == prop) & (df["gas"] == gas)]
            if not len(g):
                continue
            g = g.set_index("row_id")
            if not (g["status"] == "ok").any():
                # The entrant has NO parameterization for this family
                # at all (a CO2-only correlation on the CH4 rows).
                # Including it would make the intersection empty and
                # say nothing: an entrant that answers none of a family
                # cannot constrain a comparison ON that family, and
                # Table 1 already reports the missing capability. The
                # names are carried in the `absent` column so the
                # exclusion is visible rather than silent.
                absent.append(m)
                continue
            blocks[m] = g
        if not blocks:
            continue
        # rows present for every entrant (the family's database rows)
        all_ids = set.intersection(*(set(b.index) for b in blocks.values()))
        ok_ids = set.intersection(
            *(set(b.index[b["status"] == "ok"]) for b in blocks.values()))
        ok_ids &= all_ids
        # the binding entrants: those whose ok-set equals the
        # intersection (i.e. nothing else was removed by them)
        binding = sorted(
            m for m, b in blocks.items()
            if len(set(b.index[b["status"] == "ok"]) & all_ids) == len(ok_ids))
        ref = next(iter(blocks.values()))
        meta = ref.loc[sorted(ok_ids)] if ok_ids else ref.iloc[:0]
        desc = _describe_subset(meta)
        binding_txt = ";".join(binding) if binding else "(several jointly)"
        absent_txt = ";".join(absent) if absent else "-"
        for m in COMMON_MODELS + COMMON_EXTRA:
            b = blocks.get(m)
            if b is None and m in COMMON_EXTRA:
                df = scores_pub.get(m)
                g = df[(df["property"] == prop) & (df["gas"] == gas)]
                b = g.set_index("row_id") if len(g) else None
            if b is None:
                continue
            sub = b.loc[sorted(ok_ids)] if ok_ids else b.iloc[:0]
            rec = dict(property=prop, gas=gas, model=m, side="pub",
                       n_common=len(ok_ids), n_family=len(all_ids),
                       aad=round(float(sub["dev"].abs().mean()), 3)
                       if len(sub) else float("nan"),
                       bias=round(float(sub["dev"].mean()), 3)
                       if len(sub) else float("nan"),
                       n_ok_full=int((b["status"] == "ok").sum()),
                       aad_full=round(
                           float(b[b["status"] == "ok"]["dev"].abs().mean()),
                           3) if (b["status"] == "ok").any() else float("nan"),
                       binding=binding_txt, absent=absent_txt, **desc)
            rec["extra"] = m in COMMON_EXTRA
            if m in COMMON_EXTRA:
                s0 = b.reindex(sorted(ok_ids))
                s0 = s0[s0["status"] == "ok"]
                rec.update(aad=round(float(s0["dev"].abs().mean()), 3)
                           if len(s0) else float("nan"),
                           bias=round(float(s0["dev"].mean()), 3)
                           if len(s0) else float("nan"),
                           n_common_scored=len(s0))
            out.append(rec)
            for side, scores in (("r2", scores_r2), ("rD", scores_rd or {})):
                _common_side(out, rec, scores.get(m), prop, gas, ok_ids,
                             side)
    df = pd.DataFrame(out)
    if "n_common_scored" in df:
        df["n_common_scored"] = df["n_common_scored"].fillna(df["n_common"])
    return df


def _common_side(out, rec, d2, prop, gas, ok_ids, side):
    """One refit side of the common-subset table on the SAME rows."""
    if True:
            if d2 is None:
                return
            g2 = d2[(d2["property"] == prop) & (d2["gas"] == gas)]
            if not len(g2):
                return
            g2 = g2.set_index("row_id")
            s2 = g2.reindex(sorted(ok_ids))
            s2 = s2[s2["status"] == "ok"]
            r2 = dict(rec)
            r2.update(side=side, n_common=len(ok_ids),
                      aad=round(float(s2["dev"].abs().mean()), 3)
                      if len(s2) else float("nan"),
                      bias=round(float(s2["dev"].mean()), 3)
                      if len(s2) else float("nan"),
                      n_ok_full=int((g2["status"] == "ok").sum()),
                      aad_full=round(
                          float(g2[g2["status"] == "ok"]["dev"].abs().mean()),
                          3) if (g2["status"] == "ok").any() else float("nan"))
            # n scored on the intersection may be < n_common if the
            # refit lost rows the published parameters converged on
            r2["n_common_scored"] = len(s2)
            out.append(r2)

