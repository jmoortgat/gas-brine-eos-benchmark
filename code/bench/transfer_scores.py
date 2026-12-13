"""Per-data-point scores of the transfer gases (N2, H2, O2, C2H6, C3H8) on one footing for the
paper's Table S9 and Figure 7: published parameters, the all-data fit (re-optimized), and
held-out laboratories.

Held-out scores come from the fold fits of the final run, as for CO2 and CH4: every data point
is predicted by the fit from which its laboratory was excluded.  SW-92 and e-PR-CPA fit their
transfer-gas parameters in every fold.  ms-eCPA+ and ms-eCPA+(PR) fitted their water-gas kij(T)
of these gases (and ms-eCPA+ the O2 salting factor) to all laboratories before the
cross-validation; their held-out scores are those of bench/transfer_heldout.py, which re-fits
them inside each fold.  ms-eCPA (SI) takes its
transfer-gas parameters from Papers II/III, which were not fitted to this database.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from bench import assemble_one as A
from bench.core import cv

GASES = ("n2", "h2", "o2", "c2h6", "c3h8")
ION = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]
_HELD = {}


def _salts(d):
    lab = {"m_Na": "Na", "m_Cl": "Cl", "m_K": "K", "m_Ca": "Ca", "m_Mg": "Mg", "m_SO4": "SO4"}
    m = d[ION].apply(pd.to_numeric, errors="coerce").fillna(0.0) > 0
    s = m.apply(lambda r: "+".join(lab[c] for c in ION if r[c]), axis=1)
    return s.replace("", "none")


def _finish(d):
    d = d[d["gas"].isin(GASES)].copy()
    for c in ("T_K", "P_bar", "value", "pred", "dev") + tuple(ION):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


def scores(entrant, which):
    """Transfer-gas rows of ``entrant`` (final-run name) for which = 'pub' | 'refit' | 'held'."""
    if which == "pub":
        return _finish(A._load(A.pub_path(entrant)))
    if which == "refit":
        return _finish(A._load(A.refit_path(entrant)))
    if entrant not in _HELD:
        if entrant in ("ecpa_plus_v2_born_f", "ecpa_plus_pr_born_f"):
            d = pd.read_csv(A.ONE / f"transfer_heldout_{entrant}.csv")
            d["status"] = np.where(np.isfinite(d["pred"]), "ok", "failed")
            d["salts"] = _salts(d)
            # a point the model has no parameters for (H2 in KCl) is 'unsupported' in the
            # all-data score file; carry that over instead of counting it as a failure
            r = _finish(A._load(A.refit_path(entrant)))
            key = ["source", "gas", "property", "T_K", "P_bar", "value"] + ION
            uns = r.loc[r["status"] == "unsupported", key].assign(_uns=True)
            d = d.merge(uns, on=key, how="left")
            d.loc[d["_uns"].eq(True) & ~np.isfinite(d["pred"]), "status"] = "unsupported"
            d = d.drop(columns="_uns")
        else:
            d = A._heldout(entrant, cv.source_group_map(), cv.fold_map())
        _HELD[entrant] = _finish(d)
    return _HELD[entrant]
