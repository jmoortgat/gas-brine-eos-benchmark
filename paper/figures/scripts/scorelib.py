"""Shared basis for the two cross-property summary figures.

Both express a deviation as a MULTIPLE OF THE MEASURED EXPERIMENTAL
REPRODUCIBILITY of its family. That is the only normalization under
which a 0.6 % brine density and a 7 % gas solubility are comparable
quantities: it asks "how many times the disagreement between
laboratories is this model's error", so 1.0 means indistinguishable
from the data on every property at once.

The floors are NOT a stylistic choice. Solubility (CO2 4.6 %, CH4 7.5 %, means) and water
content (14.4 %, median; GasBrineBench v1.2 reliable points) are the measured cross-source values of the noise
floor analysis. The remaining three are the harness sigma defaults
(bench/core/refit.SIGMA_DEFAULTS), converted to relative where the
scored deviation is relative: rho 0.5 kg/m3 on a ~1050 kg/m3 brine,
phi_osm 0.005 and psat_ratio 0.002 absolute, as those two families are
scored absolutely.

NOTE for the caption: the floors differ in tightness by two orders of
magnitude, so a 12 in the density column does not mean "four times
worse" than a 3 in the solubility column. It means the density data
are twelve times tighter than the best model reaches.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RESULTS = (Path(__file__).resolve().parents[3]
           / "code" / "bench" / "results")

#: (property, gas, column label, reproducibility floor in the units of
#: that family's scored deviation)
TASKS = [
    ("solubility_molality", "co2", r"CO$_2$ solubility", 4.6),
    ("solubility_molality", "ch4", r"CH$_4$ solubility", 7.5),
    ("y_h2o", "co2", r"$y_{\rm H_2O}$ (CO$_2$)", 14.4),
    ("rho", "-", r"brine density", 0.0476),
    ("phi_osm", "-", r"osmotic coef.", 0.005),
    ("psat_ratio", "-", r"$p^{\rm sat}$ ratio", 0.002),
]

#: the ten main-text entrants (2026-10-05: Spycher-Pruess in; ms-eCPA and
#: ms-eCPA+(PR) in the SI)
ORDER = ["duan", "spycher_pruess", "sw_original", "sw_msw", "e_pr_cpa", "epcsaft",
         "esaft_vr_mie", "ecpa_plus_v2"]

#: which comparison_v2 column a ``which`` argument reads: "r2" is the
#: main-text round 2 (uD2, columns rD); "r2sigma" the SI sigma round (u2)
COLTAG = {"pub": "pub", "r2": "rD", "r2sigma": "r2"}

#: coverage at or above which a family counts as "delivered" in the
#: performance profile.  Below it the model answered a subset, and the
#: paper's whole coverage argument says that is not the same result.
COV_MIN = 0.90


def load(which="r2"):
    """{model: [(ratio, coverage), ...]} in TASKS order.

    ``which`` is "pub" (published parameters) or "r2" (round-2
    re-optimization).  ratio is NaN where the model returns nothing.
    """
    col_aad = f"aad_{COLTAG[which]}"
    col_ok = f"n_ok_{COLTAG[which]}"
    d = pd.read_csv(RESULTS / "comparison_one.csv")
    out = {}
    for m in ORDER:
        row = []
        for prop, gas, _, floor in TASKS:
            r = d[(d["model"] == m) & (d["property"] == prop)
                  & (d["gas"] == gas)]
            if not len(r):
                row.append((np.nan, 0.0))
                continue
            aad = float(r[col_aad].iloc[0])
            ntot = float(r["n_rows"].iloc[0])
            cov = float(r[col_ok].iloc[0]) / ntot if ntot else 0.0
            row.append((aad / floor if aad == aad else np.nan, cov))
        out[m] = row
    return out
