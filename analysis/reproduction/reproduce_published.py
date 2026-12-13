"""Reproduction of published model values by our implementations.

Run with the system interpreter (the one that scores the Duan, Spycher-Pruess,
Soreide-Whitson and e-PR-CPA models; code/bench/REPRODUCE.md, Sec. 0):

    PYTHONPATH=<repo>/code python3 analysis/reproduction/reproduce_published.py

Code: the benchmark code of this repository, which includes the correction of
the Duan-Mao CH4 code (eq. (5) of Duan and Mao, 2006).

Writes, next to this script:
    points_published.csv   one line per published value: ours, deviation
    summary_published.csv  one line per check: N, mean and max |deviation|

Published values are read from the source PDFs (pdf_tables.py) or, for short
tables and figure readings, typed below with the page/table they come from.
The three articles are not distributed with this repository: put your own copies
in the folder named by the environment variable PUBLISHED_PDF_DIR, as
DuanSun2003.pdf (Chem. Geol. 193, 257-271), DuanMao2006_CH4.pdf (Geochim.
Cosmochim. Acta 70, 3369-3386) and Chabab2020_H2.pdf (Int. J. Hydrogen Energy
45, 32206-32220).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pdf_tables import grid_table, layout_lines  # noqa: E402

from bench.core.conventions import molality_to_xc_saltfree  # noqa: E402
from bench.models import get_model  # noqa: E402

import os  # noqa: E402
PDF_DIR = Path(os.environ.get("PUBLISHED_PDF_DIR", HERE / "pdfs"))
PDF_DS2003 = PDF_DIR / "DuanSun2003.pdf"
PDF_DM2006 = PDF_DIR / "DuanMao2006_CH4.pdf"
PDF_CH2020 = PDF_DIR / "Chabab2020_H2.pdf"
HDR_T = r"\b(?:2[5-9]\d|[3-5]\d\d)\.15\b"

ROWS = []


def nacl(m):
    return [m, m, 0.0, 0.0, 0.0, 0.0]


def add(model, check, quantity, source, locator, basis, T, P, m, pub, ours,
        kind="rel%"):
    if ours is None or (isinstance(ours, float) and not math.isfinite(ours)):
        dev = np.nan
    elif kind == "rel%":
        dev = 100.0 * (ours / pub - 1.0)
    else:
        dev = ours - pub
    ROWS.append(dict(model=model, check=check, quantity=quantity, source=source,
                     locator=locator, basis=basis, T_K=T, P_bar=P, m_salt=m,
                     published=pub, ours=ours, dev=dev, dev_kind=kind))


def safe(f, *a):
    try:
        return float(f(*a))
    except Exception:  # noqa: BLE001 -- recorded as not evaluated
        return np.nan


# ----------------------------------------------------------- Duan-Sun (CO2)
def duan_sun():
    ds = get_model("duan")
    L = layout_lines(PDF_DS2003)
    salt = {3: 0.0, 4: 1.0, 5: 2.0, 6: 4.0}
    for t, m in salt.items():
        stop = r"^\s*Table %d\s*$" % (t + 1)
        for _, P, T, v in grid_table(L, r"^\s*Table %d\s*$" % t, HDR_T, stop_re=stop):
            ours = safe(ds.solubility, "co2", T, P, nacl(m))
            # Table 4, 333.15 K, 400 bar is published as 1.8127; its
            # neighbours (300 and 500 bar: 1.1717 and 1.2028) show a misprint.
            chk = "DS2003_T3-6"
            if t == 4 and T == 333.15 and P == 400.0:
                chk = "DS2003_misprint"
            add("Duan-Sun", chk, "CO2 solubility [mol/kg]", "DuanSun2003",
                f"Table {t}", "model values", T, P, m, v, ours)


# ----------------------------------------------------------- Duan-Mao (CH4)
def duan_mao():
    dm = get_model("duan")
    L = layout_lines(PDF_DM2006)
    salt = {4: 0.0, 5: 1.0, 6: 2.0, 7: 4.0, 8: 6.0}
    for t, m in salt.items():
        stop = (r"^\s*Table %d\s*$" % (t + 1)) if t < 8 else r"solutions can also be derived"
        for _, P, T, v in grid_table(L, r"^\s*Table %d\s*$" % t, HDR_T, stop_re=stop):
            ours = safe(dm.solubility, "ch4", T, P, nacl(m))
            add("Duan-Mao", "DM2006_T4-8", "CH4 solubility [mol/kg]", "DuanMao2006",
                f"Table {t}", "model values", T, P, m, v, ours)


# ----------------------------------------------------------- Spycher-Pruess
def spycher_pruess():
    from bench.models.correlations.spycher_pruess import (
        _LOGK_CO2G_LO, _LOGK_CO2L_LO, _LOGK_H2O_LO, _poly)
    # Spycher, Pruess and Ennis-King (2003), Table 2: log K0 at 1 bar
    # (verified in SPYCHER (2003).pdf, Table 2, "This study" rows).
    tC = (15, 25, 31, 40, 50, 75, 100)
    tab = {"H2O": (_LOGK_H2O_LO, (-1.768, -1.499, -1.348, -1.133, -0.910, -0.417, -0.006)),
           "CO2(g)": (_LOGK_CO2G_LO, (1.372, 1.481, 1.541, 1.623, 1.705, 1.861, 1.948)),
           "CO2(l)": (_LOGK_CO2L_LO, (1.362, 1.477, 1.541))}
    for sp, (coef, vals) in tab.items():
        for t, v in zip(tC, vals):
            add("Spycher-Pruess", "SP2003_T2_logK", f"log K0 {sp}", "SpycherEnnisKing2003",
                "Table 2", "model values", t + 273.15, 1.0, 0.0, v, float(_poly(coef, t)),
                kind="abs")
    # Spycher and Pruess (2010), Figure 7, 300 bar panel "H2O in CO2 phase":
    # water content [mol %] read off the plot.
    sp = get_model("spycher_pruess")
    for T, m, ref in ((423.15, 0.0, 5.5), (473.15, 0.0, 14.0), (523.15, 0.0, 28.0),
                      (548.15, 0.0, 38.0), (573.15, 0.0, 49.0), (573.15, 6.0, 39.0)):
        ours = 100.0 * safe(sp.y_h2o, "co2", T, 300.0, nacl(m))
        add("Spycher-Pruess", "SP2010_F7_yH2O", "water content of CO2-rich phase [mol %]",
            "SpycherPruess2010", "Figure 7", "figure reading", T, 300.0, m, ref, ours,
            kind="abs")


# ----------------------------------------------------------- Soreide-Whitson
# Chabab et al. (2019), Table 2 (HAL author version, identical numbering):
# (m, T, P, x_exp, x m-SW, x e-PR-CPA, x DUAN), salt-free mole fractions.
CHABAB2019_T2 = [
    (1.13, 372.33, 31.148, 0.00390, 0.00414, 0.00418, 0.00445),
    (1.13, 372.31, 60.500, 0.00750, 0.00755, 0.00755, 0.00784),
    (1.13, 372.29, 108.840, 0.01130, 0.01190, 0.01174, 0.01183),
    (1.13, 372.29, 151.920, 0.01360, 0.01461, 0.01428, 0.01411),
    (1.13, 372.25, 191.980, 0.01570, 0.01644, 0.01595, 0.01550),
    (1.13, 323.02, 53.450, 0.01030, 0.01088, 0.01122, 0.01145),
    (1.13, 322.97, 75.550, 0.01290, 0.01384, 0.01414, 0.01418),
    (1.13, 323.03, 100.350, 0.01510, 0.01591, 0.01611, 0.01618),
    (1.13, 323.04, 145.080, 0.01700, 0.01756, 0.01761, 0.01709),
    (1.00, 373.38, 16.983, 0.00237, 0.00230, 0.00233, 0.00254),
    (1.00, 373.37, 32.527, 0.00426, 0.00436, 0.00440, 0.00470),
    (1.00, 373.41, 68.182, 0.00833, 0.00847, 0.00843, 0.00874),
    (3.01, 342.82, 30.391, 0.00441, 0.00405, 0.00421, 0.00419),
    (3.01, 342.81, 72.559, 0.00880, 0.00829, 0.00840, 0.00811),
    (3.01, 342.82, 100.910, 0.01057, 0.01021, 0.01023, 0.00978),
    (3.01, 372.39, 25.556, 0.00292, 0.00264, 0.00276, 0.00277),
    (3.01, 372.42, 71.417, 0.00707, 0.00661, 0.00676, 0.00654),
    (3.01, 372.41, 100.517, 0.00878, 0.00854, 0.00864, 0.00826),
    (3.01, 372.43, 152.433, 0.01141, 0.01102, 0.01100, 0.01034),
    (3.01, 372.45, 199.597, 0.01258, 0.01254, 0.01242, 0.01152),
    (3.01, 372.45, 229.817, 0.01337, 0.01330, 0.01312, 0.01215),
]


def soreide_whitson():
    import CoolProp.CoolProp as CP
    # SW-92 eq. (9): "For water the PR EOS modified with eqn. (9) predicts
    # vapor pressure within 0.2% error from 15 to 325 C" (Soreide and
    # Whitson 1992, p. 221). Published quantity: the stated error bound.
    sw = get_model("sw_original")
    for tC in (15, 25, 50, 75, 100, 125, 150, 200, 250, 300, 325):
        T = tC + 273.15
        p_iapws = CP.PropsSI("P", "T", T, "Q", 0, "Water") / 1e5
        ours = safe(sw.psat_brine, T, [0.0] * 6)
        add("SW-92", "SW92_psat_water", "water vapor pressure [bar] vs IAPWS-95",
            "Soreide1992", "text below eq. 9 (0.2 %)", "stated accuracy", T,
            p_iapws, 0.0, p_iapws, ours)
    # SW-92 eq. (13) with 0.025587 against Figure 6 (4 mol/kg curve), read
    # off the plot (code/tests/test_soreide_whitson.py).
    for T, ref in ((298.15, -0.51), (398.15, -0.10)):
        ours = safe(sw._kij_aq, "n2", T, 4.0)
        add("SW-92", "SW92_F6_kij_N2", "aqueous k_ij, N2-brine", "Soreide1992",
            "Figure 6", "figure reading", T, np.nan, 4.0, ref, ours, kind="abs")
    # SW-C19: Chabab et al. (2019) Table 2, m-SW column.
    msw = get_model("sw_msw")
    for m, T, P, xe, xs, xe_pr, xd in CHABAB2019_T2:
        ours = molality_to_xc_saltfree(safe(msw.solubility, "co2", T, P, nacl(m)))
        add("SW-C19", "C19_T2_mSW", "CO2 mole fraction, salt-free", "Chabab2019",
            "Table 2", "model values", T, P, m, xs, ours)
    # SW-L22: Liu et al. (2022) Tables A1-A10 ('cal' column), 206 values,
    # transcribed in bench/models/soreide_whitson/liu2022_appendix.py.
    from bench.models.soreide_whitson.liu2022_appendix import LIU_A
    for name, chk in (("sw_liu2022_ascomputed", "L22_A_recovered"),
                      ("sw_liu2022", "L22_A_published_coefs")):
        mod = get_model(name)
        for (T, cs, P_MPa, x_exp, x_cal, ad) in LIU_A:
            ours = molality_to_xc_saltfree(safe(mod.solubility, "co2", T, P_MPa * 10.0, nacl(cs)))
            # A printed 'cal' value is internally inconsistent when neither
            # x_exp (1 +/- AD/100) is within 1 % of it (printed AD column).
            consistent = min(abs(x_exp * (1 + sg * ad / 100.0) / x_cal - 1.0)
                             for sg in (1, -1)) < 0.01
            add("SW-L22", chk if consistent else chk + "_ADinconsistent",
                "CO2 mole fraction, salt-free", "Liu2022",
                "Tables A1-A10", "model values", T, P_MPa * 10.0, cs, x_cal, ours)


# ----------------------------------------------------------- e-PR-CPA
def e_pr_cpa():
    epr = get_model("e_pr_cpa_nb")
    epr.stress = True   # release the 3.5 mol/kg policy guard to show the deviation
    for m, T, P, xe, xs, xe_pr, xd in CHABAB2019_T2:
        ours = molality_to_xc_saltfree(safe(epr.solubility, "co2", T, P, nacl(m)))
        chk = "C19_T2_ePRCPA_1m" if m < 2 else "C19_T2_ePRCPA_3m"
        add("e-PR-CPA", chk, "CO2 mole fraction, salt-free", "Chabab2019",
            "Table 2", "model values", T, P, m, xe_pr, ours)
    # Chabab et al. (2020) Table 8: x_H2 (salt-free) by e-PR-CPA.
    L = layout_lines(PDF_CH2020)
    t8 = grid_table(L, r"Table 8 : Calculated solubility", r"(?<![\d.])(?:5|10|15|20|25|50|75|100|200|300|400)(?![\d.])",
                    row_re=r"\s*(\d{3}\.\d{2})\s+", min_cols=11,
                    section_re=r"m = (\d) mol/kgw", stop_re=r"^\s*\(a\)")
    for sec, T, P, v in t8:
        m = float(sec)
        ours = molality_to_xc_saltfree(safe(epr.solubility, "h2", T, P, nacl(m)))
        add("e-PR-CPA", f"C20_T8_xH2_{int(m)}m", "H2 mole fraction, salt-free", "Chabab2020",
            "Table 8", "model values", T, P, m, v, ours)
    # Chabab et al. (2020) Table 6: y_H2O in the H2-rich phase, pure water.
    t6 = grid_table(L, r"Table 6 : H2\+H2O binary system", HDR_T,
                    row_re=r"\s*(\d{1,3})\s{2,}", min_cols=6, stop_re=r"^\s*\(a\)")
    for _, P, T, v in t6:
        ours = safe(epr.y_h2o, "h2", T, P, [0.0] * 6)
        add("e-PR-CPA", "C20_T6_yH2O", "water content of H2-rich phase", "Chabab2020",
            "Table 6", "model values", T, P, 0.0, v, ours)
    # Chabab et al. (2019) Figure 5: osmotic coefficient of NaCl(aq) at
    # 298 K read off the published curve (SI Section S4.2).
    for m, ref in ((0.5, 0.92), (1.0, 0.94), (3.0, 1.05)):
        ours = safe(epr.phi_osm, 298.15, 1.01325, nacl(m))
        add("e-PR-CPA", "C19_F5_phi", "osmotic coefficient", "Chabab2019",
            "Figure 5", "figure reading", 298.15, 1.01325, m, ref, ours)


def summarize(d):
    g = []
    for chk, s in d.groupby("check", sort=False):
        ok = s.dropna(subset=["dev"])
        a = ok["dev"].abs()
        g.append(dict(model=s.model.iloc[0], check=chk, quantity=s.quantity.iloc[0],
                      source=s.source.iloc[0], locator=s.locator.iloc[0],
                      basis=s.basis.iloc[0], dev_kind=s.dev_kind.iloc[0],
                      n_published=len(s), n_evaluated=len(ok),
                      T_min=s.T_K.min(), T_max=s.T_K.max(),
                      m_min=s.m_salt.min(), m_max=s.m_salt.max(),
                      mean_abs_dev=a.mean() if len(a) else np.nan,
                      median_abs_dev=a.median() if len(a) else np.nan,
                      max_abs_dev=a.max() if len(a) else np.nan,
                      mean_dev=ok["dev"].mean() if len(a) else np.nan))
    return pd.DataFrame(g)


def main():
    for f in (duan_sun, duan_mao, spycher_pruess, soreide_whitson, e_pr_cpa):
        f()
        print(f.__name__, len(ROWS), flush=True)
    d = pd.DataFrame(ROWS)
    d.to_csv(HERE / "points_published.csv", index=False)
    s = summarize(d)
    s.to_csv(HERE / "summary_published.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(s[["model", "check", "n_published", "n_evaluated", "mean_abs_dev",
                 "max_abs_dev", "mean_dev", "dev_kind"]].to_string())


if __name__ == "__main__":
    main()
