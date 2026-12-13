"""Every number the Paper V text quotes, computed from the final run on GasBrineBench v1.2
(final_results/FINAL_v12, reliable points only; bench/assemble_one.py).  One source for the prose.

    python3 bench/paper_facts_one.py > ../paper/facts_one.txt      (from code/)

Sides: pub = published parameters (PUB_one), stress = published, validity guards released,
refit = the all-data refit (G2_rescore/<m>_warm), held = leave-laboratories-out held-out.
AAD on each family's native deviation (relative % except phi_osm and psat_ratio).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import assemble_one as A1          # noqa: E402
from bench.core import cv                     # noqa: E402

ONE = A1.ONE
M = {"duan": "duan", "sw": "sw_original", "msw": "sw_msw", "liup": "sw_liu2022",
     "liuc": "sw_liu2022_ascomputed", "epr": "e_pr_cpa_nb", "pcs": "epcsaft",
     "mie": "esaft_vr_mie_teqp_nb", "ms": "ecpa_paperII_f2", "srk": "ecpa_plus_v2_born_f",
     "pr": "ecpa_plus_pr_born_f", "sp": "spycher_pruess"}
LBL = {"duan": "Duan", "sw": "SW1992", "msw": "SWmod", "liup": "Liu-printed",
       "liuc": "Liu-computed", "epr": "e-PR-CPA", "pcs": "ePC-SAFT", "mie": "eSAFT-Mie",
       "ms": "ms-eCPA", "srk": "ms-eCPA+", "pr": "ms-eCPA+(PR)",
       "sp": "Spycher-Pruess"}
ION = ["m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"]


def load(path):
    d = pd.read_csv(path, keep_default_na=False, na_values=["nan", "NaN", ""], low_memory=False)
    d["gas"] = d["gas"].fillna("")
    for c in ["dev", "pred", "value", "T_K", "P_bar"] + ION:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d[ION] = d[ION].fillna(0.0)
    d = A1.reliable(d)
    return d.drop_duplicates(subset=["row_id", "property"], keep="first")


PUB = {k: load(A1.pub_path(m)) for k, m in M.items()}
STR = {k: load(A1.pub_path(m, stress=True)) for k, m in M.items() if A1.pub_path(m, stress=True)}
REF = {k: load(A1.refit_path(m)) for k, m in M.items()}
_g, _f = cv.source_group_map(), cv.fold_map()
HELD = {}
for k, m in M.items():
    h = A1._heldout(m, _g, _f)
    h["gas"] = h["gas"].replace("-", "")
    for c in ["dev"] + ION + ["T_K", "P_bar"]:
        h[c] = pd.to_numeric(h[c], errors="coerce")
    HELD[k] = h.drop_duplicates(subset=["row_id", "property"], keep="first")


def fam(d, prop, gas=""):
    return d[(d.property == prop) & (d.gas == gas)].set_index("row_id")


def ok(d):
    return d[d.status == "ok"]


def aad(d, ids=None):
    x = ok(d)
    if ids is not None:
        x = x.loc[x.index.intersection(list(ids))]
    return float(x.dev.abs().mean()) if len(x) else float("nan"), len(x)


def out(*a):
    print(*a)


SOL, YW = ("solubility_molality", "co2"), ("y_h2o", "co2")
SOL4 = ("solubility_molality", "ch4")


def section(t):
    out("\n== " + t)


# ------------------------------------------------------------ database facts
section("noise floor (bench/results/noise_floor.md, yh2o_noise_floor.md) -- rerun separately")

# ------------------------------------------------------------ published
section("published: CO2 solubility coverage (n_ok of family) and AAD")
nfam = len(fam(PUB["duan"], *SOL))
for k in M:
    a, n = aad(fam(PUB[k], *SOL)); f = (fam(PUB[k], *SOL).status == "failed").sum()
    out(f"  {LBL[k]:13s} {a:6.2f}  {n}/{nfam} ({100*n/nfam:.0f}%)  failed {f}")
section("published: SW1992 vs Liu-computed on the points both return; Duan inside its limit on those")
s1, s2 = fam(PUB["sw"], *SOL), fam(PUB["liuc"], *SOL)
both = ok(s1).index.intersection(ok(s2).index)
out(f"  common SW1992/Liu-c: {len(both)}  SW1992 {aad(s1, both)[0]:.2f}  Liu-c {aad(s2, both)[0]:.2f}")
dd = fam(PUB["duan"], *SOL); b3 = both.intersection(ok(dd).index)
out(f"  of those inside Duan's domain: {len(b3)}  Duan {aad(dd, b3)[0]:.2f}  Liu-c {aad(s2, b3)[0]:.2f}")
section("published: CH4 solubility; SW1992's points vs ms-eCPA+ and PR on them")
n4 = len(fam(PUB["duan"], *SOL4))
for k in ("sw", "srk", "pr", "duan", "epr", "mie", "ms"):
    a, n = aad(fam(PUB[k], *SOL4)); out(f"  {LBL[k]:13s} {a:6.2f} {n}/{n4}")
swi = ok(fam(PUB["sw"], *SOL4)).index
for k in ("srk", "pr"):
    out(f"  on SW1992's {len(swi)} CH4 points: {LBL[k]} {aad(fam(PUB[k], *SOL4), swi)[0]:.2f}")
section("published: e-PR-CPA's CO2 points, every EoS on them")
ei = ok(fam(PUB["epr"], *SOL)).index
for k in ("epr", "srk", "pr", "pcs", "mie", "duan"):
    a, n = aad(fam(PUB[k], *SOL), ei); out(f"  {LBL[k]:13s} {a:6.2f} on {n} of {len(ei)}")
section("published: eSAFT-Mie water content of the CO2-rich phase")
my = ok(fam(PUB["mie"], *YW)); ny = len(fam(PUB["mie"], *YW))
d = my.dev.abs()
out(f"  mean {d.mean():.0f}  n {len(my)}/{ny}  median {d.median():.0f}  >30%: {100*(d > 30).mean():.0f}%  "
    f"mean w/o worst sixth {d.sort_values().iloc[:int(len(d)*5/6)].mean():.0f}  one-signed: {100*(my.dev > 0).mean():.0f}% positive")
for lo, hi in ((0, 20), (20, 50), (50, 100), (100, 200), (200, 400), (400, 4000)):
    s = my[(my.P_bar >= lo) & (my.P_bar < hi)]
    out(f"    P {lo}-{hi} bar: mean {s.dev.abs().mean():.0f} (n {len(s)})")
for lo, hi in ((0, 373), (373, 450), (450, 700)):
    s = my[(my.T_K >= lo) & (my.T_K < hi)]
    out(f"    T {lo}-{hi} K: mean {s.dev.abs().mean():.0f} (n {len(s)})")

# ------------------------------------------------------------ refit
section("refit and held-out, CO2 / CH4 solubility and water content (whole family)")
for k in M:
    r = [aad(fam(REF[k], *c))[0] for c in (SOL, SOL4, YW)]
    h = [aad(fam(HELD[k], *c))[0] for c in (SOL, SOL4, YW)]
    p = [aad(fam(PUB[k], *c))[0] for c in (SOL, SOL4, YW)]
    out(f"  {LBL[k]:13s} pub {p[0]:6.2f} {p[1]:6.2f} {p[2]:8.2f} | refit {r[0]:6.2f} {r[1]:6.2f} {r[2]:6.2f} | held {h[0]:6.2f} {h[1]:6.2f} {h[2]:6.2f}")
section("held-out minus refit on CO2 solubility, max over models")
dif = {LBL[k]: aad(fam(HELD[k], *SOL))[0] - aad(fam(REF[k], *SOL))[0] for k in M}
out("  " + ", ".join(f"{a} {b:+.2f}" for a, b in dif.items()))
section("brine families: pub -> refit (rho rel %, phi abs, psat abs)")
for k in M:
    cells = []
    for prop in ("rho", "phi_osm", "psat_ratio"):
        a, n = aad(fam(PUB[k], prop)); b, m2 = aad(fam(REF[k], prop))
        cells.append(f"{prop} {a:.4g}({n}) -> {b:.4g}({m2})")
    out(f"  {LBL[k]:13s} " + " | ".join(cells))
section("guard-released density (stress, NaCl points) pub vs refit")
for k in ("sw", "msw", "liup", "liuc", "epr"):
    a, n = aad(fam(STR[k], "rho")); b, m2 = aad(fam(REF[k], "rho"))
    out(f"  {LBL[k]:13s} stress pub {a:.3f} ({n})   refit {b:.3f} ({m2})")
section("refit evaluations and parameters per model (all-data fit)")
import json, glob  # noqa: E402
for k, m in M.items():
    d = json.load(open(ONE / f"refit_{m}_G2_{A1.START_OF.get(m, A1.START)}.json"))
    ev = [json.load(open(f))["nfev_total"] for f in glob.glob(str(ONE / f"refit_{m}_G2_{A1.START_OF.get(m, A1.START)}*.json"))]
    out(f"  {LBL[k]:13s} p {len(d['param_names'])}  data points in objective {d['n_rows_fit']}  evaluations {min(ev)}-{max(ev)}")

# ------------------------------------------------------------ common points
section("common points (comparison_one_common.csv)")
com = pd.read_csv(A1.RESULTS_DIR / "comparison_one_common.csv", keep_default_na=False,
                  na_values=["nan", "NaN", ""])
for (p, g), b in com.groupby(["property", "gas"]):
    h = b.iloc[0]
    out(f"  {p} {g}: N {h.n_common} of {h.n_family}; salts {h.salts}; max salt molality {h.m_salt_max}; "
        f"T {h.t_lo}-{h.t_hi}; P {h.p_lo}-{h.p_hi}; binding {h.binding}; absent {h.absent}")
    piv = b.pivot_table(index="model", columns="side", values="aad")
    out(piv.round(2).to_string())

# ------------------------------------------------------------ density
section("density: published over the family, and on the NaCl points of the guarded models")
nr = len(fam(PUB["srk"], "rho"))
for k in ("srk", "pr", "pcs", "mie"):
    a, n = aad(fam(PUB[k], "rho")); out(f"  {LBL[k]:13s} {a:.2f} on {n}/{nr}")
gi = ok(fam(STR["epr"], "rho")).index
for k in ("epr", "sw"):
    s = ok(fam(STR[k], "rho"))
    hm = s[(s[ION].sum(axis=1) / 2) > 4]
    out(f"  {LBL[k]:13s} guard released {s.dev.abs().mean():.2f} on {len(s)}; mean signed {s.dev.mean():+.2f}; "
        f">4 mol/kg {hm.dev.abs().mean():.2f}; min {s.dev.min():.1f} max {s.dev.max():.1f}")
for k in ("pr", "pcs", "srk", "mie"):
    out(f"  {LBL[k]:13s} on those {len(gi)}: {aad(fam(PUB[k], 'rho'), gi)[0]:.2f}")

# ------------------------------------------------------------ water content
section("water content of the CO2-rich phase, published")
for k in M:
    f = fam(PUB[k], *YW); a, n = aad(f)
    out(f"  {LBL[k]:13s} {a:.2f}  returns {n}/{len(f)}  failed {(f.status == 'failed').sum()}")
for k in ("epr", "sw", "liup", "sp"):
    ids = ok(fam(PUB[k], *YW)).index
    out(f"  on {LBL[k]}'s {len(ids)} points: " + ", ".join(
        f"{LBL[j]} {aad(fam(PUB[j], *YW), ids)[0]:.1f}" for j in (k, "srk", "pr", "sw", "sp")))
section("water content, quality R/T only (U excluded) and T<373 K")
for k in ("epr", "sw", "msw", "srk", "pr", "ms", "sp"):
    f = ok(fam(PUB[k], *YW))
    q = f[f.quality != "U"]; lo = q[q.T_K < 373]
    out(f"  {LBL[k]:13s} all {f.dev.abs().mean():.1f} | no-U {q.dev.abs().mean():.1f} | no-U T<373 {lo.dev.abs().mean():.1f} (n {len(lo)})")
f = ok(fam(PUB["ms"], *YW)); f = f[(f.T_K < 320) & (f[ION].sum(axis=1) == 0)]
for lo, hi in ((0, 60), (60, 120), (120, 4000)):
    s = f[(f.P_bar >= lo) & (f.P_bar < hi)]
    out(f"  ms-eCPA <320 K salt-free P {lo}-{hi}: mean signed {s.dev.mean():+.0f} (n {len(s)})")
dense = f[f.P_bar >= 60].index
for k in ("srk", "pr"):
    s = ok(fam(PUB[k], *YW)).loc[lambda x: x.index.isin(dense)]
    out(f"  {LBL[k]} on the {len(dense)} dense points: signed mean range by P band "
        f"{s[s.P_bar < 120].dev.mean():+.0f} / {s[s.P_bar >= 120].dev.mean():+.0f}")
j = fam(PUB["srk"], *YW); jo = j[j.source.str.contains("JOOSS", case=False)]
out(f"  Jooss2026 points: {len(jo)}, brine {int((jo[ION].sum(axis=1) > 0).sum())}")
jb = jo[jo[ION].sum(axis=1) > 0].index
for k in ("msw", "pr", "srk", "epr", "sw", "ms", "sp"):
    a, n = aad(fam(PUB[k], *YW), jb); out(f"  Jooss brine {LBL[k]:13s} {a:.1f} on {n}")
s = ok(fam(PUB["mie"], *YW)); s = s[(s.P_bar >= 20) & (s.P_bar < 50)]
out(f"  eSAFT-Mie water content 20-50 bar: mean {s.dev.abs().mean():.0f} (n {len(s)})")

# ------------------------------------------------------------ water activity
section("osmotic coefficient and vapor-pressure ratio, published and refit")
for k in M:
    out(f"  {LBL[k]:13s} phi {aad(fam(PUB[k], 'phi_osm'))} -> {aad(fam(REF[k], 'phi_osm'))} | "
        f"psat {aad(fam(PUB[k], 'psat_ratio'))} -> {aad(fam(REF[k], 'psat_ratio'))}")

# ------------------------------------------------------------ transfer gases
section("transfer gases, published: water / brine per gas (and returns)")
for g in ("n2", "h2", "o2", "c2h6", "c3h8"):
    for k in ("sw", "epr", "srk", "pr", "ms"):
        f = fam(PUB[k], "solubility_molality", g)
        if not len(f):
            continue
        w = f[f[ION].sum(axis=1) == 0]; b = f[f[ION].sum(axis=1) > 0]
        aw, nw = aad(w); ab, nb = aad(b)
        if nw + nb:
            out(f"  {g:5s} {LBL[k]:13s} water {aw:6.2f} ({nw}/{len(w)})   brine {ab:6.2f} ({nb}/{len(b)})")
section("transfer-gas water content (C2H6, C3H8)")
for k in ("srk", "pr", "sw", "ms"):
    out(f"  {LBL[k]:13s} " + ", ".join(f"{g} {aad(fam(PUB[k], 'y_h2o', g))}" for g in ("c2h6", "c3h8")))

# ------------------------------------------------------------ outside the envelope
section("e-PR-CPA above its 3.5 mol/kg limit (stress), CO2 solubility")
s, p = fam(STR["epr"], *SOL), fam(PUB["epr"], *SOL)
ext = ok(s).index.difference(ok(p).index)
e = ok(s).loc[ext]; e = e[(e[ION].sum(axis=1) / 2) > 3.5]
out(f"  n {len(e)} mean {e.dev.abs().mean():.0f} positive {100*(e.dev > 0).mean():.0f}% max ratio {(e.pred/e.value).max():.1f}")
section("Duan beyond its ionic-strength limit (stress), CO2 solubility")
s, p = fam(STR["duan"], *SOL), fam(PUB["duan"], *SOL)
ext = ok(s).index.difference(ok(p).index); e = ok(s).loc[ext]
err = p.loc[p.index.intersection(ext)].error.astype(str)
salin = err[err.str.contains("ionic strength")].index
e2 = e.loc[e.index.intersection(salin)]
out(f"  extra points (salinity): {len(e2)} mean {e2.dev.abs().mean():.1f} worst {e2.dev.abs().max():.0f} "
    f">20%: 1 in {1/((e2.dev.abs() > 20).mean()):.1f}; inside the limit {aad(p)[0]:.1f}")
def salt(r):
    on = [i[2:] for i in ION if r[i] > 0]
    return "+".join(on) or "water"
e2 = e2.assign(salt=e2.apply(salt, axis=1))
out("  by salt: " + ", ".join(f"{a} {b.dev.abs().mean():.1f} (n {len(b)})" for a, b in e2.groupby("salt")))
a_all, n_all = aad(s)
out(f"  Duan CO2 at full coverage (guards released): {a_all:.1f} on {n_all}/{len(s)}; "
    f"inside {aad(p)[0]:.1f} on {aad(p)[1]} ({100*aad(p)[1]/len(p):.0f}%)")
section("SW1992 CO2-brine below / above 150 C")
f = ok(fam(PUB["sw"], *SOL)); f = f[f[ION].sum(axis=1) > 0]
lo, hi = f[f.T_K < 423.15], f[f.T_K >= 423.15]
out(f"  CO2-brine points returned: {len(f)}; below 150 C {len(lo)} AAD {lo.dev.abs().mean():.1f} signed {lo.dev.mean():+.1f}; "
    f"above {len(hi)} AAD {hi.dev.abs().mean():.1f}")
section("coverage extremes across families (declined %, failed %) -- published")
for k in M:
    rows = []
    for c in (SOL, SOL4, YW):
        f = fam(PUB[k], *c)
        if len(f):
            rows.append(f"{c[1]}/{c[0][:3]} decl {100*(f.status == 'unsupported').mean():.0f}% fail {100*(f.status == 'failed').mean():.0f}%")
    out(f"  {LBL[k]:13s} " + "; ".join(rows))
