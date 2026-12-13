#!/usr/bin/env python3
"""Tables of the re-fitted parameters of every benchmarked model (SI section
"Re-fitted parameters", label sec:si:refitparams).

For each model it reads the all-data fit (not the ten fold fits):
  final_results/FINAL_v12/refit_<entrant>_G2_<start>.json
(for the Duan correlations, the fit after the correction of the Duan-Mao CH4 code)
and the bracket [lo, hi] of every parameter from the model's own declaration
(bench free_param_spec(), queried in a separate process per model because the
two ms-eCPA+ entrants cannot share one process). Each bracket is checked
against the fit's scaled vector: x_best = lo + (z_best - 1)(hi - lo).

Writes
  <outdir>/tables/tab_si_refitparams_<model>.tex   longtable rows (header,
      \\endhead, body); caption, label and column spec are in SI.tex
  analysis/refitparams/out/refit_params_<model>.json and .csv
      full double precision, bench parameter names and units, published value,
      re-fitted value, bracket, symbol and unit as tabulated
usage: python3 make_refit_param_tables.py [outdir]   (default: ./scratch_out)
Table values: 6 significant digits (brackets 4).
"""
import csv
import json
import math
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]                      # repository root
CODE = ROOT / "code"
FINAL = ROOT / "final_results" / "FINAL_v12"
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "scratch_out"
DATA_OUT = HERE / "out"
SIG, SIG_BR = 6, 4

# key: (entrant, fit json, table?)
MODELS = {
    "duan": ("duan", FINAL / "refit_duan_G2_warm.json", True),
    "spycherpruess": ("spycher_pruess", FINAL / "refit_spycher_pruess_G2_pub.json", True),
    "sw92": ("sw_original", FINAL / "refit_sw_original_G2_warm.json", True),
    "swc19": ("sw_msw", FINAL / "refit_sw_msw_G2_warm.json", True),
    "swl22": ("sw_liu2022_ascomputed", FINAL / "refit_sw_liu2022_ascomputed_G2_warm.json", True),
    "eprcpa": ("e_pr_cpa_nb", FINAL / "refit_e_pr_cpa_nb_G2_warm.json", True),
    "epcsaft": ("epcsaft", FINAL / "refit_epcsaft_G2_warm.json", True),
    "esaftvrmie": ("esaft_vr_mie_teqp_nb", FINAL / "refit_esaft_vr_mie_teqp_nb_G2_warm.json", True),
    "msecpaplus": ("ecpa_plus_v2_born_f", FINAL / "refit_ecpa_plus_v2_born_f_G2_warm.json", True),
    # machine-readable only (scored in SI Table S3, no table here)
    "msecpaplus_pr": ("ecpa_plus_pr_born_f", FINAL / "refit_ecpa_plus_pr_born_f_G2_warm.json", False),
}
# ms-eCPA+: the fit is its only parameter set (no "published" column)
NO_PUBLISHED = {"msecpaplus", "msecpaplus_pr"}

SPEC_SNIPPET = r"""
import sys, json; sys.path.insert(0, sys.argv[1])
from bench.core.refit import resolve_model
p = resolve_model(sys.argv[2])
print(json.dumps([dict(name=s.name, published=s.published, lo=s.lo, hi=s.hi,
                       unit=s.unit, note=s.note) for s in p.free_param_spec()]))
"""

CE = {"Na": r"\ce{Na+}", "Cl": r"\ce{Cl-}", "K": r"\ce{K+}", "Ca": r"\ce{Ca^{2+}}",
      "Mg": r"\ce{Mg^{2+}}", "SO4": r"\ce{SO4^{2-}}", "co2": r"\ce{CO2}", "ch4": r"\ce{CH4}",
      "h2": r"\ce{H2}", "o2": r"\ce{O2}", "n2": r"\ce{N2}", "c2h6": r"\ce{C2H6}",
      "c3h8": r"\ce{C3H8}"}
D = "--"   # dimensionless


def sym(model, n):
    """(group, symbol, unit, scale) of bench parameter n as tabulated."""
    if model == "duan":
        gas, k = n.split(":")
        if k == "so4_coeff":
            return (r"\ce{CO2} \citep{DuanSun2003,Duan2006}",
                    r"$c_{\ce{SO4}}$", D, 1)
        if k == "lam_so4":
            return (r"\ce{CH4} \citep{DuanMao2006}", r"$\lambda_{\ce{CH4}-\ce{SO4}}$", D, 1)
        par, c = k.split("_")
        name = {("co2", "lam"): r"\lambda_{\ce{CO2}-\ce{Na}}",
                ("co2", "zeta"): r"\zeta_{\ce{CO2}-\ce{Na}-\ce{Cl}}",
                ("ch4", "lam"): r"\lambda_{\ce{CH4}-\ce{Na}}",
                ("ch4", "xi"): r"\xi_{\ce{CH4}-\ce{Na}-\ce{Cl}}"}[(gas, par)]
        grp = (r"\ce{CO2} \citep{DuanSun2003,Duan2006}" if gas == "co2"
               else r"\ce{CH4} \citep{DuanMao2006}")
        return grp, f"${name}$, $c_{{{c[1:]}}}$", D, 1
    if model == "spycherpruess":
        par, c = n.split("_")
        i = int(c[1:])
        unit = {1: r"K$^{-1}$", 2: "K", 3: r"K$^2$"}[i]
        return None, f"${{\\{ 'lambda' if par == 'lam' else 'xi'}}}$, $c_{i}$", unit, 1
    if model == "sw92":
        m = {"sw_co2_a1": "a_1", "sw_co2_s1": "s_1", "sw_co2_e1": "e_1", "sw_co2_a2": "a_2",
             "sw_co2_s2": "s_2", "sw_co2_e2": "e_2", "sw_co2_a3": "a_3", "sw_co2_b3": "b_3"}
        if n in m:
            return r"\ce{CO2}, $k^{\rm AQ}$ (eq.~14)", f"${m[n]}$", D, 1
        m = {"sw_hc_alpha0_c": r"c_{\alpha_0}", "sw_hc_alpha1": r"\alpha_1",
             "sw_hc_alpha2": r"\alpha_2", "sw_hc_A0_c0": "A_{0,0}", "sw_hc_A0_c1": "A_{0,1}",
             "sw_hc_A1_c0": "A_{1,0}", "sw_hc_A1_c1": "A_{1,1}", "sw_hc_A2_c0": "A_{2,0}",
             "sw_hc_A2_c1": "A_{2,1}"}
        if n in m:
            return r"hydrocarbons, $k^{\rm AQ}$ (eqs.~11--12)", f"${m[n]}$", D, 1
        m = {"sw_n2_a1": "a_1", "sw_n2_s1": "s_1", "sw_n2_a2": "a_2", "sw_n2_s2": "s_2",
             "sw_n2_e": "e"}
        if n in m:
            return r"\ce{N2}, $k^{\rm AQ}$ (eq.~13)", f"${m[n]}$", D, 1
        g = n.split("_", 1)[1]
        return r"$k^{\rm NA}$ (Table~5)", f"$k^{{\\rm NA}}$, {CE[g]}", D, 1
    if model == "swc19":
        if n.startswith("msw_kna"):
            return (r"$k^{\rm NA}$ (eq.~5)",
                    r"$g$ [K$^{-1}$]" if n.endswith("slope") else "$h$",
                    D, 1)  # unit of g in its label: no Unit column for this table
        return r"$k^{\rm AQ}$ (eq.~6)", f"${n.split('_')[1]}$", D, 1
    if model == "swl22":
        if n == "kna_co2":
            return None, r"$k^{\rm NA}$, \ce{CO2}", D, 1
        return None, f"${n.split('_')[1]}$", D, 1
    if model == "eprcpa":
        if n.startswith("kij."):
            pair, k = n.split(".")[1:]
            g, ion = pair.split("_")
            s = f"$k_{{{CE[g][4:-1]}-{CE[ion][4:-1]}}}$"
            s = f"{CE[g]}--{CE[ion]}, " + ("slope" if k == "slope" else "intercept")
            return (r"gas--ion $k_{ij} = k^{(1)}_{ij}\,m_s + k^{(0)}_{ij}$",
                    s + (r", $k^{(1)}_{ij}$" if k == "slope" else r", $k^{(0)}_{ij}$"),
                    r"kg\,mol$^{-1}$" if k == "slope" else D, 1)
        ion, k = n.split(".")
        s = {"m": "$m$", "a0": "$a_0$", "sigma_A": r"$\sigma$"}[k]
        u = {"m": D, "a0": r"Pa\,m$^6$\,mol$^{-2}$", "sigma_A": r"\AA"}[k]
        return "ion parameters", f"{CE[ion]}, {s}", u, 1
    if model == "epcsaft":
        pair, k = n.split(".")
        other = pair.split("_")[1]
        lab = "water" if other == "w" else CE[other]
        if k == "a":
            return None, f"\\ce{{CO2}}--{lab}, $k_{{ij,298.15}}$", D, 1
        return None, f"\\ce{{CO2}}--{lab}, $k_{{ij,T}}$", r"K$^{-1}$", 1
    if model == "esaftvrmie":
        if n == "Kab_h2o_co2":
            return r"water--\ce{CO2}", r"$K^{\rm HB}_{\ce{H2O}-\ce{CO2}}$", r"\AA$^3$", 1
        if n == "kij0_h2o_co2":
            return r"water--\ce{CO2}", r"$k_{\ce{H2O}-\ce{CO2}}$", D, 1
        k, ion = n.rsplit("_", 1)
        s = {"sigma": r"$\sigma_i$", "eps0_wi": r"$\varepsilon_{0,wi}/k_B$",
             "eps1_wi": r"$\varepsilon_{1,wi}$", "eps_co2": r"$\varepsilon_{\ce{CO2},i}/k_B$",
             "eps_ch4": r"$\varepsilon_{\ce{CH4},i}/k_B$"}[k]
        return "ion parameters", f"{CE[ion]}, {s}", r"\AA" if k == "sigma" else "K", 1
    if model.startswith("msecpaplus"):
        ION = lambda s: CE[s]
        if n.startswith("sig_"):
            return "water--ion", f"{ION(n[4:])}, $\\sigma_i$", r"\AA", 1
        if n.startswith("Rb_"):
            return "water--ion", f"{ION(n[3:])}, $R_{{B,i}}$ (298.15\\,K)", r"\AA", 1
        if n.startswith("dU_") and n.endswith("_kK"):
            return "water--ion", f"{ION(n[3:-3])}, $\\Delta U_{{wi}}/R$", "K", 1000
        if n.startswith("BPen_"):
            return "water--ion", f"{ION(n[5:])}, $B^\\Upsilon_i$", r"cm$^3$\,mol$^{-1}$", 1
        if n == "alpha0_Mg":
            return ("water--ion", r"\ce{Mg^{2+}}, $\alpha_0$",
                    r"$10^{-40}$\,C$^2$\,m$^2$\,J$^{-1}$", 1)
        if n == "s_hyd":
            return "water--ion", "$s$", D, 1
        if n.startswith("alfa_"):
            return "water--ion", f"$\\alpha_{{w\\ce{{{n.split('_')[1]}}}}}$", "K", 1
        if n.startswith("Talfa_"):
            return "water--ion", f"$T^\\alpha_{{w\\ce{{{n.split('_')[1]}}}}}$", "K", 1
        if n[:2] in ("A_", "B_") and n.endswith("_kJ"):
            ab, g, ion = n[:-3].split("_")
            return ("gas--ion", f"{CE[g]}--{ION(ion)}, ${ab}_{{gi}}$", r"kJ\,mol$^{-1}$", 1)
        m = {"Ak13": r"$k_{13}$, $A_{13}$", "Bk13": r"$k_{13}$, $B_{13}$",
             "Ck13": r"$k_{13}$, $C_{13}$", "CO2X_B0": r"$\beta_{13}$, $d_2$",
             "CO2X_B1": r"$\beta_{13}$, $d_1$", "CO2X_B2": r"$\beta_{13}$, $d_0$",
             "Ak12": r"$k_{12}$, $A_{12}$", "Bk12": r"$k_{12}$, $B_{12}$",
             "Ck12": r"$k_{12}$, $C_{12}$"}
        if n in m:
            return r"gas--water (\ce{CO2}, \ce{CH4})", m[n], D, 1
        if n.startswith("tr_"):
            _, g, k = n.split("_")
            s = {"k0": "$q_2$", "k1": "$q_1$", "k2": "$q_0$",
                 "snacl": r"$s_{\ce{NaCl}}$", "sk": r"$s_{\ce{K}}$"}[k]
            return "other gases", f"{CE[g]}, " + (f"$k_{{ij}}$, {s}" if k[0] == "k" else s), D, 1
        if n.startswith("born_"):
            _, k, ion = n.split("_")
            s = {"b1": "$b_{1,i}$", "b2": "$b_{2,i}$", "dA": r"$\Delta A_i$",
                 "dC": r"$\Delta C_i$"}[k]
            return ("Born radius and volume shift", f"{ION(ion)}, {s}",
                    r"cm$^3$\,mol$^{-1}$" if k in ("dA", "dC") else D, 1)
    raise KeyError(f"no symbol for {model}:{n}")


def fmt(x, sig=SIG):
    """LaTeX number with `sig` significant digits; scientific outside 1e-3..1e5."""
    if x == 0:
        return "$0$"
    e = int(math.floor(math.log10(abs(x))))
    if -3 <= e < 5:
        dec = max(sig - 1 - e, 0)
        return f"${x:.{dec}f}$"
    m = f"{x / 10 ** e:.{sig - 1}f}"
    return f"${m}\\times10^{{{e}}}$"


def spec_of(entrant):
    out = subprocess.run([sys.executable, "-c", SPEC_SNIPPET, str(CODE), entrant],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def main():
    (OUTDIR / "tables").mkdir(parents=True, exist_ok=True)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, (entrant, jf, table) in MODELS.items():
        fit = json.loads(jf.read_text())
        assert fit["done"], jf
        assert "_f" not in jf.stem.split("G2")[1], "fold fit given"
        spec = spec_of(entrant)
        names = [s["name"] for s in spec]
        assert names == list(fit["param_names"]), f"{key}: parameter list differs from the fit"
        rows, nmoved, natbound = [], 0, 0
        for s, z in zip(spec, fit["z_best"]):
            n = s["name"]
            x, p = fit["x_best"][n], fit["published"][n]
            lo, hi = s["lo"], s["hi"]
            # bracket check: the scaled vector of the fit must map onto x_best
            xr = lo + (z - 1.0) * (hi - lo)
            assert abs(xr - x) <= 1e-9 * max(1.0, abs(x), hi - lo), (key, n, xr, x)
            assert abs(min(max(s["published"], lo), hi) - p) <= 1e-12 * max(1.0, abs(p)), (key, n)
            moved = abs(x - p) > 1e-12 * max(1.0, abs(p))
            nmoved += moved
            atb = min(z - 1.0, 2.0 - z) < 1e-6
            natbound += atb
            grp, symb, unit, scale = sym(key, n)
            rows.append(dict(name=n, group=grp, symbol=symb, unit_table=unit, scale_table=scale,
                             unit_code=s["unit"], note=s["note"], published=p, refit=x,
                             lo=lo, hi=hi, at_bound=bool(atb), moved=bool(moved)))
        meta = dict(model_key=key, entrant=entrant, fit_file=str(jf.relative_to(ROOT)),
                    n_params=len(rows), n_moved=nmoved, n_at_bound=natbound,
                    n_rows_fit=fit["n_rows_fit"], nfev=fit["nfev_total"],
                    objective_published=fit["cost_published"], objective_refit=fit["cost"],
                    start=fit["start"]["label"],
                    published_column=("none: the fit is the model's only parameter set"
                                      if key in NO_PUBLISHED else "published values"))
        summary[key] = meta
        (DATA_OUT / f"refit_params_{key}.json").write_text(json.dumps(
            dict(meta=meta, parameters=[{k: r[k] for k in ("name", "unit_code", "note", "published",
                                                         "refit", "lo", "hi", "at_bound")}
                                        for r in rows]), indent=1))
        with open(DATA_OUT / f"refit_params_{key}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["name", "unit", "published", "refit", "lo", "hi", "at_bound"])
            for r in rows:
                w.writerow([r["name"], r["unit_code"], repr(r["published"]), repr(r["refit"]),
                            repr(r["lo"]), repr(r["hi"]), int(r["at_bound"])])
        if not table:
            continue
        nopub = key in NO_PUBLISHED
        # no Unit column when every parameter of the table is dimensionless
        nounit = all(r["unit_table"] == "--" for r in rows)
        ncol = (4 if nopub else 5) - (1 if nounit else 0)
        head = ("Parameter & " + ("" if nounit else "Unit & ") + ("" if nopub else "Published & ")
                + r"Re-fitted & Bracket \\")
        L = [r"\toprule", head, r"\midrule", r"\endfirsthead",
             rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{(continued)}}}} \\", r"\toprule", head,
             r"\midrule", r"\endhead", r"\bottomrule", r"\endlastfoot"]
        last = object()
        for r in rows:
            if r["group"] != last and r["group"] is not None:
                if L[-1] != r"\endlastfoot":
                    L.append(r"\addlinespace")
                L.append(rf"\multicolumn{{{ncol}}}{{l}}{{\emph{{{r['group']}}}}} \\")
            last = r["group"]
            sc = r["scale_table"]
            br = f"[{fmt(sc * r['lo'], SIG_BR)}, {fmt(sc * r['hi'], SIG_BR)}]"
            val = fmt(sc * r["refit"]) + (r"$^{b}$" if r["at_bound"] else "")
            pub = "" if nopub else fmt(sc * r["published"])
            if key == "esaftvrmie" and r["name"] == "Kab_h2o_co2":
                # Novak et al. (2021) print 57.72 A^3; the code uses ten times this
                # value to reproduce their results (SI Section S4.2). Show the printed value.
                assert abs(r["published"] - 577.2) < 1e-9, r["published"]
                pub = fmt(sc * r["published"] / 10.0) + r"$^{a}$"
            cells = [r["symbol"]] + ([] if nounit else [r["unit_table"]]) + ([] if nopub else [pub]) + [val, br]
            L.append(" & ".join(cells) + r" \\")
        (OUTDIR / "tables" / f"tab_si_refitparams_{key}.tex").write_text("\n".join(L) + "\n")
    (DATA_OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    for k, m in summary.items():
        print(f"{k:15s} {m['entrant']:24s} params {m['n_params']:3d} moved {m['n_moved']:3d} "
              f"at bound {m['n_at_bound']:2d} rows {m['n_rows_fit']:5d} nfev {m['nfev']:5d}")


if __name__ == "__main__":
    main()
