"""Reproduction checks for ePC-SAFT and eSAFT-VR Mie.

Run with the project venv (the interpreter that scores these two models;
code/bench/REPRODUCE.md, Sec. 0):

    PYTHONPATH=<repo>/code <SAFT interpreter> \
        analysis/reproduction/reproduce_saft.py

Writes, next to this script:
    points_saft.csv     one line per compared value
    summary_saft.csv    one line per check
    independent_code.csv  backbone libraries against an independent code
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reproduce_published import add, ROWS, safe, summarize  # noqa: E402

from bench.models import get_model  # noqa: E402

M_W = 0.01801528


def epcsaft_checks():
    import pcsaft
    from scipy import optimize
    mod = get_model("epcsaft")
    # Held et al. (2020), p. 5772: "ePC-SAFT modeling result: 310.227 K and
    # 80.69 bar" for the CO2 critical point.
    x = np.array([1.0])

    def pfun(rho, T):
        return pcsaft.pcsaft_p(T, rho, x, mod._build_params(["co2"], T, 80.0))

    def crit(u):
        T, rho = u
        h = rho * 1e-4
        p0, p1, p2 = pfun(rho - h, T), pfun(rho, T), pfun(rho + h, T)
        return [(p2 - p0) / (2 * h), (p2 - 2 * p1 + p0) / h ** 2]

    sol = optimize.root(crit, [310.0, 10000.0], method="hybr")
    Tc, rhoc = sol.x
    Pc = pfun(rhoc, Tc) / 1e5
    add("ePC-SAFT", "H20_CO2_crit_T", "CO2 critical temperature [K]", "Held2020",
        "text, p. 5772", "model values", 310.227, 80.69, 0.0, 310.227, float(Tc), kind="abs")
    add("ePC-SAFT", "H20_CO2_crit_P", "CO2 critical pressure [bar]", "Held2020",
        "text, p. 5772", "model values", 310.227, 80.69, 0.0, 80.69, float(Pc), kind="abs")
    # Held et al. (2020), Figures 1 and 2: model curves of x_CO2 in water,
    # read off the plots (code/tests/test_epcsaft.py).
    for T, P, ref in ((323.15, 100.0, 0.0207), (323.15, 400.0, 0.0280), (373.15, 150.0, 0.0185)):
        mc = safe(mod.solubility, "co2", T, P, [0.0] * 6)
        add("ePC-SAFT", "H20_F1-2_xCO2", "CO2 mole fraction in water", "Held2020",
            "Figures 1-2", "figure reading", T, P, 0.0, ref, mc / (mc + 1.0 / M_W))


# Novak et al. (2021), Table 12: CH4 at 298 K and 3.8 MPa in mixed salts,
# calculated 1e4 x_CH4 with the fitted parameters of their Table 8.
# (label, ion molalities Na, Cl, K, Ca, Mg, SO4, published 1e4 x_calc)
NOVAK_T12 = [
    ("NaCl+KCl 1+1", (1, 2, 1, 0, 0, 0), 5.33),
    ("NaCl+CaCl2 1+1", (1, 3, 0, 1, 0, 0), 3.50),
    ("NaCl+MgCl2 1+1", (1, 3, 0, 0, 1, 0), 3.73),
    ("CaCl2+MgCl2 1+1", (0, 4, 0, 1, 1, 0), 3.09),
    ("NaCl+KCl+CaCl2+MgCl2 0.5 each", (0.5, 3.0, 0.5, 0.5, 0.5, 0), 3.98),
    ("Na2SO4+K2SO4 0.25+0.25", (0.5, 0, 0.5, 0, 0, 0.5), 6.95),
    ("Na2SO4+MgSO4 0.5+0.5", (1.0, 0, 0, 0, 0.5, 1.0), 5.08),
    ("K2SO4+MgSO4 0.25+0.25", (0, 0, 0.5, 0, 0.25, 0.5), 7.13),
    ("NaCl+Na2SO4 1+1", (3, 1, 0, 0, 0, 1), 3.58),
    ("MgCl2+MgSO4 0.5+0.5", (0, 1, 0, 0, 1.0, 0.5), 5.13),
    ("MgCl2+MgSO4 0.25+0.25", (0, 0.5, 0, 0, 0.5, 0.25), 6.46),
]


def esaft_checks():
    mod = get_model("esaft_vr_mie_teqp_nb")
    for label, mi, ref in NOVAK_T12:
        m = safe(mod.solubility, "ch4", 298.15, 38.0, list(map(float, mi)))
        ions = sum(mi)
        x_true = 1e4 * m / (m + 1.0 / M_W + ions)      # ions counted as species
        x_sf = 1e4 * m / (m + 1.0 / M_W)               # salt-free
        add("eSAFT-VR Mie", "N21_T12_xCH4_true", "1e4 x_CH4 (ions as species)", "Novak2021",
            "Table 12", "model values", 298.15, 38.0, ions, ref, x_true)
        add("eSAFT-VR Mie", "N21_T12_xCH4_saltfree", "1e4 x_CH4 (salt-free)", "Novak2021",
            "Table 12", "model values", 298.15, 38.0, ions, ref, x_sf)


def independent_code():
    """Library backbones against an independent code (relative difference)."""
    out = []
    # ePC-SAFT: the pcsaft package (zmeri, v1.5.0) against FeOs 0.10.1
    # PC-SAFT, residual Helmholtz energy a_res/(RT) per mole, non-electrolyte
    # part with the parameters our model passes to pcsaft.
    import feos
    import pcsaft
    import si_units as si
    mod = get_model("epcsaft")
    for T in (298.15, 373.15, 473.15):
        p = mod._build_params(["h2o", "co2"], T, 100.0)
        recs = []
        for i, (name, mw) in enumerate((("water", 18.015), ("co2", 44.01))):
            kw = dict(m=float(p["m"][i]), sigma=float(p["s"][i]), epsilon_k=float(p["e"][i]))
            if p["vol_a"][i] > 0:
                kw["association_sites"] = [dict(kappa_ab=float(p["vol_a"][i]),
                                                epsilon_k_ab=float(p["e_assoc"][i]),
                                                na=1, nb=1)]
            recs.append(feos.PureRecord(feos.Identifier(name=name), mw, **kw))
        for comp, xs, idx in (("water", [1.0], [0]), ("CO2", [1.0], [1]),
                              ("water+CO2", [0.98, 0.02], [0, 1]),
                              ("water+CO2", [0.02, 0.98], [0, 1])):
            sub = {k: (np.asarray(v)[np.ix_(idx, idx)] if k == "k_ij" else np.asarray(v)[idx])
                   for k, v in p.items() if k in ("m", "s", "e", "e_assoc", "vol_a", "k_ij")}
            if len(idx) == 2:
                params = feos.Parameters.new_binary([recs[0], recs[1]],
                                                    k_ij=float(p["k_ij"][0, 1]))
            else:
                params = feos.Parameters.new_pure(recs[idx[0]])
            eos = feos.EquationOfState.pcsaft(params)
            for rho in (100.0, 5000.0, 30000.0, 50000.0):
                try:
                    st = feos.State(eos, temperature=T * si.KELVIN,
                                    density=rho * si.MOL / si.METER ** 3,
                                    molefracs=np.array(xs))
                except TypeError:
                    st = feos.State(eos, temperature=T * si.KELVIN,
                                    density=rho * si.MOL / si.METER ** 3,
                                    composition=np.array(xs))
                a_f = st.molar_helmholtz_energy(feos.Contributions.Residual) / (si.RGAS * T * si.KELVIN)
                a_p = pcsaft.pcsaft_ares(T, rho, np.array(xs), sub)
                out.append(dict(model="ePC-SAFT", quantity="a_res/RT", system=comp,
                                x=xs[0], T_K=T, rho_mol_m3=rho, ours=a_p, independent=float(a_f),
                                reference_code="FeOs 0.10.1 PC-SAFT",
                                rel_diff=abs(a_p / float(a_f) - 1.0)))
    # eSAFT-VR Mie: monomer and chain terms from teqp (benchmark engine) and
    # from sgtpy, with the same association and electrolyte layers; flash
    # results at the same states.
    tq = get_model("esaft_vr_mie_teqp_nb")
    sg = get_model("esaft_vr_mie")
    states = [("co2", 323.15, 100.0, [1.13, 1.13, 0, 0, 0, 0]),
              ("co2", 373.15, 200.0, [3.0, 3.0, 0, 0, 0, 0]),
              ("co2", 308.0, 80.5, [0.3, 0.851, 0.235, 0.158, 0, 0]),
              ("ch4", 298.0, 24.1, [4.0, 4.0, 0, 0, 0, 0]),
              ("ch4", 373.15, 300.0, [0, 2.0, 0, 1.0, 0, 0]),
              ("ch4", 323.15, 100.0, [2.0, 0, 0, 0, 0, 1.0])]
    for gas, T, P, mi in states:
        for prop in ("solubility", "y_h2o"):
            a = safe(getattr(tq, prop), gas, T, P, mi)
            b = safe(getattr(sg, prop), gas, T, P, mi)
            out.append(dict(model="eSAFT-VR Mie", quantity=prop, system=f"{gas} {mi}",
                            x=np.nan, T_K=T, rho_mol_m3=np.nan, ours=a, independent=b,
                            reference_code="sgtpy engine",
                            rel_diff=abs(a / b - 1.0)))
    for T, m in ((298.15, 1.0), (298.15, 3.0), (373.15, 2.0)):
        mi = [m, m, 0, 0, 0, 0]
        for prop, args in (("rho_brine", (T, 1.01325 if T < 373 else 5.0, mi)),
                           ("phi_osm", (T, 1.01325 if T < 373 else 5.0, mi))):
            a = safe(getattr(tq, prop), *args)
            b = safe(getattr(sg, prop), *args)
            out.append(dict(model="eSAFT-VR Mie", quantity=prop, system=f"NaCl {m}",
                            x=np.nan, T_K=T, rho_mol_m3=np.nan, ours=a, independent=b,
                            reference_code="sgtpy engine", rel_diff=abs(a / b - 1.0)))
    return pd.DataFrame(out)


def main():
    epcsaft_checks()
    esaft_checks()
    d = pd.DataFrame(ROWS)
    d.to_csv(HERE / "points_saft.csv", index=False)
    s = summarize(d)
    s.to_csv(HERE / "summary_saft.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(d[["check", "T_K", "P_bar", "published", "ours", "dev"]].to_string())
        print(s[["model", "check", "n_published", "n_evaluated", "mean_abs_dev",
                 "max_abs_dev", "mean_dev", "dev_kind"]].to_string())
    ic = independent_code()
    ic.to_csv(HERE / "independent_code.csv", index=False)
    print(ic.groupby(["model", "reference_code", "quantity"]).rel_diff.agg(["size", "max"]))


if __name__ == "__main__":
    main()
