"""Symmetric control for the PR paper (the SRK and PR pure-component inputs differ).

ms-eCPA+(PR) uses (i) water parameters fitted here to IAPWS-95 saturation (a0, b, c1, beta_w free,
eps_w fixed at 2003.25 K, AAD of psat and rho_liq with equal weights, 275-625 K) and
(ii) critical-property parameters for CO2.  ms-eCPA+ (SRK) uses the published Paper IV water and
fitted CO2 parameters.  This module gives SRK the same treatment:
    fit_water()          SRK water refitted to exactly the PR objective -> srk_water_sym.json
    critical_co2()       SRK CO2 from Tc, Pc, omega (Soave): a0 = 0.42748 R^2 Tc^2/Pc,
                         b = 0.08664 R Tc/Pc, c1 = 0.480 + 1.574 w - 0.176 w^2, w = 0.22394
    apply(values, eng)   set water + CO2 values on every SRK Python module holding a copy
                         (star imports) and on the compiled engine
    python3 bench/controls/srk_pure.py fit                   (from code/; writes the json)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "srk_water_sym.json"
W3 = 0.22394            # CO2 acentric factor (Span-Wagner 1996), as the PR fork
_CONSUMERS = ("ms_ecpa.parameters", "ms_ecpa.lnphi", "ms_ecpa.eos", "ms_ecpa.flash",
              "ms_ecpa.flash3")


def critical_co2():
    import ms_ecpa.parameters as P
    return dict(a03=0.42748 * P.R ** 2 * P.Tc3 ** 2 / P.Pc3, b3=0.08664 * P.R * P.Tc3 / P.Pc3,
                c13=0.480 + 1.574 * W3 - 0.176 * W3 ** 2)


def apply(values, eng=None):
    """Set scalar parameters (water: b1, a01, c11, bettaW; CO2: a03, b3, c13) everywhere."""
    import importlib
    import ms_ecpa.parameters as P
    v = dict(values)
    if "bettaW" in v or "b1" in v:
        v["kappaW"] = v.get("bettaW", P.bettaW) * v.get("b1", P.b1)
    for name in _CONSUMERS:
        mod = importlib.import_module(name)
        for k, x in v.items():
            if hasattr(mod, k):
                setattr(mod, k, x)
    try:
        from ms_ecpa_plus import _refresh_colligative
        _refresh_colligative()
    except Exception:  # noqa: BLE001
        pass
    if eng is not None:
        for k, x in v.items():
            if k == "bettaW":
                continue                      # the engine carries kappaW
            eng.set_param(k, [float(x)])


def fit_water():
    from scipy.optimize import least_squares
    import ms_ecpa
    import ms_ecpa.newton  # noqa: F401
    import ms_ecpa.parameters as P
    from ms_ecpa_plus.pr import fit_water as FW
    data = [FW.iapws(T) for T in FW.T_GRID]
    n = len(FW.T_GRID)
    ep, er = FW.evaluate(ms_ecpa, data)
    pub = dict(psat=100 * float(np.nanmean(np.abs(ep))), rho=100 * float(np.nanmean(np.abs(er))))
    print("SRK published water: psat %.3f %%, rho %.3f %%" % (pub["psat"], pub["rho"]))

    def to_params(th):           # (b/1e-5, a0/(R b)/1000, c1, beta/1e-2); eps fixed
        b1 = th[0] * 1e-5
        return dict(b1=b1, a01=th[1] * 1000 * P.R * b1, c11=th[2], bettaW=th[3] * 1e-2)

    def resid(th):
        apply(to_params(th))
        ep, er = FW.evaluate(ms_ecpa, data)
        r = np.concatenate([ep, er])
        r = np.where(np.isfinite(r), np.abs(r), 1.0)
        return np.sqrt(np.maximum(r, 1e-12) / n)
    th0 = np.array([P.b1 / 1e-5, P.a01 / (P.R * P.b1) / 1000, P.c11, P.bettaW / 1e-2])
    lb, ub = [1.2, 0.5, 0.2, 0.5], [2.0, 2.5, 1.5, 30.0]
    best = None
    for st in (th0, np.array([1.45, 1.0, 0.67, 6.9]), np.array([1.60, 1.05, 0.60, 4.0])):
        s = least_squares(resid, np.clip(st, lb, ub), bounds=(lb, ub), x_scale="jac",
                          diff_step=1e-6, max_nfev=400)
        c = float(np.sum(s.fun ** 2))
        print("  start", np.round(st, 4), "-> cost %.6f" % c, np.round(s.x, 5))
        if best is None or c < best[0]:
            best = (c, s.x)
    p = to_params(best[1])
    apply(p)
    ep, er = FW.evaluate(ms_ecpa, data)
    res = dict(p, epsW=float(P.epsW), psat_AAD_pct=100 * float(np.mean(np.abs(ep))),
               rho_AAD_pct=100 * float(np.mean(np.abs(er))), psat_max_pct=100 * float(np.max(np.abs(ep))),
               rho_max_pct=100 * float(np.max(np.abs(er))), published=pub,
               objective="AAD per block (psat, rho_liq), equal weights, eps_w fixed (as PR)",
               per_T=[dict(T=float(T), psat_dev=float(a), rho_dev=float(b)) for T, a, b in zip(FW.T_GRID, ep, er)])
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "per_T"}, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))
    if sys.argv[1:] == ["fit"]:
        from bench.models import ms_ecpa_kernel as _K
        sys.path.insert(0, str(_K.require()))
        fit_water()
