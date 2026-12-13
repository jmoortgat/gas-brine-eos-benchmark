"""Water-gas kij(T) of one transfer gas (N2, H2, C2H6, C3H8) for one ms-eCPA+ entrant, fitted to
GasBrineBench's reliable SALT-FREE data of that gas (the PR paper's procedure), every other
parameter held at the entrant's start values.

    python3 bench/fit_transfer_kij.py MODEL GAS OUT.json [--start CKPT]     (from code/)

kij(T) = k0 (T/Tc1)^2 + k1 (T/Tc1) + k2, the three coefficients free (bench.models.transfer_switch,
TRANSFER_REFIT=<gas>; the gas's ion scalings stay at their published values).  Data: the reliable
rows (bench/data/GBB_RELIABLE.csv) with no salt, solubility on the molality basis (each point is
stored once more on the mole-fraction basis, not used twice) and water content of the gas-rich
phase; residuals relative, each property with equal total weight.  Prints the AAD before and
after, per source.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MODEL, GAS, OUT = sys.argv[1:4]
START = sys.argv[sys.argv.index("--start") + 1] if "--start" in sys.argv else None
#: optional k_ij starting vector "k0,k1,k2" (multistart checks; default: the entrant's published kij)
K0 = [float(v) for v in sys.argv[sys.argv.index("--k0") + 1].split(",")] if "--k0" in sys.argv else None
_M = {}


def _model():
    if "m" not in _M:
        from bench.models import get_model
        m = get_model(MODEL)
        if f"tr_{GAS}_k0" not in m.published_params():
            if getattr(m, "TRANSFER_GASES", None):
                # an entrant whose free transfer gases are fixed (final run) and that does not
                # free this one (O2): vary the gas's kij directly, outside the parameter vector
                m._kij_transfer = dict(m._kij_transfer or {})
                _M["direct"] = True
            else:
                # entrants without their own transfer gases: free this gas through TRANSFER_REFIT
                os.environ["TRANSFER_REFIT"] = GAS
                m = get_model(MODEL)
        if START:
            x = json.loads(Path(START).read_text())["x_best"]
            m.set_params({k: v for k, v in x.items() if k in m.published_params()})
        _M["m"] = m
    return _M["m"]


def _eval(args):
    i, k = args
    from bench.core.refit import evaluate_row
    m = _model()
    if _M.get("direct"):
        m._kij_transfer[GAS] = tuple(float(v) for v in k)
    else:
        m.set_params({f"tr_{GAS}_k{j}": float(k[j]) for j in range(3)})
    try:
        return i, float(evaluate_row(m, ROWS[i]))
    except Exception:  # noqa: BLE001
        return i, float("nan")


def _rows():
    from bench.core import refit
    rows = refit.load_rows(["solubility_molality", "y_h2o"], gases=[GAS])
    return [r for r in rows if sum(r.mi) == 0.0]


ROWS = _rows()


def main():
    from scipy.optimize import least_squares
    m = _model()
    if _M.get("direct"):
        from ms_ecpa.transfer import GASES
        pub = np.array(m._kij_transfer.get(GAS, GASES[GAS]["kij"]), float)
    else:
        pub = np.array([m.published_params()[f"tr_{GAS}_k{j}"] for j in range(3)])
    kst = np.array(K0) if K0 else pub
    obs = np.array([r.value for r in ROWS])
    prop = np.array([r.prop for r in ROWS])
    w = np.zeros(len(ROWS))
    for p in set(prop):
        w[prop == p] = 1.0 / (prop == p).sum()
    w = np.sqrt(w)
    pool = ProcessPoolExecutor(int(os.environ.get("NPROC", "8")))

    def pred(k):
        out = np.full(len(ROWS), np.nan)
        for i, v in pool.map(_eval, [(i, tuple(k)) for i in range(len(ROWS))], chunksize=8):
            out[i] = v
        return out

    def resid(k):
        r = (pred(k) - obs) / obs
        return np.where(np.isfinite(r), r, 1.0) * w

    lo = np.minimum(pub, kst) - np.maximum(1.0, np.abs(kst))
    hi = np.maximum(pub, kst) + np.maximum(1.0, np.abs(kst))
    p0 = pred(pub)
    sol = least_squares(resid, x0=kst, bounds=(lo, hi), x_scale=np.maximum(0.1, np.abs(kst)),
                        diff_step=1e-4, max_nfev=80)
    p1 = pred(sol.x)

    def rep(p):
        d = 100 * np.abs(p - obs) / obs
        ok = np.isfinite(d)
        res = {pp: dict(aad=float(d[ok & (prop == pp)].mean()), n=int((ok & (prop == pp)).sum()),
                        n_fail=int((~ok & (prop == pp)).sum())) for pp in sorted(set(prop))}
        src = {}
        for s in sorted({r.source.split(" /")[0] for r in ROWS}):
            mk = ok & np.array([r.source.split(" /")[0] == s for r in ROWS])
            if mk.any():
                src[s] = dict(n=int(mk.sum()), aad=float(d[mk].mean()),
                              bias=float((100 * (p - obs) / obs)[mk].mean()))
        return res, src
    before, after = rep(p0), rep(p1)
    rec = dict(model=MODEL, gas=GAS, start=START, k_start=pub.tolist(), k_fit=sol.x.tolist(),
               nfev=int(sol.nfev), status=sol.message, n_rows=len(ROWS),
               before=before[0], after=after[0], by_source_before=before[1], by_source_after=after[1],
               reliable_md5=__import__("hashlib").md5(
                   (Path(__file__).resolve().parent / "data" / "GBB_RELIABLE.csv").read_bytes()).hexdigest())
    Path(OUT).write_text(json.dumps(rec, indent=1))
    print(f"{MODEL} {GAS}: k {np.round(pub, 4).tolist()} -> {np.round(sol.x, 4).tolist()} ({sol.nfev} ev)")
    for pp in before[0]:
        print(f"  {pp:20s} AAD {before[0][pp]['aad']:7.2f} -> {after[0][pp]['aad']:7.2f} %  (n={after[0][pp]['n']}, "
              f"fail {before[0][pp]['n_fail']} -> {after[0][pp]['n_fail']})")
    pool.shutdown()


if __name__ == "__main__":
    main()
