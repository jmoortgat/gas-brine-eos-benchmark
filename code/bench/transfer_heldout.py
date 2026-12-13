"""Held-out (leave-laboratories-out) scores of ms-eCPA+ for the transfer gases N2, H2, C2H6,
C3H8 and O2.

ms-eCPA+'s water-gas kij(T) of these gases were fitted to the salt-free data of ALL laboratories
before the cross-validation (bench/fit_transfer_kij.py), and the O2 salting factor s to all the
O2-NaCl data; the fold fits of the final run leave those values practically unchanged.  Its
fold-fit scores for these gases are therefore not held out.  This script repeats those small
fits inside each fold:

  for fold f = 0..9 and each gas:
    * start from the fold-f fit (refit_<entrant>_G2_warm_f<f>.json, x_best);
    * refit the gas's kij(T) to the reliable salt-free data (solubility on the molality basis and
      gas-phase water content; relative residuals, equal weight per property) of the
      laboratories NOT in fold f, as bench/fit_transfer_kij.py does with all laboratories;
    * O2 only: then refit s to the O2-NaCl data of the laboratories not in fold f;
    * predict every data point of the gas (both properties, all brines) of the laboratories IN
      fold f.

Laboratories and folds are those of the final run (bench/core/cv.py).  Writes
final_results/FINAL_v12/transfer_heldout_<entrant>.csv (one line per held-out data point) and
transfer_heldout_<entrant>.json (the fitted kij and s of every fold and gas).

    python3 bench/transfer_heldout.py            (from code/; NPROC workers, default 8;
                                                  TH_FOLDS / TH_GASES / TH_TAG restrict a test run)
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import assemble_one as A  # noqa: E402
from bench.core import cv, refit  # noqa: E402

#: ecpa_plus_v2_born_f (ms-eCPA+, all five gases) or ecpa_plus_pr_born_f (ms-eCPA+(PR), which
#: has no O2 parameters: TH_GASES=n2,h2,c2h6,c3h8)
ENTRANT = os.environ.get("TH_ENTRANT", "ecpa_plus_v2_born_f")
GASES = tuple(os.environ.get("TH_GASES", "n2,h2,c2h6,c3h8,o2").split(","))
FOLDS = [int(v) for v in os.environ.get("TH_FOLDS", "0,1,2,3,4,5,6,7,8,9").split(",")]
PROPS = ["solubility_molality", "y_h2o"]
ROWS = {g: refit.load_rows(PROPS, gases=[g]) for g in GASES}
_M = {}


def _fold_x(f):
    st = A.START_OF.get(ENTRANT, A.START)
    return json.loads((A.ONE / f"refit_{ENTRANT}_G2_{st}_f{f}.json").read_text())["x_best"]


def _model(f):
    """The entrant with the fold-f fit bound (one model per worker process, rebound per fold)."""
    from bench.models import get_model
    if "m" not in _M:
        _M["m"] = get_model(ENTRANT)
        _M["kij0"] = dict(_M["m"]._kij_transfer or {})
    m = _M["m"]
    if _M.get("fold") != f:
        x = _fold_x(f)
        m.set_params({k: v for k, v in x.items() if k in m.published_params()})
        _M["fold"] = f
    return m


def _eval(args):
    """(index, value) of one data point with the fold-f fit and the given kij (and O2 s)."""
    from bench.core.refit import evaluate_row
    f, g, k, s, i = args
    m = _model(f)                      # loads the model, which puts ms_ecpa on the path
    from ms_ecpa import transfer as TR
    if g == "o2":
        m._kij_transfer = dict(_M["kij0"], o2=tuple(k))
        TR.GASES["o2"]["s_nacl"] = float(s)
    else:
        m.set_params({f"tr_{g}_k{j}": float(k[j]) for j in range(3)})
    try:
        return i, float(evaluate_row(m, ROWS[g][i]))
    except Exception:  # noqa: BLE001
        return i, float("nan")


def _lab(row, gmap):
    return gmap.get(row.source)


def main():
    from scipy.optimize import least_squares
    from bench.models import get_model
    gmap, fmap = cv.source_group_map(), cv.fold_map()
    m0 = get_model(ENTRANT)
    from ms_ecpa import transfer as TR
    kij_all = dict(m0._kij_transfer)
    s_all = float(TR.GASES["o2"]["s_nacl"]) if "o2" in GASES else None   # O2: ms-eCPA+ only
    pool = ProcessPoolExecutor(int(os.environ.get("NPROC", "8")))
    out_rows, fits = [], {}

    def pred(f, g, k, s, idx):
        v = np.full(len(idx), np.nan)
        pos = {i: j for j, i in enumerate(idx)}
        for i, val in pool.map(_eval, [(f, g, tuple(k), s, i) for i in idx], chunksize=4):
            v[pos[i]] = val
        return v

    def fit(f, g, idx, x0, s, which):
        """Relative least squares, each property equal total weight (fit_transfer_kij.py)."""
        rows = [ROWS[g][i] for i in idx]
        obs = np.array([r.value for r in rows])
        prop = np.array([r.prop for r in rows])
        w = np.zeros(len(rows))
        for p in set(prop):
            w[prop == p] = 1.0 / (prop == p).sum()
        w = np.sqrt(w)
        x0 = np.asarray(x0, float)
        if which == "kij":
            def resid(k):
                r = (pred(f, g, k, s, idx) - obs) / obs
                return np.where(np.isfinite(r), r, 1.0) * w
            lo, hi = x0 - np.maximum(1.0, np.abs(x0)), x0 + np.maximum(1.0, np.abs(x0))
            sol = least_squares(resid, x0=x0, bounds=(lo, hi), x_scale=np.maximum(0.1, np.abs(x0)),
                                diff_step=1e-4, max_nfev=80)
        else:                                      # O2 salting factor, kij fixed (= s here)
            kij = s

            def resid(sv):
                r = (pred(f, g, kij, sv[0], idx) - obs) / obs
                return np.where(np.isfinite(r), r, 1.0) * w
            sol = least_squares(resid, x0=x0, bounds=([0.25], [4.0]), diff_step=1e-4, max_nfev=40)
        return sol.x, int(sol.nfev)

    for f in FOLDS:
        held = {lab for lab, ff in fmap.items() if ff == f}
        x_f = _fold_x(f)
        for g in GASES:
            rows = ROWS[g]
            lab = [_lab(r, gmap) for r in rows]
            sf = [i for i, r in enumerate(rows) if sum(r.mi) == 0.0 and lab[i] not in held]
            test = [i for i in range(len(rows)) if lab[i] in held]
            if not test:
                continue
            k_start = (kij_all["o2"] if g == "o2"
                       else [x_f[f"tr_{g}_k{j}"] for j in range(3)])
            k_fit, n1 = fit(f, g, sf, k_start, s_all, "kij")
            s_fit, n2 = None, 0
            if g == "o2":
                nacl = [i for i, r in enumerate(rows)
                        if lab[i] not in held and r.prop == "solubility_molality"
                        and r.mi[0] > 0 and r.mi[1] > 0 and sum(r.mi[2:]) == 0.0]
                s_fit, n2 = fit(f, g, nacl, [s_all], k_fit, "s")
                s_fit = float(s_fit[0])
            v = pred(f, g, k_fit, s_fit if g == "o2" else s_all, test)
            fits[f"f{f}_{g}"] = dict(k_start=list(map(float, k_start)), k_fit=list(map(float, k_fit)),
                                     s_fit=s_fit, n_fit=len(sf), n_test=len(test), nfev=n1 + n2)
            for i, val in zip(test, v):
                r = rows[i]
                out_rows.append(dict(fold=f, gas=g, property=r.prop, source=r.source, lab=lab[i],
                                     T_K=r.T_K, P_bar=r.P_bar, **{c: x for c, x in zip(
                                         ("m_Na", "m_Cl", "m_K", "m_Ca", "m_Mg", "m_SO4"), r.mi)},
                                     value=r.value, pred=val,
                                     dev=100.0 * (val - r.value) / r.value if np.isfinite(val) else np.nan))
            print(f"fold {f} {g}: fit on {len(sf)} salt-free points, k {np.round(k_start, 4).tolist()}"
                  f" -> {np.round(k_fit, 4).tolist()}"
                  + (f", s {s_fit:.4f}" if s_fit is not None else "")
                  + f"; {len(test)} held-out points", flush=True)
    pool.shutdown()
    base = A.ONE / f"transfer_heldout_{ENTRANT}{os.environ.get('TH_TAG', '')}"
    pd.DataFrame(out_rows).to_csv(f"{base}.csv", index=False)
    Path(f"{base}.json").write_text(json.dumps(fits, indent=1))
    print("written", base)


if __name__ == "__main__":
    main()
