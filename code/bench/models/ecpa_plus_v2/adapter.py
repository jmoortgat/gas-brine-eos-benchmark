"""ms-eCPA+ V2 -- the final Paper IV model -- on the frozen benchmark
contract. The physics lives in the ``ms_ecpa_plus`` layer of the ms-eCPA
kernel (CPA_and_eCPA_flash, see bench/models/ms_ecpa_kernel.py) and is only
imported here, never copied.

Model
-----
ms-eCPA+ with the V2 CO2 scheme: CO2 carries ONE electron-acceptor site
(CO2X_MODE = 1) with the m-CR1 cross energy eps_w/2 and a fitted
cross-volume beta(T) = B0 tau^2 + B1 tau + B2, tau = T/Tc(CO2); CO2-water
kij(T) and CH4-water kij(T) refitted with x + y_H2O; the PUBLISHED
(Papers II/III) transfer-gas kij for N2/H2/C2H6/C3H8; dU(Na,SO4)/R = 0
and the van 't Hoff hydration law OFF (E_hyd/R = 0) -- both are part of
the model definition, not parameters; eps_r is reported by Paper IV
but is not on the benchmark contract.  CH4 is non-associating.

Parameters (63, all free on the refit axis -- the analogue of
ecpa_ours' 56 + 9):

* 54 of the Paper IV 56-vector (names and brackets from
  ms_ecpa_plus/refit/brackets_phase4.json = the phase-4 co-fit
  brackets ecpa_ours uses), i.e. all but dU_NaSO4_kK and Ehyd_R_K,
  which V2 fixes at 0;
* 9 water-gas binary levers: CO2-H2O kij(T) (Ak13, Bk13, Ck13), the
  CO2 acceptor beta(T) (CO2X_B0..2), CH4-H2O kij(T) (Ak12, Bk12,
  Ck12).  Brackets follow the ecpa_ours binary rule
  (models/ecpa_ours/adapter._bin_bracket): published +-50 % (floored
  at +-0.05) for polynomial coefficients, +-0.15 absolute for the kij
  constant terms Ck13/Ck12.  The three beta coefficients all use the
  +-50 % rule; ecpa_ours' +-0.05 exception for CS13 was specific to
  the S13 range and has no beta analogue.

Published values: read from the kernel's own files (never copied here):
params/published/ms_ecpa_plus/x56.json (md5 4155cd18...) and
params/published/ms_ecpa_plus/binaries.json (md5 950f3304...).

The adapter holds NO physics: it binds parameters with refit_iv.bind and
calls the model's public functions (fitting.predict.solubility / y_h2o,
validation_iv.transfer_molality / rebind_gas / dh_sol,
ms_ecpa_plus.colligative.rho_brine, PlusEngine.phi_osm / psat_brine).
The only adapter-side loop is the transfer-gas y_H2O ladder, because
validation_iv has no y_H2O entry point for the transfer route.

Routes (each is the Paper IV route, ms_ecpa_plus/refit/refit_iv._predict_unit):

* CO2/CH4 solubility and y_h2o -- fitting.predict:
  stability_flash over the feed ladder (0.05, 0.10, 0.02, 0.20, 0.30),
  first genuine two-phase split, degenerate feed-copy guard
  |x_sf - z| < 1e-3 z.  Engine: PYTHON ms_ecpa for ``ecpa_plus_v2``,
  the compiled libecpa_plus for ``ecpa_plus_v2_f`` (the only
  difference between the two entrants, exactly as ecpa_ours /
  ecpa_ours_f).  CO2 carried as salt-free x, CH4 as molality.
* transfer gases n2/h2/c2h6/c3h8 -- validation_iv: the CH4 slot of the
  compiled engine re-bound to the gas on the CURRENT CH4-ion energies
  (Paper IV Sec. 6); solubility with the feed-independence probe,
  y_h2o = first genuine split.  Brine domain
  (NaCl for N2/H2, NaCl or KCl for C3H8/C2H6, water for all) is
  structural: outside it the row is Unsupported.  Compiled engine in
  both entrants (the re-bind acts on the engine's CH4 slot).
* rho -- ms_ecpa_plus.colligative.rho_brine (Python total-mole route,
  single salt); phi_osm and psat_brine -- compiled ecpa_phi_osm /
  ecpa_psat_brine (single salt / NaCl); dh_sol -- validation_iv.dh_sol
  (Koschel route, -R T^2 d/dT [ln phi_CO2^aq - ln phi_CO2^pure],
  x_CO2 = 1e-4).  Same routes in both entrants.

No POLICY guards (ecpa_ours has none either); every Unsupported here is
structural.  ``stress`` is accepted and ignored.

Environment: MS_ECPA_ROOT (the kernel root, multisalt/ of a CPA_and_eCPA_flash
clone; default: the installed ms_ecpa_plus package, bench/models/ms_ecpa_kernel.py).
ECPA_PLUS_X / ECPA_PLUS_BIN override the parameter files (md5-checked).
MS_ECPA_BACKEND must not be 'fortran' for the Python entrant (asserted).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

from bench.core.base import BrineGasModel, FreeParam, Unsupported
from bench.core.conventions import xc_saltfree_to_molality

from .. import ms_ecpa_kernel as _K

#: the kernel root (multisalt/ of a CPA_and_eCPA_flash clone): the ms-eCPA library, the
#: ms-eCPA+ layer (SRK and PR), the route code and the published parameter files
MS_ECPA_ROOT = _K.require()
PLUS_CODE = MS_ECPA_ROOT
#: Published parameters, read from the kernel's own files and pinned by md5.
X_FILE = Path(os.environ.get(
    "ECPA_PLUS_X", str(PLUS_CODE / "params" / "published" / "ms_ecpa_plus"
                       / "x56.json")))
BIN_FILE = Path(os.environ.get(
    "ECPA_PLUS_BIN", str(PLUS_CODE / "params" / "published" / "ms_ecpa_plus"
                         / "binaries.json")))
X_MD5 = "4155cd18d3b84ee6993bcc4c502a8270"
SRK_TRANSFER_KIJ_MD5 = "4a29ecc492b9cc2a052f7c6be22a5cb2"   # params/published/ms_ecpa_plus/transfer_kij.json (Born(T) entrant)
BIN_MD5 = "950f3304c968307dbfaece681c32c391"


def _md5(p):
    import hashlib
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def code_identity() -> dict:
    """Model-code identity for result metadata: commit of the kernel checkout
    (git, or ECPA_PLUS_SHA / MS_ECPA_SHA when the kernel is a copy without git
    metadata) and the md5 of the parameter files and of the compiled library."""
    import subprocess

    def sha(root, env):
        if os.environ.get(env):
            return os.environ[env]
        r = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                           capture_output=True, text=True)
        dirty = subprocess.run(["git", "-C", str(root), "status",
                                "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout
        return r.stdout.strip() + ("+dirty" if dirty.strip() else "")
    lib = PLUS_CODE / "ms_ecpa_plus" / "fortran" / "build"
    libs = sorted(lib.glob("libecpa_plus.*"))
    return {"plus_code": str(PLUS_CODE),
            "plus_sha": sha(PLUS_CODE, "ECPA_PLUS_SHA"),
            "ms_ecpa_root": str(MS_ECPA_ROOT),
            "ms_ecpa_sha": sha(MS_ECPA_ROOT, "MS_ECPA_SHA"),
            "x_file": str(X_FILE), "x_md5": _md5(X_FILE),
            "bin_file": str(BIN_FILE), "bin_md5": _md5(BIN_FILE),
            "lib": str(libs[0]) if libs else None,
            "lib_md5": _md5(libs[0]) if libs else None}

#: vector slots V2 fixes (model definition, not parameters)
FIXED = {"dU_NaSO4_kK": 0.0, "Ehyd_R_K": 0.0}
BIN_NAMES = ("Ak13", "Bk13", "Ck13", "CO2X_B0", "CO2X_B1", "CO2X_B2",
             "Ak12", "Bk12", "Ck12")
_BIN_ABS_HW = {"Ck13": 0.15, "Ck12": 0.15}
CO2X_MODE = 1
TRANSFER = ("n2", "h2", "c2h6", "c3h8", "o2")
#: single-salt patterns (Na, Cl, K, Ca, Mg, SO4)
_SALT_PATTERN = {
    "NaCl": np.array([1.0, 1.0, 0, 0, 0, 0]),
    "KCl": np.array([0, 1.0, 1.0, 0, 0, 0]),
    "CaCl2": np.array([0, 2.0, 0, 1.0, 0, 0]),
    "MgCl2": np.array([0, 2.0, 0, 0, 1.0, 0]),
    "Na2SO4": np.array([2.0, 0, 0, 0, 0, 1.0]),
}

_R = None       # refit_iv module
_V = None       # validation_iv module
_PR = None      # fitting.predict module


def _bin_bracket(name, pub):
    hw = _BIN_ABS_HW.get(name, max(0.5 * abs(pub), 0.05))
    return pub - hw, pub + hw


def _load():
    """Import the ms-eCPA+ route code once per process, with the
    ms-eCPA kernel first on sys.path (refit_iv does this from
    MS_ECPA_ROOT, which must be set BEFORE its import)."""
    global _R, _V, _PR
    if _R is not None:
        return _R, _V, _PR
    old = sys.modules.get("refit_iv")
    if old is not None and getattr(old, "CUBIC", "srk") != "srk":
        raise ImportError("refit_iv is configured for the PR cubic in this process: "
                          "the SRK ms-eCPA+ entrants need their own process")
    os.environ["MS_ECPA_ROOT"] = str(MS_ECPA_ROOT)
    os.environ.setdefault("MS_ECPA_BACKEND", "python")
    for sub in ("ms_ecpa/extensions.py", "ms_ecpa/association.py"):
        if not (MS_ECPA_ROOT / sub).exists():
            raise ImportError(f"{MS_ECPA_ROOT} lacks {sub}: not the "
                              "ms-eCPA kernel")
    _K.identity()                   # the pinned kernel (or MS_ECPA_ALLOW_UNPINNED=1)
    p = str(_K.refit_dir())
    if p not in sys.path:
        sys.path.insert(0, p)
    import refit_iv as R
    import validation_iv as V
    from fitting import predict as PR
    assert Path(R.MS_ECPA) == MS_ECPA_ROOT.resolve(), (R.MS_ECPA,
                                                        MS_ECPA_ROOT)
    import ms_ecpa
    assert Path(ms_ecpa.__file__).resolve().parents[1] == \
        MS_ECPA_ROOT.resolve(), ms_ecpa.__file__
    R.NO_VANTHOFF = True            # chain flag --fixed-ehyd 0
    R.VARIANT = "final"
    _R, _V, _PR = R, V, PR
    return R, V, PR


#: T grid of the beta(T) >= 0 constraint (36 points) and Tc(CO2) as used by
#: ms_ecpa_plus (tau = T / Tc3); read from the model, not restated.
BETA_T_GRID = np.linspace(273.15, 623.15, 36)


def beta_min(binv):
    """min over BETA_T_GRID of beta(tau) = B0 tau^2 + B1 tau + B2."""
    Tc3 = float(_R.P.Tc3)
    tau = BETA_T_GRID / Tc3
    b = (binv["CO2X_B0"] * tau ** 2 + binv["CO2X_B1"] * tau
         + binv["CO2X_B2"])
    return float(b.min())


def _single_salt(mi):
    mi = np.asarray(mi, float)
    if mi.sum() <= 0:
        return None
    for salt, pat in _SALT_PATTERN.items():
        m = mi.max() / pat.max()
        if np.allclose(mi, m * pat, rtol=1e-9, atol=1e-12):
            return salt, float(m)
    return None


class EcpaPlusV2Model(BrineGasModel):
    """ms-eCPA+ V2, gas flashes on the Python ms_ecpa kernel."""

    name = "ecpa_plus_v2"
    engine = "python (gas flashes) / fortran (colligative, transfer)"
    backend = "python"
    references = [
        "Paper IV (Energy & Fuels, in prep): ms-eCPA+ -- ms-eCPA plus "
        "ion hydration; final V2 set (one-acceptor CO2, m-CR1, beta(T); "
        "published transfer-gas kij), 63 parameters "
        "(ms-eCPA kernel, CPA_and_eCPA_flash, ms_ecpa_plus)",
        "ms-eCPA Papers II/III: ms-eCPA library, TPD stability + "
        "K-value flash",
    ]
    last_stats = None

    def __init__(self):
        R, V, PR = _load()
        if self.backend == "python":
            assert os.environ.get("MS_ECPA_BACKEND", "python").lower() \
                != "fortran", "Python entrant under MS_ECPA_BACKEND=fortran"
        assert _md5(X_FILE) == X_MD5, f"{X_FILE}: not the V2 final x"
        assert _md5(BIN_FILE) == BIN_MD5, f"{BIN_FILE}: not the V2 bin"
        self._names56 = list(R.NAMES)
        assert len(self._names56) == 56
        x56 = np.asarray(R.load_x(str(X_FILE)), float)
        for n, v in FIXED.items():
            assert x56[self._names56.index(n)] == v, (n, x56)
        binv = R.load_bin(str(BIN_FILE))
        assert int(binv["CO2X_MODE"]) == CO2X_MODE, binv
        assert not any(k.startswith("kij_") for k in binv), \
            "V2 uses the PUBLISHED transfer kij (no kij_<gas> keys)"
        self._x56_pub = x56
        self._free56 = [n for n in self._names56 if n not in FIXED]
        self._names = self._free56 + list(BIN_NAMES)
        self._pub = np.concatenate(
            [[x56[self._names56.index(n)] for n in self._free56],
             [binv[k] for k in BIN_NAMES]])
        # per-gas transfer refit (bench/models/transfer_switch.py; empty by default)
        from .. import transfer_switch as TS
        self._kij_transfer = self._published_transfer_kij()   # None: Papers II/III kij
        tn, tv = TS.names_and_values(self._kij_transfer, getattr(self, "TRANSFER_GASES", None))
        self._names += tn
        self._pub = np.concatenate([self._pub, tv])
        self._x = self._pub.copy()
        self._lo56 = dict(zip(R.NAMES, R.LO))
        self._hi56 = dict(zip(R.NAMES, R.HI))
        self.stress = False

    def _published_transfer_kij(self):
        """The model's own transfer-gas kij, or None for the published Papers II/III ones."""
        return None

    # ------------------------------------------------------ parameters
    def published_params(self) -> dict:
        return {n: float(v) for n, v in zip(self._names, self._pub)}

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            if k not in self._names:
                raise KeyError(f"unknown parameter {k!r}")
            self._x[self._names.index(k)] = float(v)

    def free_param_spec(self) -> list:
        from .. import transfer_switch as TS
        out = []
        for n, p in zip(self._names, self._pub):
            if n.startswith(TS.PREFIX):
                continue
            if n in self._lo56:
                out.append(FreeParam(n, float(p), float(self._lo56[n]),
                                     float(self._hi56[n]),
                                     note="phase-4 co-fit bracket "
                                          "(brackets_phase4.json)"))
            else:
                lo, hi = _bin_bracket(n, float(p))
                out.append(FreeParam(n, float(p), lo, hi, unit="-",
                                     note="water-gas binary lever, "
                                          "ecpa_ours bracket rule"))
        return out + TS.free_params(self._names, self._pub)

    # ----------------------------------------------------- binding
    def _vectors(self):
        x56 = self._x56_pub.copy()
        for n, v in zip(self._free56, self._x[:len(self._free56)]):
            x56[self._names56.index(n)] = v
        for n, v in FIXED.items():
            x56[self._names56.index(n)] = v
        binv = dict(zip(BIN_NAMES, map(float, self._x[len(self._free56):])))
        binv["CO2X_MODE"] = CO2X_MODE
        return x56, binv

    #: beta(T) >= 0 constraint (betapos entrants only; see BetaPos below)
    beta_pos = False

    def _bind(self):
        """Bind the current 63-vector into the Python library AND this
        process's compiled engine (refit_iv.bind; cached on the key)."""
        R = _R
        x56, binv = self._vectors()
        if self.beta_pos:
            bmin = beta_min(binv)
            if bmin < 0.0:
                raise RuntimeError(f"beta(T) constraint violated: min "
                                   f"beta = {bmin:.4g} < 0 on 273.15-623.15 K")
        R.bind(x56, binv)
        return R._engine()

    @staticmethod
    def _mi6(mi):
        mi = np.nan_to_num(np.asarray(mi, float))
        if mi.shape != (6,):
            raise Unsupported("mi must be the 6-ion molality vector")
        return mi

    # ------------------------------------------------- gas flash route
    def _xsf(self, gas, T, P, mi):
        """Salt-free aqueous gas fraction: fitting.predict.solubility
        (the Paper IV gas route; engine = this entrant's backend)."""
        return _PR.solubility(float(T), float(P), mi, gas, self.backend)

    def _yw(self, gas, T, P, mi):
        return _PR.y_h2o(float(T), float(P), mi, gas, self.backend)

    def _transfer(self, gas, T, P, mi, want_y):
        """Transfer gas through ms_ecpa.transfer (the one definition every model uses) on
        this entrant's compiled engine at the bound parameters: CH4-slot re-binding from
        the model's current CH4-ion energies, the published solves, the brine domain.
        Returns NaN when unsolved (the callers raise)."""
        from ms_ecpa import transfer as TR
        from .. import transfer_switch as TS
        eng = self._bind()
        ov = TS.overrides(gas, self._names, self._x, self._kij_transfer)
        try:
            m, y = TR.evaluate_engine(eng, gas, float(T), float(P), np.asarray(mi, float),
                                      _R.P.R, _R.P.Mw, abm=_V._cubic_abm, **ov)
        except TR.Unsupported as exc:
            raise Unsupported(str(exc)) from None
        except RuntimeError:
            return float("nan")
        return float(y if want_y else m)

    def solubility(self, gas, T_K, P_bar, mi):
        mi = self._mi6(mi)
        if gas in ("co2", "ch4"):
            self._bind()
            xsf = self._xsf(gas, T_K, P_bar, mi)
            self.last_stats = getattr(self, "_stats", None)
            if not np.isfinite(xsf):
                raise RuntimeError(f"ms-eCPA+ V2 {gas} flash: no genuine "
                                   f"split at T={T_K} K, P={P_bar} bar")
            if gas == "co2":        # CO2 carried as salt-free x (Paper IV)
                return float(xc_saltfree_to_molality(xsf))
            # CH4 carried as molality on the library Mw basis
            # (fitting.predict.solubility as_molality=True)
            return float(xsf / ((1.0 - xsf) * _R.P.Mw))
        if gas in TRANSFER:
            v = self._transfer(gas, T_K, P_bar, mi, want_y=False)
            if not np.isfinite(v) or v <= 0:
                raise RuntimeError(f"ms-eCPA+ V2 {gas} transfer flash "
                                   f"unsolved at T={T_K} K, P={P_bar} bar")
            return v
        raise Unsupported(f"gas {gas!r} not parameterized in ms-eCPA+ V2")

    def y_h2o(self, gas, T_K, P_bar, mi):
        mi = self._mi6(mi)
        if gas in ("co2", "ch4"):
            self._bind()
            yw = self._yw(gas, T_K, P_bar, mi)
            if not np.isfinite(yw):
                raise RuntimeError(f"ms-eCPA+ V2 {gas} flash: no gas-phase "
                                   f"water at T={T_K} K, P={P_bar} bar")
            return float(yw)
        if gas in TRANSFER:
            v = self._transfer(gas, T_K, P_bar, mi, want_y=True)
            if not np.isfinite(v):
                raise RuntimeError(f"ms-eCPA+ V2 {gas} transfer flash "
                                   f"unsolved at T={T_K} K, P={P_bar} bar")
            return v
        raise Unsupported(f"gas {gas!r} not parameterized in ms-eCPA+ V2")

    # ------------------------------------------------ gas-free brine
    def rho_brine(self, T_K, P_bar, mi):
        mi = self._mi6(mi)
        ss = ("NaCl", 0.0) if mi.sum() == 0 else _single_salt(mi)
        self._bind()
        from ms_ecpa_plus import colligative as C
        if ss is None:            # mixed brines (and salts outside the named set): six-ion route
            v = C.rho_brine_mi(mi, float(T_K), float(P_bar))
        else:                     # single salts: the published route, unchanged
            v = C.rho_brine(ss[0], ss[1], float(T_K), float(P_bar))
        if not np.isfinite(v):
            raise RuntimeError(f"rho_brine failed {ss or mi.tolist()} T={T_K} P={P_bar}")
        return float(v)

    def phi_osm(self, T_K, P_bar, mi):
        ss = _single_salt(self._mi6(mi))
        if ss is None:
            raise Unsupported("phi_osm: single-salt route only")
        eng = self._bind()
        v = eng.phi_osm(ss[0], ss[1], float(T_K), float(P_bar) * 1e5)
        if not np.isfinite(v):
            raise RuntimeError(f"phi_osm failed {ss} T={T_K}")
        return float(v)

    def psat_brine(self, T_K, mi):
        """Brine saturation pressure [bar] (compiled ecpa_psat_brine,
        NaCl; the Paper IV psat route, bracket anchor = IAPWS aux)."""
        mi = self._mi6(mi)
        eng = self._bind()
        T = float(T_K)
        # any six-ion brine: ecpa_psat_brine_mi (x_w = 1/(1 + Mw*sum(mi))); for water and
        # NaCl it is bit-identical to the former NaCl-only call
        v = eng.psat_brine_mi(T, mi, _R._psat_aux(T))
        if not np.isfinite(v) or v <= 0:
            raise RuntimeError(f"psat_brine failed mi={mi.tolist()} T={T}")
        return float(v)          # ecpa_psat_brine_mi returns bar

    def dh_sol(self, gas, T_K, P_MPa, mi):
        if gas != "co2":
            raise Unsupported("dh_sol: CO2 (Koschel route) only")
        eng = self._bind()
        v = _V.dh_sol(eng, float(T_K), float(P_MPa) * 10.0,
                      self._mi6(mi))
        if not np.isfinite(v):
            raise RuntimeError(f"dh_sol failed T={T_K} P={P_MPa} MPa")
        return float(v)


class EcpaPlusV2FortranModel(EcpaPlusV2Model):
    """ms-eCPA+ V2 with the gas flashes on the compiled engine: the
    refit evaluator (twin of ecpa_ours_f).  Everything else inherited."""

    name = "ecpa_plus_v2_f"
    engine = "fortran"
    backend = "fortran"


class EcpaPlusV2VleModel(EcpaPlusV2Model):
    """Cost-sweep-only route-parity variant (as ecpa_ours_vle): the bare
    Python K-value flash (ms_ecpa.flash_kv, the library's public entry
    point) from the Wilson start, no TPD stage, over the same feed ladder
    and degenerate-split guard as fitting.predict.  Timing harness only
    (benchmark-specific, so it lives here); NOT for accuracy scorecards.
    Interface request: a backend="python-vle" option in
    fitting.predict._flash would remove this adapter-side ladder."""

    name = "ecpa_plus_v2_vle"

    def _ladder(self, gas, T, P, mi):
        from ms_ecpa import flash_kv
        k = 2 if gas == "co2" else 1
        self._stats = None
        for zg in _PR.Z_GAS_RETRIES:
            z = np.zeros(3)
            z[0], z[k] = 1.0 - zg, zg
            try:
                fr = flash_kv(float(T), float(P), z, np.asarray(mi, float))
            except Exception:
                continue
            if not (fr.converged and 0.0 < fr.beta < 1.0):
                continue
            xH, xg = float(fr.x_aq[0]), float(fr.x_aq[k])
            if xH + xg <= 0 or abs(xg / (xH + xg) - zg) < 1e-3 * zg:
                continue
            self._stats = {"outer_iters": int(fr.n_iter_ssi)
                           + int(fr.n_iter_newton),
                           "inner_iters": None, "helmholtz_evals": None,
                           "n_iter_ssi": int(fr.n_iter_ssi),
                           "n_iter_newton_polish": int(fr.n_iter_newton),
                           "tpd_iters": 0}
            return xg / (xH + xg), float(fr.y_gas[0])
        return None

    def _xsf(self, gas, T, P, mi):
        r = self._ladder(gas, T, P, mi)
        return float("nan") if r is None else r[0]

    def _yw(self, gas, T, P, mi):
        r = self._ladder(gas, T, P, mi)
        return float("nan") if r is None else r[1]


# ---------------------------------------------------------------------------
# beta(T) >= 0 variants (author decision 2026-09-29, after the u1 refit drove
# beta negative).  Constraint, part of the model definition, enforced in the
# harness: at any parameter vector whose beta(T) is negative anywhere on the
# 36-point grid 273.15-623.15 K, every row raises RuntimeError, which the
# refit scores as an unconverged row (10-sigma penalty each) -- a hard
# barrier.  Inactive wherever beta >= 0, so values there are identical to
# the unconstrained entrants.

class EcpaPlusV2BetaPosModel(EcpaPlusV2Model):
    name = "ecpa_plus_v2_betapos"
    beta_pos = True


class EcpaPlusV2BetaPosFortranModel(EcpaPlusV2FortranModel):
    name = "ecpa_plus_v2_betapos_f"
    beta_pos = True


# ------------------------------------------------------------------ Born(T) variant
# ms-eCPA+ with the divalent-brine extension: temperature-dependent Born radius and Peneloux
# shift of Ca2+ and Mg2+.  The laws, and the code that applies them, live in ms-eCPA
# (ms_ecpa_plus/born.py; published values params/published/ms_ecpa_plus[_pr]/born_laws.json).
# Their eight constants (b1, b2, dA, dC per ion; R_B(T) = R_B(298.15)(1 + b1 x + b2 x^2),
# x = (T - 298.15)/100) are FREE parameters of these entrants, so a
# cross-validation fold refits them on its own fitting laboratories only.
BORN_IONS = {"Ca": 3, "Mg": 4}
BORN_KEYS = ("b1", "b2", "dA", "dC")
#: brackets; b1 and b2 are dimensionless, dA and dC in cm3/mol (y = (T - 298.15 K)/Tc_water)
BORN_BRACKETS = {"b1": (-1.0, 2.0), "b2": (-1.0, 1.0), "dA": (-150.0, 50.0), "dC": (-150.0, 150.0)}


def born_names():
    return [f"born_{k}_{ion}" for ion in BORN_IONS for k in BORN_KEYS]


class BornLawMixin:
    """Adds the eight Born(T) constants to the parameter vector of an ms-eCPA+ entrant and
    applies them, through ms_ecpa_plus.born, after every bind."""
    born_pr = False

    def _born_init(self):
        from ms_ecpa_plus import born
        law = born.load_law(pr=self.born_pr)
        pub = [law[BORN_IONS[ion]][BORN_KEYS.index(k)] for ion in BORN_IONS for k in BORN_KEYS]
        self._names = list(self._names) + born_names()
        self._pub = np.concatenate([self._pub, pub])
        self._x = self._pub.copy()

    def _born_law(self):
        v = dict(zip(self._names, self._x))
        return {i: tuple(float(v[f"born_{k}_{ion}"]) for k in BORN_KEYS)
                for ion, i in BORN_IONS.items()}

    def _born_apply(self, R, eng):
        from ms_ecpa_plus import born
        law = self._born_law()
        key = (R._BOUND, id(eng), tuple(sorted(law.items())))
        if getattr(R, "_born_applied", None) == key:
            return
        born.apply(law, eng, pr=self.born_pr)
        R._born_applied = key

    def free_param_spec(self) -> list:
        names = born_names()
        # the base spec walks every name of the vector and would give these the binary
        # bracket rule; replace those entries by the Born(T) brackets
        out = [f for f in super().free_param_spec() if f.name not in names]
        for n, p in zip(names, self._pub[-len(names):]):
            lo, hi = BORN_BRACKETS[n.split("_")[1]]
            out.append(FreeParam(n, float(p), lo, hi,
                                 unit=("cm3/mol" if n.split("_")[1] in ("dA", "dC") else "-"),
                                 note="Born(T) law of Ca2+/Mg2+ (ms_ecpa_plus.born)"))
        return out


class EcpaPlusV2BornFortranModel(BornLawMixin, EcpaPlusV2BetaPosFortranModel):
    name = "ecpa_plus_v2_born_f"
    born_pr = False
    #: transfer gases whose kij and ion scalings are free parameters (fitted per fold)
    TRANSFER_GASES = ("n2", "h2", "c2h6", "c3h8")

    def _published_transfer_kij(self):
        """params/published/ms_ecpa_plus/transfer_kij.json of ms-eCPA (refitted on the reliable
        salt-free data of GasBrineBench v1.2, bench/fit_transfer_kij.py)."""
        f = MS_ECPA_ROOT / "params" / "published" / "ms_ecpa_plus" / "transfer_kij.json"
        assert _md5(f) == SRK_TRANSFER_KIJ_MD5, f"{f}: md5 {_md5(f)} != pinned"
        return {g: tuple(v) for g, v in json.loads(f.read_text()).items()}

    def __init__(self):
        super().__init__()
        self._born_init()

    def _bind(self):
        eng = super()._bind()
        self._born_apply(_R, eng)
        return eng


# ------------------------------------------------------------------ control entrants (PR paper)
class EcpaPlusV2NoBornFortranModel(EcpaPlusV2BetaPosFortranModel):
    """Control: the final SRK entrant WITHOUT the Born(T) law (same transfer-gas parameters and
    protocol), to measure what the law adds."""
    name = "ecpa_plus_v2_noborn_f"
    TRANSFER_GASES = EcpaPlusV2BornFortranModel.TRANSFER_GASES
    _published_transfer_kij = EcpaPlusV2BornFortranModel._published_transfer_kij


class EcpaPlusV2BornSymFortranModel(EcpaPlusV2BornFortranModel):
    """Control: the final SRK entrant with the pure-component treatment of the PR entrant:
    water refitted to the PR water objective (bench/controls/srk_water_sym.json) and CO2 from
    critical properties (bench/controls/srk_pure.py)."""
    name = "ecpa_plus_v2_born_sym_f"
    _sym_key = None

    def _bind(self):
        eng = super()._bind()
        key = (_R._BOUND, id(eng))
        if self._sym_key != key:
            from ...controls import srk_pure as SP
            w = json.loads(SP.OUT.read_text())
            vals = {k: w[k] for k in ("b1", "a01", "c11", "bettaW")}
            vals.update(SP.critical_co2())
            SP.apply(vals, eng)
            self._sym_key = key
        return eng
