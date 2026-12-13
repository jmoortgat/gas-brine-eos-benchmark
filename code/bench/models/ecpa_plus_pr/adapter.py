"""ms-eCPA+(PR) -- ms-eCPA+ V2 with the Peng-Robinson cubic in place of
SRK -- on the frozen benchmark contract. The physics lives in the ms-eCPA
kernel (CPA_and_eCPA_flash, see bench/models/ms_ecpa_kernel.py): the
``ms_ecpa_plus.pr`` package and ``ms_ecpa_plus/refit/refit_iv.py`` with the PR
cubic; it is only imported here, never copied.

Model
-----
Everything as the V2 entrant (models/ecpa_plus_v2/adapter.py): one
acceptor site on CO2 (CO2X_MODE = 1), m-CR1 cross energy, fitted
beta(T) = B0 tau^2 + B1 tau + B2; dU(Na,SO4)/R = 0 and E_hyd/R = 0 with
the van 't Hoff law off (model definition).  Differences, all inside
the model package:

* PR cubic (ms_ecpa_pr fork / libecpa_plus_pr), selected with
  refit_iv.set_cubic("pr", PR_WATER);
* PR water set with eps_w held at the SRK value
  (ms_ecpa_plus/pr/params/pr_water_epsSRK.json = water set E);
* transfer gases N2/H2/C2H6/C3H8 carry the PR-refitted gas-water kij
  (params/published/ms_ecpa_plus_pr/transfer_kij.json), passed to refit_iv.bind as the
  ``kij_<gas>_<i>`` keys and applied after the CH4-slot re-bind exactly
  as refit_iv._predict_unit does.  They are FIXED here (as V2 holds its
  published transfer kij fixed).

Published parameters (the PR paper's final set, read from the kernel's
files, md5-pinned): params/published/ms_ecpa_plus_pr/x56.json (56-vector),
binaries.json and transfer_kij.json.

Free parameters: the same 63 as ecpa_plus_v2_betapos (54 of the 56-vector,
phase-4 brackets from ms_ecpa_plus/refit/brackets_phase4.json, and the
9 water-gas levers with the ecpa_ours bracket rule around the PR
published values), with the same beta(T) >= 0 constraint on 273.15-623.15
K (hard barrier: every row raises at a violating vector).

Routes: as ecpa_plus_v2, on the PR engines --
* CO2/CH4 solubility, y_h2o: Fortran entrant = fitting.predict with
  backend "fortran", whose engine refit_iv._engine() sets to the PR
  PlusEngine (the PR paper's route); Python entrant = the same feed
  ladder and degenerate-split guard (fitting.predict.Z_GAS_RETRIES)
  around the PR fork's ms_ecpa_pr.stability.stability_flash -- an
  adapter-side ladder because fitting.predict's python branch imports
  the SRK ms_ecpa;
* transfer gases, phi_osm, psat_brine, dh_sol: compiled PR engine in both;
* rho: ms_ecpa_plus.colligative.rho_brine after colligative.set_cubic("pr").

Environment: MS_ECPA_ROOT (the kernel root, multisalt/ of a CPA_and_eCPA_flash
clone; default: the installed ms_ecpa_plus package, bench/models/ms_ecpa_kernel.py),
ECPA_PR_X / ECPA_PR_BIN / ECPA_PR_KIJ (parameter files, md5-checked),
ECPA_PR_SHA / MS_ECPA_SHA when the kernel is a copy without git metadata.
Cannot share a process with the SRK ms-eCPA+ entrants (both import a
module named refit_iv; asserted).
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

#: the kernel root (multisalt/ of a CPA_and_eCPA_flash clone); see ecpa_plus_v2/adapter.py
MS_ECPA_ROOT = _K.require()
PR_CODE = MS_ECPA_ROOT
_RES = PR_CODE / "params" / "published" / "ms_ecpa_plus_pr"
X_FILE = Path(os.environ.get("ECPA_PR_X", str(_RES / "x56.json")))
BIN_FILE = Path(os.environ.get("ECPA_PR_BIN", str(_RES / "binaries.json")))
KIJ_FILE = Path(os.environ.get("ECPA_PR_KIJ", str(_RES / "transfer_kij.json")))
PR_WATER = "pr_water_epsSRK.json"
X_MD5 = "5844b5a0bf812233f71565e2d88ce47c"   # params/published/ms_ecpa_plus_pr/x56.json
BIN_MD5 = "01b58814956852c5071bd1c0547c4ad7"
KIJ_MD5 = "25320d17ba5b538c4f799c46eb151c53"
WATER_MD5 = "e6068d990753bf5f424a037e856fd552"


def _md5(p):
    import hashlib
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _water_path():
    return PR_CODE / "ms_ecpa_plus" / "pr" / "params" / PR_WATER


def _lib_path():
    ext = "dylib" if sys.platform == "darwin" else "so"
    return (PR_CODE / "ms_ecpa_plus" / "pr" / "fortran" / "build_plus"
            / f"libecpa_plus_pr.{ext}")


def code_identity() -> dict:
    """Model-code identity for result metadata."""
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
    lib = _lib_path()
    return {"pr_code": str(PR_CODE), "pr_sha": sha(PR_CODE, "ECPA_PR_SHA"),
            "ms_ecpa_root": str(MS_ECPA_ROOT),
            "ms_ecpa_sha": sha(MS_ECPA_ROOT, "MS_ECPA_SHA"),
            "x_file": str(X_FILE), "x_md5": _md5(X_FILE),
            "bin_file": str(BIN_FILE), "bin_md5": _md5(BIN_FILE),
            "kij_file": str(KIJ_FILE), "kij_md5": _md5(KIJ_FILE),
            "water_file": str(_water_path()),
            "water_md5": _md5(_water_path()),
            "lib": str(lib), "lib_md5": _md5(lib) if lib.exists() else None}


FIXED = {"dU_NaSO4_kK": 0.0, "Ehyd_R_K": 0.0}
BIN_NAMES = ("Ak13", "Bk13", "Ck13", "CO2X_B0", "CO2X_B1", "CO2X_B2",
             "Ak12", "Bk12", "Ck12")
_BIN_ABS_HW = {"Ck13": 0.15, "Ck12": 0.15}
CO2X_MODE = 1
TRANSFER = ("n2", "h2", "c2h6", "c3h8")
_SALT_PATTERN = {
    "NaCl": np.array([1.0, 1.0, 0, 0, 0, 0]),
    "KCl": np.array([0, 1.0, 1.0, 0, 0, 0]),
    "CaCl2": np.array([0, 2.0, 0, 1.0, 0, 0]),
    "MgCl2": np.array([0, 2.0, 0, 0, 1.0, 0]),
    "Na2SO4": np.array([2.0, 0, 0, 0, 0, 1.0]),
}
BETA_T_GRID = np.linspace(273.15, 623.15, 36)

_R = None       # refit_iv (PR mode)
_V = None       # validation_iv
_PR = None      # fitting.predict
_PKG = None     # ms_ecpa_pr fork


def _bin_bracket(name, pub):
    hw = _BIN_ABS_HW.get(name, max(0.5 * abs(pub), 0.05))
    return pub - hw, pub + hw


def _load():
    global _R, _V, _PR, _PKG
    if _R is not None:
        return _R, _V, _PR, _PKG
    # refit_iv holds process-wide state (the cubic, the compiled engine).  Since the one
    # code base (2026-10-02) both entrants import the SAME refit_iv, so the old test on its
    # file path no longer separates them: refuse any refit_iv another entrant configured.
    old = sys.modules.get("refit_iv")
    if old is not None and (getattr(old, "CUBIC", "srk") != "pr"
                            or getattr(old, "_ENG", None) is not None):
        raise ImportError(f"refit_iv is already configured by another entrant (cubic "
                          f"{getattr(old, 'CUBIC', '?')}): the PR entrant needs its own process")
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
    assert Path(R.CODE).resolve() == PR_CODE.resolve(), R.CODE
    assert Path(R.MS_ECPA) == MS_ECPA_ROOT.resolve(), R.MS_ECPA
    assert _md5(_water_path()) == WATER_MD5, _water_path()
    R.set_cubic("pr", PR_WATER)
    R.NO_VANTHOFF = True            # chain flag --fixed-ehyd 0
    R.VARIANT = "final"
    import validation_iv as V
    from fitting import predict as PR
    import ms_ecpa
    import ms_ecpa_plus
    from ms_ecpa_plus import pr as PRF
    assert Path(ms_ecpa.__file__).resolve().parents[1] == \
        MS_ECPA_ROOT.resolve(), ms_ecpa.__file__
    assert Path(ms_ecpa_plus.__file__).resolve().parents[1] == \
        PR_CODE.resolve(), ms_ecpa_plus.__file__
    assert getattr(ms_ecpa_plus, "HAS_ASSOC_HOOK", False), \
        "ms_ecpa without the association hook"
    pkg = PRF.load()
    assert R.CUBIC == "pr" and V.CUBIC == "pr"
    assert Path(pkg.parameters.WATER_SOURCE).name == PR_WATER, \
        pkg.parameters.WATER_SOURCE
    assert Path(PRF.plus_lib()).resolve() == _lib_path().resolve()
    _R, _V, _PR, _PKG = R, V, PR, pkg
    return R, V, PR, pkg


def beta_min(binv):
    tau = BETA_T_GRID / float(_R.P.Tc3)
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


class EcpaPlusPRModel(BrineGasModel):
    """ms-eCPA+(PR), gas flashes on the Python PR fork."""

    name = "ecpa_plus_pr"
    engine = "python (gas flashes) / fortran (colligative, transfer)"
    backend = "python"
    beta_pos = True
    references = [
        "ms-eCPA+(PR) (PR paper, Ind. Eng. Chem. Res. 2026): ms-eCPA+ V2 with the "
        "Peng-Robinson cubic, water set E (eps_w at the SRK value); "
        "ms-eCPA kernel, CPA_and_eCPA_flash",
        "ms-eCPA Papers II/III: ms-eCPA library",
    ]
    last_stats = None

    def __init__(self):
        R, V, PR, pkg = _load()
        for f, h in ((X_FILE, X_MD5), (BIN_FILE, BIN_MD5),
                     (KIJ_FILE, KIJ_MD5)):
            assert _md5(f) == h, f"{f}: md5 {_md5(f)} != pinned {h}"
        self._names56 = list(R.NAMES)
        assert len(self._names56) == 56
        x56 = np.asarray(R.load_x(str(X_FILE)), float)
        for n, v in FIXED.items():
            assert x56[self._names56.index(n)] == v, (n, x56)
        binv = R.load_bin(str(BIN_FILE))
        assert int(binv["CO2X_MODE"]) == CO2X_MODE, binv
        kij = json.loads(KIJ_FILE.read_text())
        assert set(kij) == set(TRANSFER), kij
        self._kij = {f"kij_{g}_{i}": float(kij[g][i])
                     for g in TRANSFER for i in range(3)}
        self._x56_pub = x56
        self._free56 = [n for n in self._names56 if n not in FIXED]
        self._names = self._free56 + list(BIN_NAMES)
        self._pub = np.concatenate(
            [[x56[self._names56.index(n)] for n in self._free56],
             [binv[k] for k in BIN_NAMES]])
        # per-gas transfer refit (bench/models/transfer_switch.py; empty by default)
        from .. import transfer_switch as TS
        self._kij_transfer = {g: tuple(self._kij[f"kij_{g}_{i}"] for i in range(3)) for g in TRANSFER}
        tn, tv = TS.names_and_values(self._kij_transfer, getattr(self, "TRANSFER_GASES", None))
        self._names += tn
        self._pub = np.concatenate([self._pub, tv])
        self._x = self._pub.copy()
        self._lo56 = dict(zip(R.NAMES, R.LO))
        self._hi56 = dict(zip(R.NAMES, R.HI))
        self.stress = False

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
        binv.update(self._kij)
        return x56, binv

    def _bind(self):
        R = _R
        x56, binv = self._vectors()
        if self.beta_pos:
            bmin = beta_min(binv)
            if bmin < 0.0:
                raise RuntimeError(f"beta(T) constraint violated: min "
                                   f"beta = {bmin:.4g} < 0 on 273.15-623.15 K")
        R.bind(x56, binv)
        eng = R._engine()
        assert _PR._ENGINE is eng, "fitting.predict not on the PR engine"
        return eng

    @staticmethod
    def _mi6(mi):
        mi = np.nan_to_num(np.asarray(mi, float))
        if mi.shape != (6,):
            raise Unsupported("mi must be the 6-ion molality vector")
        return mi

    # ------------------------------------------------- gas flash route
    def _flash_py(self, T, P, z, mi):
        """fitting.predict._flash's python branch, on the PR fork."""
        r = _PKG.stability.stability_flash(float(T), float(P),
                                           np.asarray(z, float),
                                           np.asarray(mi, float),
                                           salinity_convention="as-aqueous")
        if r.phases != 2 or r.flash_result is None \
                or not r.flash_result.converged:
            return None
        fr = r.flash_result
        return fr.x_aq, fr.y_gas

    def _ladder_py(self, gas, T, P, mi, want_y):
        """fitting.predict.solubility / y_h2o ladder + guards."""
        k = 2 if gas == "co2" else 1
        for zg in _PR.Z_GAS_RETRIES:
            z = np.zeros(3)
            z[0], z[k] = 1.0 - zg, zg
            out = self._flash_py(T, P, z, mi)
            if out is None:
                continue
            xH, xg = float(out[0][0]), float(out[0][k])
            if xH + xg <= 0:
                continue
            xsf = xg / (xH + xg)
            if abs(xsf - zg) < 1e-3 * max(zg, 1e-6):
                continue
            if not want_y:
                return xsf
            yw = float(out[1][0])
            if np.isfinite(yw) and 0.0 < yw < 1.0:
                return yw
        return float("nan")

    def _xsf(self, gas, T, P, mi):
        if self.backend == "python":
            return self._ladder_py(gas, T, P, mi, want_y=False)
        return _PR.solubility(float(T), float(P), mi, gas, "fortran")

    def _yw(self, gas, T, P, mi):
        if self.backend == "python":
            return self._ladder_py(gas, T, P, mi, want_y=True)
        return _PR.y_h2o(float(T), float(P), mi, gas, "fortran")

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
            if not np.isfinite(xsf):
                raise RuntimeError(f"ms-eCPA+(PR) {gas} flash: no genuine "
                                   f"split at T={T_K} K, P={P_bar} bar")
            if gas == "co2":
                return float(xc_saltfree_to_molality(xsf))
            return float(xsf / ((1.0 - xsf) * _R.P.Mw))
        if gas in TRANSFER:
            v = self._transfer(gas, T_K, P_bar, mi, want_y=False)
            if not np.isfinite(v) or v <= 0:
                raise RuntimeError(f"ms-eCPA+(PR) {gas} transfer flash "
                                   f"unsolved at T={T_K} K, P={P_bar} bar")
            return v
        raise Unsupported(f"gas {gas!r} not parameterized in ms-eCPA+(PR)")

    def y_h2o(self, gas, T_K, P_bar, mi):
        mi = self._mi6(mi)
        if gas in ("co2", "ch4"):
            self._bind()
            yw = self._yw(gas, T_K, P_bar, mi)
            if not np.isfinite(yw):
                raise RuntimeError(f"ms-eCPA+(PR) {gas} flash: no gas-phase "
                                   f"water at T={T_K} K, P={P_bar} bar")
            return float(yw)
        if gas in TRANSFER:
            v = self._transfer(gas, T_K, P_bar, mi, want_y=True)
            if not np.isfinite(v):
                raise RuntimeError(f"ms-eCPA+(PR) {gas} transfer flash "
                                   f"unsolved at T={T_K} K, P={P_bar} bar")
            return v
        raise Unsupported(f"gas {gas!r} not parameterized in ms-eCPA+(PR)")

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
        v = _V.dh_sol(eng, float(T_K), float(P_MPa) * 10.0, self._mi6(mi))
        if not np.isfinite(v):
            raise RuntimeError(f"dh_sol failed T={T_K} P={P_MPa} MPa")
        return float(v)


class EcpaPlusPRFortranModel(EcpaPlusPRModel):
    """Gas flashes on libecpa_plus_pr: the refit evaluator."""

    name = "ecpa_plus_pr_f"
    engine = "fortran"
    backend = "fortran"


class EcpaPlusPRVleModel(EcpaPlusPRModel):
    """Cost-sweep-only route-parity variant (twin of ecpa_plus_v2_vle):
    the bare K-value flash (flash_kv of the PR fork) from the Wilson
    start, no TPD stage, over the same feed ladder and degenerate-split
    guard as the scoring route.  Timing harness only; NOT for accuracy
    scorecards."""

    name = "ecpa_plus_pr_vle"

    def _flash_py(self, T, P, z, mi):
        fr = _PKG.flash.flash_kv(float(T), float(P), np.asarray(z, float),
                                 np.asarray(mi, float))
        if not (fr.converged and 0.0 < fr.beta < 1.0):
            return None
        self.last_stats = {"outer_iters": int(fr.n_iter_ssi)
                           + int(fr.n_iter_newton),
                           "inner_iters": None, "helmholtz_evals": None,
                           "n_iter_ssi": int(fr.n_iter_ssi),
                           "n_iter_newton_polish": int(fr.n_iter_newton),
                           "tpd_iters": 0}
        return fr.x_aq, fr.y_gas


# ------------------------------------------------------------------ Born(T) variant
# ms-eCPA+(PR) with the divalent-brine extension: laws and code in ms-eCPA
# (ms_ecpa_plus/born.py, params/published/ms_ecpa_plus_pr/born_laws.json); the eight
# constants are free parameters (BornLawMixin, ecpa_plus_v2.adapter).
from ..ecpa_plus_v2.adapter import BornLawMixin  # noqa: E402


class EcpaPlusPRBornFortranModel(BornLawMixin, EcpaPlusPRFortranModel):
    name = "ecpa_plus_pr_born_f"
    born_pr = True
    #: transfer gases whose kij and ion scalings are free parameters (fitted per fold)
    TRANSFER_GASES = ("n2", "h2", "c2h6", "c3h8")

    def __init__(self):
        super().__init__()
        self._born_init()

    def _bind(self):
        eng = super()._bind()
        self._born_apply(_R, eng)
        return eng


class EcpaPlusPRNoBornFortranModel(EcpaPlusPRFortranModel):
    """Control: the final PR entrant WITHOUT the Born(T) law (same transfer-gas parameters)."""
    name = "ecpa_plus_pr_noborn_f"
    TRANSFER_GASES = EcpaPlusPRBornFortranModel.TRANSFER_GASES
