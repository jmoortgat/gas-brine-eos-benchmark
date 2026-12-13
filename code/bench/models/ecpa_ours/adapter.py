"""Adapter wrapping the ms-eCPA ``ecpa_ms`` production library into
the frozen benchmark interface.

Model = Paper IV's 56-parameter phase-4 co-fit optimum (variant
``allst_a``): the 27 config-C water-ion parameters (sigma, R_B, dU_w,
alpha0_Mg, B_Pen, dU(Na,SO4), Ehyd_R) + 24 gas-ion energies (A+B for
CO2 and CH4) + hydration-strength scale s_hyd + the four NaCl water-ion
temperature coefficients (alfa/Talfa for Na, Cl).  For the benchmark
refit axis the free set is extended (2026-09-12) by the 9 water-gas
BINARY scalars (CO2-H2O kij(T)/S13(T), CH4-H2O kij(T); see the
BIN_NAMES block below) at their published Papers I-III values, so the
y_h2o data family can constrain them like every other entrant's
binaries; at published values they are bit-identical pass-throughs.  Parameter vector,
brackets and the exact library-rebinding mapping are those of
``pilot_studies/phase4_cofit_2026_07/phase4_cofit.py`` (apply_library_x),
loaded here with PHASE4_SHYD=1 and PHASE4_TCOEF=1 -- identical to the
validation pipeline that produced
the phase-4 checkpoint ``phase4_allst_a.json`` and the
``gas_predictions_{co2,ch4}_allst_a.csv`` / ``vpsat_curves_allst_a.csv``
artifacts (regression-tested in tests/test_ecpa_ours.py).

Property routes (each cites the validated pipeline function it mirrors):

* solubility("co2") -- ``phase4_cofit._co2_flash_point`` (reused
  directly): stability_flash with the Part-1 z_CO2 retry ladder
  (0.05, 0.10, 0.02, 0.20, 0.30), first 2-phase result, salt-free
  xc_W = x_CO2/(x_H2O + x_CO2); converted to molality by
  ``bench.core.conventions.xc_saltfree_to_molality``.
* solubility("ch4") -- direct ``ecpa_ms.solve_elv(T, P, YC=0, mi)``,
  the same per-point solve used inside ``phase4_cofit._ch4_curve``
  (the validation's smooth-curve convention evaluates exactly this
  at grid pressures; the test reproduces the published curve+interp
  numbers with this solve).
* y_h2o -- CO2: gas-phase H2O mole fraction of the same
  stability_flash result; CH4: ``solve_elv(...).x1h``.
* solubility/y_h2o for the TRANSFER GASES (n2, h2, c2h6, c3h8) --
  the Papers II/III additional-gas route: slot-2 (CH4-slot) rebind of
  the PRISTINE library through the published pilot modules, then the
  pilots' own z-retry stability_flash ladder (H2: the pilot's
  _predict_point with its feed-independence check and near-dew
  rescue).  Provenance, published constants, brine-domain guards and
  the identical-across-entrants property are documented in
  bench/models/ecpa_ours/transfer_gases.py.  Prediction-only: the
  transfer constants are NOT in published_params (so the cache hash
  is unchanged) and never enter any refit free set.
* psat_brine -- water-isofugacity brentq between the brine liquid and
  pure steam, generalized from
  ``pilot_studies/trend_fix_2026_09/trend_model._psat_library``
  (same xtol/rtol/bracket; IAPWS-95 auxiliary equation anchor,
  Wagner-Pruss 2002 Eq. 2.5).
* phi_osm / rho_brine -- the phase-4 colligative ORACLE route
  (Gibbs-Duhem-consistent total-mole assembly with the trend_model
  UNIFORM+TCOEF patch stack), i.e. ``phase4_cofit.eval_any`` with
  ("phi", salt, T, P_Pa, (m,)) / ("rho", salt, ((m, T_K, P_bar),))
  specs -- exactly the route behind the validated phi/rho block tables
  (chosen over the plainer lnphi_aq a_w route because it IS the
  validated pipeline; the two agree within the documented 1-3 %
  kernel-vs-oracle envelope).  Single-salt brines only (the oracle's
  n_vec is per-salt); mixed brines raise Unsupported.
* dh_sol -- NotAvailable (inherited default).

Thread-safety: the underlying pipeline mutates ``ecpa_ms.parameters``
in place and restores it in ``finally`` blocks; calls are stateless
w.r.t. the library but NOT re-entrant across threads.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

from bench.core.base import (BrineGasModel, FreeParam, NotAvailable,
                             Unsupported)
from bench.core.conventions import xc_saltfree_to_molality
from . import transfer_gases
from .transfer_gases import TRANSFER_GASES

# --------------------------------------------------------------- paths
#: The ms-eCPA production library lives outside this repository.  The
#: location is resolved by kernel_pin / ms_ecpa_kernel (installed package or
#: MS_ECPA_ROOT).  The path is NOT a free choice:
#: the kernel it points at is part of the model, so a refit must
#: record the md5 of what it loaded (bench/run_refit.py fingerprints
#: MS_CODE alongside the benchmark's own sources).
#:
#: The kernel is pinned to one commit (kernel_pin.py, ms_ecpa_kernel.py);
#: KERNEL records what loaded.
from .kernel_pin import KERNEL, MS_CODE  # noqa: E402
PILOT = MS_CODE / "pilot_studies" / "phase4_cofit_2026_07"
#: Paper-IV development checkpoint: phase-4 variant allst_a (56-vector).
#: The phase-4 harness and this checkpoint are not part of the public
#: kernel, so the historical ``ecpa_ours`` entrant cannot run from this
#: repository; no Paper V number depends on it.
CHECKPOINT = PILOT / "checkpoints" / "phase4_allst_a.json"

# ------------------------------------------- water-gas binary levers
# The 9 binary-interaction scalars added (2026-09-12) to the refit
# free set on top of the 56 checkpoint parameters, so the benchmark
# refit can move the water-gas binaries that the y_h2o family
# constrains (bench/results/yh2o_reconciliation/report.md: S13(T) is
# the y-selective lever, kij(T) secondary):
#
#   CO2-H2O  kij(T) = Ak13*t3^2 + Bk13*t3 + Ck13,  t3 = T/Tc3
#            (Tc3 = 304.4 K, CO2 critical T; Coelho-2025 fit)
#   CO2-H2O  solvation strength S13(T) = AS13*t3^2 + BS13*t3 + CS13
#            (multiplies DELTA_water in the water-CO2 cross-
#            association; slightly negative below ~285 K already at
#            the published coefficients)
#   CH4-H2O  kij(T) = Ak12*t1^2 + Bk12*t1 + Ck12,  t1 = T/Tc1
#            (Tc1 = 647.29 K, WATER critical T -- note the different
#            reducing temperature; Papers II/III fit)
#
# Mechanics: ecpa_ms binds these scalars at IMPORT time in lnphi.py
# and eos.py (`from .parameters import *`), so mutating
# ecpa_ms.parameters alone is invisible to the kernels.  Exactly like
# the library's own paper1_config._SCALARS pattern, the values are
# rebound by setattr on each consumer module inside _apply() and
# restored to the pristine (shipped Papers I-III) values in
# _restore() -- same never-leak bracketing as apply_library_x, so
# ecpa_paperII (pristine-state entrant) is unaffected.
BIN_NAMES = ("Ak13", "Bk13", "Ck13", "AS13", "BS13", "CS13",
             "Ak12", "Bk12", "Ck12")

#: refit brackets for the binary block (documented choice):
#: * kij polynomial A/B coefficients (slope/curvature): published
#:   +-50% (floored at +-0.05 half-width so a near-zero published
#:   value can never yield a degenerate bracket);
#: * kij CONSTANT terms Ck13/Ck12: published +-0.15 absolute -- a
#:   uniform kij(T) shift of the classic +-0.15 kij magnitude;
#: * S13 A/B coefficients: published +-50% (same floor);
#: * S13 constant term CS13: published +-0.05 absolute -- S13 itself
#:   spans ~0.005-0.095 over 284-532 K, so +-50% of the tiny
#:   published -0.009094 would be a dead lever, while +-0.05 moves
#:   S13 by roughly its full dynamic range without allowing the
#:   strongly negative (unphysical association) regime.
_BIN_ABS_HW = {"Ck13": 0.15, "Ck12": 0.15, "CS13": 0.05}


def _bin_bracket(name, pub):
    hw = _BIN_ABS_HW.get(name, max(0.5 * abs(pub), 0.05))
    return pub - hw, pub + hw


#: feed-copy artifact tolerance: a fake two-phase split preserves the
#: feed H2O:CO2 ratio, i.e. salt-free xc == zC.  Same constant and same
#: value as the Fortran backend's DEGENERATE_TOL.
DEGENERATE_TOL = 1e-7

_P4 = None          # cached phase4_cofit module (56-parameter config)


def _paperII_mod():
    """Library namespace for the Papers II/III entrants: the ms-eCPA
    kernel route (msecpa_route).  The legacy phase4 harness is not public."""
    from .kernel_pin import ROUTE
    if ROUTE == "ms-ecpa":
        from .msecpa_route import msecpa_mod
        return msecpa_mod()
    return _p4()


def _p4():
    """Load phase4_cofit exactly as the validation pipeline does:
    PHASE4_SHYD=1 and PHASE4_TCOEF=1 BEFORE import (56-parameter
    config; trend_model UNIFORM+TCOEF+VPSAT stack), sys.path seeded
    with the kernel and the pilot dir.  The module itself inserts
    every further pilot path it needs and asserts the library imports
    with all hydration switches OFF."""
    global _P4
    if _P4 is not None:
        return _P4
    from .kernel_pin import ROUTE
    if ROUTE != "legacy":
        raise RuntimeError(
            "the phase-4 harness (ecpa_ours, Paper IV 56-vector) is not "
            "part of the public ms-eCPA kernel; this historical entrant "
            "cannot run from this repository")
    os.environ["PHASE4_SHYD"] = "1"
    os.environ["PHASE4_TCOEF"] = "1"
    for p in (str(MS_CODE), str(PILOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location(
        "phase4_cofit_bench", PILOT / "phase4_cofit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.NPAR == 56, mod.NPAR          # SHYD+TCOEF config check
    _P4 = mod
    return mod


# ------------------------------------------------- single-salt mapping
# Salts the colligative oracle supports (total_mole_basis._SALT_STOICH).
_ORACLE_SALTS = ("NaCl", "KCl", "CaCl2", "MgCl2", "Na2SO4")
# ion slots: (Na, Cl, K, Ca, Mg, SO4) -- bench.core.base.IONS
_SALT_PATTERN = {
    "NaCl":   np.array([1.0, 1.0, 0, 0, 0, 0]),
    "KCl":    np.array([0, 1.0, 1.0, 0, 0, 0]),
    "CaCl2":  np.array([0, 2.0, 0, 1.0, 0, 0]),
    "MgCl2":  np.array([0, 2.0, 0, 0, 1.0, 0]),
    "Na2SO4": np.array([2.0, 0, 0, 0, 0, 1.0]),
}


def _single_salt(mi):
    """(salt, m) if mi is a single-salt brine the oracle supports,
    else None.  m taken from the stoichiometric unit; exact-ratio
    match within 1e-9 relative."""
    mi = np.asarray(mi, float)
    if mi.sum() <= 0:
        return None
    for salt, pat in _SALT_PATTERN.items():
        m = mi.max() / pat.max()
        if np.allclose(mi, m * pat, rtol=1e-9, atol=1e-12):
            return salt, float(m)
    return None


class EcpaOursModel(BrineGasModel):
    """ms-eCPA at the Paper-IV 56-parameter optimum (historical; not runnable here)."""

    name = "ecpa_ours"
    engine = "python"
    references = [
        "Moortgat (2026), I&ECR, DOI 10.1021/acs.iecr.6c02626 "
        "(Part-1 CO2-H2O-NaCl eCPA flash framework)",
        "ms-eCPA, Paper II (Energy & Fuels): "
        "ion-specific multi-salt eCPA, TPD stability + K-value flash",
        "Paper IV: hydration-physics parameterization; "
        "phase-4 co-fit variant allst_a, 56 parameters",
    ]

    #: cost-sweep instrumentation (bench/run_cost_sweep.py): dict set
    #: after every solubility() call, or None.  Counters are READ off
    #: the ms-eCPA result objects (FlashKVResult / StabilityResult);
    #: the ms-eCPA library itself is never modified.
    last_stats = None

    def __init__(self):
        self._mod = _p4()
        with open(CHECKPOINT) as f:
            ck = json.load(f)
        assert list(ck["param_names"]) == list(self._mod.PARAM_NAMES), \
            "checkpoint / phase4_cofit parameter-name mismatch"
        # binary-lever consumer modules + pristine values (see the
        # BIN_NAMES block comment; paper1_config._SCALARS mechanics)
        import ecpa_ms.parameters as _bp
        import ecpa_ms.lnphi as _bl
        import ecpa_ms.eos as _be
        self._bin_mods = (_bp, _bl, _be)
        for n in BIN_NAMES:      # import-time copies must be in sync
            assert (getattr(_bp, n) == getattr(_bl, n)
                    == getattr(_be, n)), \
                f"binary scalar {n} inconsistent across ecpa_ms modules"
        self._bin_pub = {n: float(getattr(_bp, n)) for n in BIN_NAMES}
        self._names = list(ck["param_names"]) + list(BIN_NAMES)
        self._x_pub = np.concatenate(
            [np.asarray(ck["x_best"], float),           # 56-vector
             [self._bin_pub[n] for n in BIN_NAMES]])    # + 9 binaries
        self._x = self._x_pub.copy()

    # ------------------------------------------------------ parameters
    def published_params(self) -> dict:
        return {n: float(v) for n, v in zip(self._names, self._x_pub)}

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            if k not in self._names:
                raise KeyError(f"unknown parameter {k!r}")
            self._x[self._names.index(k)] = float(v)

    def free_param_spec(self) -> list:
        # brackets are the phase-4 fit brackets (phase4_cofit LO/HI:
        # config-C water-ion brackets from cofit_model + [-80, 80] kJ/mol
        # gas energies + s_hyd in [0.25, 4] + TCOEF brackets).
        units = {"sig": "A", "Rb": "A", "dU": "kK", "alpha0": "1e-40",
                 "BPen": "cm3/mol", "Ehyd": "K", "A_": "kJ/mol",
                 "B_": "kJ/mol", "s_hyd": "-", "alfa": "K",
                 "Talfa": "K"}

        def unit(n):
            for pre, u in units.items():
                if n.startswith(pre):
                    return u
            return ""

        n56 = len(self._mod.PARAM_NAMES)
        out = [FreeParam(n, float(p), float(lo), float(hi), unit=unit(n),
                         note="phase-4 co-fit bracket")
               for n, p, lo, hi in zip(self._names[:n56],
                                       self._x_pub[:n56],
                                       self._mod.LO, self._mod.HI)]
        bin_note = {
            "k13": "CO2-H2O kij(T) coeff, t=T/Tc_CO2 (Coelho-2025)",
            "S13": "CO2-H2O solvation S13(T) coeff, t=T/Tc_CO2",
            "k12": "CH4-H2O kij(T) coeff, t=T/Tc_H2O (Papers II/III)",
        }
        for n, p in zip(self._names[n56:], self._x_pub[n56:]):
            lo, hi = _bin_bracket(n, float(p))
            out.append(FreeParam(n, float(p), lo, hi, unit="-",
                                 note=bin_note[n[1:]]))
        return out

    # ------------------------------------------------- parameter hooks
    def _apply(self):
        """Bind the library to this entrant's parameters (Paper-IV
        allst_a 56-vector + the 9 water-gas binary scalars).
        Overridden by the Papers II/III variant."""
        n56 = len(self._mod.PARAM_NAMES)
        self._mod.apply_library_x(self._x[:n56])
        # binary scalars: rebind on every module that holds an
        # import-time copy (parameters, lnphi, eos)
        for i, n in enumerate(BIN_NAMES):
            v = float(self._x[n56 + i])
            for m in self._bin_mods:
                setattr(m, n, v)

    def _restore(self):
        for n, v in self._bin_pub.items():
            for m in self._bin_mods:
                setattr(m, n, v)
        self._mod.restore_library()

    # ------------------------------------------------------ properties
    def _mi6(self, mi):
        mi = np.asarray(mi, float)
        if mi.shape != (6,):
            raise Unsupported("mi must be the 6-ion molality vector")
        return mi

    @staticmethod
    def _is_dew_rescue(res):
        """Was this result produced by stability.py's attempt-5 dew-point
        rescue (``message="two-phase (dew-point rescue)"``)?

        That rung fixes the aqueous composition at the TPD trial and
        imposes ONLY the water fugacity balance, letting CO2 close to
        second order.  Audited 2026-09-14: for the WATER CONTENT it
        is excellent -- 0.189 % mean against a rigorous 2x2 isofugacity
        reference over the 46 rows it serves, and 4.22 % AAD against
        experiment where the ordinary route manages 11.53 % in the same
        T/P box.  It has two hard boundaries, guarded below.
        """
        return "dew-point rescue" in (getattr(res, "message", "") or "")

    @staticmethod
    def _accept_co2_flash(res, zC):
        """Is this ladder rung a real two-phase CO2 result?

        ``res.phases == 2 and res.flash_result is not None`` is NOT
        sufficient, which is what this route used to test.  Two ways a
        plausible-looking number gets through:

        1. ``stability_flash`` ends in its HARD-FAILURE branch (bottom of
           ecpa_ms/stability.py): when every K-init attempt fails it
           returns ``phases=2`` with ``flash_result`` set to the LAST
           attempted FlashKVResult, whose ``converged`` is False, whose
           ``max_residual`` is typically inf and whose message reads
           "flash did not converge".  Reading x_aq/y_gas off that object
           yields a perfectly ordinary float.  Measured on the scored
           database: TAKENOUCHI y_H2O at 473 K / 400 bar returned 0.1277
           (-30.6 % vs experiment) and at 533 K / 400 bar 0.1742
           (-51.3 %), both with status "ok".
        2. The feed-copy artifact (memory note
           feedback_degenerate_flash_artifact): a fake split whose
           aqueous phase preserves the feed H2O:CO2 ratio, so salt-free
           xc equals the assumed zC and the "solubility" is just the
           feed composition read back.

        Both guards already existed in the three sibling routes --
        transfer_gases._ladder_flash, EcpaOursVleModel._co2_flash_res and
        the Fortran backend's _flash_ladder, whose docstring even says it
        mirrors "the Python route ... plus the degenerate feed-copy
        guard".  This is the route that never got them.
        """
        if res.phases != 2 or res.flash_result is None:
            return False
        fr = res.flash_result
        if not getattr(fr, "converged", False):
            return False
        beta = float(getattr(fr, "beta", float("nan")))
        if not (np.isfinite(beta) and 0.0 < beta < 1.0):
            return False
        xH, _, xC = fr.x_aq
        if not (np.isfinite(xH) and np.isfinite(xC) and xH + xC > 0.0):
            return False
        if abs(xC / (xH + xC) - zC) < DEGENERATE_TOL:
            return False                 # feed-ratio-preserving fake split
        return True

    def _co2_flash_res(self, T_K, P_bar, mi):
        """First ACCEPTED 2-phase StabilityFlashResult of the validation
        convention: stability_flash with the Part-1 z_CO2 retry ladder,
        replicating phase4_cofit._co2_flash_point call-for-call (same
        Z_CO2_RETRIES order, same apply/restore bracketing) but keeping
        the result object so the cost sweep can read the FlashKVResult
        iteration counters, and screening each rung through
        :meth:`_accept_co2_flash` before taking it.
        Returns None when no ladder rung yields an acceptable result."""
        from ecpa_ms import stability_flash
        try:
            self._apply()
            for zC in self._mod.Z_CO2_RETRIES:
                z = np.array([1.0 - zC, 0.0, zC])
                try:
                    res = stability_flash(float(T_K), float(P_bar), z, mi)
                except Exception:
                    continue
                if not self._accept_co2_flash(res, zC):
                    continue
                # BOUNDARY 1 -- salinity.  The dew-point rung freezes the
                # TPD trial and normalizes it to sum 1, but the library
                # carries a SALTED aqueous phase on the total-mole basis
                # where the three partitioning fractions sum to 1 - x_ions
                # (0.93287 at 2 mol/kg NaCl).  Forcing the sum to 1
                # overstates x_w by 1/(1 - x_ions) and inflates y_H2O by
                # about x_ions/(1 - x_ions): measured +7.87 % mean and
                # +9.10 % worst on a 2 mol/kg lattice against the rigorous
                # reference.  Every row this rung currently serves is
                # salt-free, so this guard changes nothing today -- it
                # stops a brine row silently acquiring that bias later.
                if self._is_dew_rescue(res) and float(np.sum(mi)) > 0.0:
                    continue
                return res
            return None
        finally:
            self._restore()

    def _co2_xc(self, T_K, P_bar, mi):
        """Salt-free CO2 mole fraction, exact validation convention
        (phase4_cofit._co2_flash_point ladder, see _co2_flash_res).

        BOUNDARY 2 -- the dew-point rung produces NO usable aqueous
        composition.  It imposes only the water fugacity balance, so its
        salt-free x_CO2 is low by 49-99.9 % (median -97 %).  Harmless for
        y_h2o, which reads the gas side, but this route reads the aqueous
        side and the two share one ladder.  The rung currently serves
        zero of the 1844 CO2 solubility rows, so rejecting it changes
        nothing measured; without the guard a future solubility row in
        this band (318-478 K, 4.7-46 bar) would be handed a number wrong
        by one to two orders of magnitude, and would look converged.
        """
        res = self._co2_flash_res(T_K, P_bar, self._mi6(mi))
        if res is not None and self._is_dew_rescue(res):
            raise RuntimeError(
                f"eCPA CO2 solubility at T={T_K} K, P={P_bar} bar resolved "
                "only through the dew-point rescue rung, which constrains "
                "the water fugacity alone and carries no valid aqueous "
                "composition; refusing to report it as a solubility")
        if res is None:
            raise RuntimeError(
                f"eCPA CO2 flash did not converge at T={T_K} K, "
                f"P={P_bar} bar")
        fr = res.flash_result
        # ---- cost instrumentation (bench/run_cost_sweep.py) ----------
        # Counters read from the accepted flash attempt's FlashKVResult:
        # outer_iters = accelerated-SSI passes + Newton-polish steps on
        # ln K.  inner_iters = None: despite the dataclass comment,
        # flash_kv's n_iter_aq_inner / n_iter_gas_inner are the
        # iteration counts of ONE post-convergence diagnostic re-solve
        # of the inner Newton, warm-started from the last SSI inner
        # state (flash.py "Diagnostics from the converged state" block)
        # -- typically 0, NOT the cumulative per-SSI-pass inner-Newton
        # work, which the result object does not expose; they are kept
        # as *_diag extra keys.  helmholtz_evals = None (the lnphi
        # kernel inside ms-eCPA is not counter-instrumented -- the
        # library is not modified).  tpd_iters sums the Michelsen TPD
        # trial iterations of the stability stage that preceded the
        # accepted flash; rejected flash_kv attempts along the retry
        # ladder are NOT included in any counter.
        try:
            tpd_iters = int(sum(t.n_iter for t in res.stability.trials))
        except Exception:      # defensive: stability short-circuit paths
            tpd_iters = None
        self.last_stats = {
            "outer_iters": int(fr.n_iter_ssi) + int(fr.n_iter_newton),
            "inner_iters": None,
            "helmholtz_evals": None,
            "n_iter_ssi": int(fr.n_iter_ssi),
            "n_iter_newton_polish": int(fr.n_iter_newton),
            "n_iter_aq_inner_diag": int(fr.n_iter_aq_inner),
            "n_iter_gas_inner_diag": int(fr.n_iter_gas_inner),
            "tpd_iters": tpd_iters,
        }
        xH, _, xC = fr.x_aq
        return float(xC / (xH + xC))

    def _ch4_mh(self, T_K, P_bar, mi):
        """CH4 molality by direct solve_elv (the per-point solve of
        phase4_cofit._ch4_curve); NaN on failure."""
        from ecpa_ms import solve_elv
        try:
            self._apply()
            try:
                r = solve_elv(float(T_K), float(P_bar), YC=0,
                              mi=self._mi6(mi))
                if r.converged and np.isfinite(r.mh):
                    return float(r.mh)
            except (ArithmeticError, ValueError, RuntimeError) as exc:
                # Numerical failure of the solve is a legitimate NaN. Anything
                # else -- ImportError, AttributeError, a missing data file --
                # is an environment or coding fault masquerading as
                # non-convergence, and must not be silently reported as "the
                # model failed to converge". A bare `except Exception: pass`
                # here once turned a missing pyarrow wheel into five apparent
                # physics regressions and cost an hour to diagnose.
                self._last_ch4_error = repr(exc)
            return float("nan")
        finally:
            self._restore()

    def solubility(self, gas, T_K, P_bar, mi):
        if gas == "co2":
            return xc_saltfree_to_molality(self._co2_xc(T_K, P_bar, mi))
        if gas == "ch4":
            v = self._ch4_mh(T_K, P_bar, mi)
            if not np.isfinite(v):
                raise RuntimeError(
                    f"eCPA CH4 ELV solve did not converge at T={T_K} K, "
                    f"P={P_bar} bar")
            # cost instrumentation: the CH4 route is solve_elv with the
            # legacy MINPACK fsolve driver (+ fixed-step salinity ramp);
            # ELVResult exposes no iteration counts and MINPACK
            # internals are opaque, so all counters are honestly None
            # (the ms-eCPA code is not modified to add them).
            self.last_stats = {"outer_iters": None, "inner_iters": None,
                               "helmholtz_evals": None}
            return v
        if gas in TRANSFER_GASES:
            # Papers II/III transfer-gas route (slot-2 rebind of the
            # PRISTINE library through the published pilot modules;
            # provenance, solve convention and domain guards in
            # bench/models/ecpa_ours/transfer_gases.py).  Paper IV
            # never re-parameterized these gases, so this entrant and
            # ecpa_paperII return identical transfer-gas numbers; no
            # transfer-gas database row is fit-eligible (the gases are
            # the prediction-only transferability axis).
            m_gas, _y = self._transfer_eval(gas, T_K, P_bar, self._mi6(mi))
            return m_gas
        raise Unsupported(f"gas {gas!r} not parameterized in ecpa_ours "
                          "(co2, ch4 + transfer n2/h2/c2h6/c3h8)")

    def y_h2o(self, gas, T_K, P_bar, mi):
        mi = self._mi6(mi)
        if gas == "co2":
            # Same stability_flash + z-retry ladder as the solubility
            # route (phase4_cofit Z_CO2_RETRIES, Part-1 convention),
            # reading the gas-phase H2O mole fraction instead of x_aq.
            # Deliberately shares _co2_flash_res rather than repeating
            # the ladder: the duplicate copy that used to live here is
            # how this property kept the pre-2026-09 acceptance test
            # (phases == 2, nothing else) after the solubility route was
            # reviewed, and it is the copy the two TAKENOUCHI rows in
            # _accept_co2_flash came through.  One ladder, one guard.
            res = self._co2_flash_res(T_K, P_bar, mi)
            if res is None:
                raise RuntimeError(
                    f"eCPA CO2 flash did not converge at T={T_K} K, "
                    f"P={P_bar} bar")
            return float(res.flash_result.y_gas[0])
        if gas == "ch4":
            from ecpa_ms import solve_elv
            try:
                self._apply()
                r = solve_elv(float(T_K), float(P_bar), YC=0, mi=mi)
                if r.converged and np.isfinite(r.x1h):
                    return float(r.x1h)
                raise RuntimeError(
                    f"eCPA CH4 ELV solve did not converge at T={T_K} K, "
                    f"P={P_bar} bar")
            finally:
                self._restore()
        if gas in TRANSFER_GASES:
            # gas-phase H2O fraction of the same Papers II/III
            # transfer flash (see solubility(); transfer_gases.py)
            _m, y_w = self._transfer_eval(gas, T_K, P_bar, mi)
            if not np.isfinite(y_w) or y_w <= 0.0:
                raise RuntimeError(
                    f"eCPA {gas} transfer flash returned no gas-phase "
                    f"water fraction at T={T_K} K, P={P_bar} bar")
            return float(y_w)
        raise Unsupported(f"gas {gas!r} not parameterized in ecpa_ours")

    # ------------------------------------------------- transfer gases
    def _transfer_overrides(self, gas):
        """kij / s overrides of a refitted transfer gas (none for the frozen entrant)."""
        return {}

    def _transfer_eval(self, gas, T_K, P_bar, mi):
        """(molality, y_H2O) of a transfer gas: ms_ecpa.transfer on the Python kernel
        at the CURRENT parameters (the gas-ion energies are transferred from the model's
        current CH4-ion energies).  The legacy route keeps the pilot modules."""
        from .kernel_pin import ROUTE
        if ROUTE == "legacy":
            return transfer_gases.evaluate(gas, T_K, P_bar, mi)
        from ms_ecpa import transfer as TR
        try:
            self._apply()
            return TR.evaluate_python(gas, float(T_K), float(P_bar), np.asarray(mi, float),
                                      **self._transfer_overrides(gas))
        except TR.Unsupported as exc:
            raise Unsupported(str(exc)) from None
        finally:
            self._restore()

    # --------------------------------------------- gas-free brine props
    @staticmethod
    def _psat_iapws_aux(T_K):
        """Pure-water Psat [Pa], IAPWS-95 auxiliary equation
        (Wagner-Pruss 2002, Eq. 2.5); brentq bracket anchor only --
        copied from trend_fix_2026_09/trend_model._psat_iapws_aux."""
        Tc, pc = 647.096, 22.064e6           # IAPWS-95 critical point
        tau = 1.0 - T_K / Tc
        a = (-7.85951783, 1.84408259, -11.7866497, 22.6807411,
             -15.9618719, 1.80122502)        # Wagner-Pruss 2002 Eq. 2.5
        e = (1.0, 1.5, 3.0, 3.5, 4.0, 7.5)
        return pc * np.exp((Tc / T_K)
                           * sum(ai * tau ** ei for ai, ei in zip(a, e)))

    def psat_brine(self, T_K, mi):
        """Brine saturation pressure [bar]: equal water fugacity in
        brine liquid and pure steam, generalized from
        trend_fix_2026_09/trend_model._psat_library (same bracket and
        tolerances; x_w = 1/(1 + Mw*sum(mi)) with the library Mw).

        The bracket goes through ecpa_ms.psat, which VERIFIES it before
        trusting it and confirms the root is a genuine sign crossing.
        Where the historical [0.50 p0, 1.10 p0] bracket was well posed
        -- which covers every psat_ratio row in the database, all of
        them at 373-523 K -- this is the identical brentq call and
        returns a bit-identical root.  Below ~300 K, where the aqueous
        kernel intermittently returns the vapour root and the residual
        collapses to a spurious zero, it raises PsatBracketError (a
        RuntimeError, so the scorer classifies the row as failed)
        instead of reporting a bracket edge as a saturation pressure."""
        from ecpa_ms.lnphi import lnphi_aq, lnphi_gas
        from ecpa_ms.psat import solve_psat_isofugacity
        import ecpa_ms.parameters as P
        mi = self._mi6(mi)
        try:
            self._apply()
            x_w = 1.0 / (1.0 + P.Mw * mi.sum())
            x_aq, y = (x_w, 0.0, 0.0), (1.0, 0.0, 0.0)

            def f(lnp):
                pp = float(np.exp(lnp))
                return ((np.log(x_w)
                         + lnphi_aq(x_aq, mi, float(T_K), pp)[0])
                        - lnphi_gas(y, float(T_K), pp)[0])

            p0 = self._psat_iapws_aux(float(T_K))
            return solve_psat_isofugacity(
                f, p0,
                context=f"T={float(T_K):.2f} K, mi={mi.tolist()}") / 1e5
        finally:
            self._restore()

    def _oracle(self, spec):
        """Colligative oracle route: phase4_cofit.eval_any 'coll' task
        (trend_model UNIFORM+TCOEF stack) at the current x.  Gas-free
        by construction, so the binary levers (kij/S13) cannot and do
        not enter; only the 56 checkpoint parameters are passed."""
        n56 = len(self._mod.PARAM_NAMES)
        out = self._mod.eval_any(("coll",
                                  (self._mod._coll_x(self._x[:n56]),
                                   spec)))
        return np.asarray(out, float)

    def phi_osm(self, T_K, P_bar, mi):
        ss = _single_salt(self._mi6(mi))
        if ss is None:
            raise Unsupported(
                "phi_osm: colligative oracle route is single-salt "
                f"({', '.join(_ORACLE_SALTS)})")
        salt, m = ss
        v = self._oracle(("phi", salt, float(T_K), float(P_bar) * 1e5,
                          (m,)))[0]
        if not np.isfinite(v):
            raise RuntimeError(f"phi_osm oracle failed for {salt} "
                               f"m={m} at T={T_K} K")
        return float(v)

    def rho_brine(self, T_K, P_bar, mi):
        mi = self._mi6(mi)
        if mi.sum() == 0:
            # pure water: oracle rho route at m=0 (NaCl spec is inert)
            ss = ("NaCl", 0.0)
        else:
            ss = _single_salt(mi)
        if ss is None:
            raise Unsupported(
                "rho_brine: colligative oracle route is single-salt "
                f"({', '.join(_ORACLE_SALTS)})")
        salt, m = ss
        v = self._oracle(("rho", salt, ((m, float(T_K),
                                         float(P_bar)),)))[0]
        if not np.isfinite(v):
            raise RuntimeError(f"rho_brine oracle failed for {salt} "
                               f"m={m} at T={T_K} K, P={P_bar} bar")
        return float(v)

    # dh_sol: inherited NotAvailable


class EcpaPaperIIModel(EcpaOursModel):
    """ms-eCPA at the Papers II/III parameterization.

    The ``ecpa_ms`` library's shipped defaults ARE the Papers II/III
    values (Paper II: ion-specific multi-salt parameterization;
    Paper III: the stability/flash algorithms — shared infrastructure,
    not a separate parameter set), with every explicit-hydration flag
    OFF. This entrant therefore binds the library to its pristine
    state: ``_apply``/``_restore`` are no-ops beyond asserting the
    flags are off (phase4's ``restore_library()`` leaves exactly this
    state, so coexistence with ``ecpa_ours`` in one process is safe —
    that model restores after every call).

    Scope: gas properties (solubility, y_h2o) and psat_brine run on
    the same validation conventions as ecpa_ours, at Part-II physics.
    phi_osm/rho_brine raise NotAvailable for now: the Paper-II
    colligative validation route (flags-off total-mole-basis harness)
    is not wired through the phase4 oracle, which asserts the
    TCOEF stack. The published-vs-refit axis treats this entrant as
    published-only (its re-optimization IS Paper IV).
    """

    name = "ecpa_paperII"
    references = [
        "ms-eCPA, Papers II/III (Energy & Fuels): "
        "ion-specific multi-salt eCPA parameterization + TPD stability "
        "and K-value flash algorithms (library default parameters)",
    ]

    def __init__(self):
        self._mod = _paperII_mod()
        # published values: the pristine library state captured by
        # phase4_cofit at import (PRISTINE_WI + PRISTINE_GAS).
        self._names = None
        self._x_pub = None
        self._x = None

    def _apply(self):
        # pristine library = Papers II/III; ensure no hydration flags
        # linger from a mis-nested caller.
        P = self._mod.P
        from .msecpa_route import HYDRATION_SWITCHES
        assert not any(getattr(P, f, False) for f in HYDRATION_SWITCHES), \
            "library left in a hydration-flagged state"

    def _restore(self):
        pass

    def published_params(self) -> dict:
        # Flatten every pristine array (Uref_ii is a 6x6 matrix, the
        # rest are 6-vectors) into scalar entries for the params hash.
        # The kernel commit is part of this entrant's identity: the
        # same parameters on a different library give different
        # numbers (Mw 0.018 -> 0.01801528, 67a3356), so it enters the
        # params hash and the score cache cannot serve rows computed on
        # another kernel. Recorded as a string; json.dumps keeps it.
        out = {"__ms_kernel_commit__": KERNEL["commit"]}
        for group in ("PRISTINE_WI", "PRISTINE_GAS"):
            for key, arr in getattr(self._mod, group).items():
                flat = np.asarray(arr, float).ravel()
                for i, v in enumerate(flat):
                    out[f"{key}_{i}"] = float(v)
        return out

    def set_params(self, params: dict) -> None:
        if params:
            raise NotImplementedError(
                "ecpa_paperII is a published-only entrant (its "
                "re-optimization is Paper IV / ecpa_ours)")

    def free_param_spec(self) -> list:
        return []

    def phi_osm(self, T_K, P_bar, mi):
        raise NotAvailable

    def rho_brine(self, T_K, P_bar, mi):
        raise NotAvailable


# ==================================================================
#  ms-eCPA on the refit axis
# ==================================================================
# ``EcpaPaperIIModel`` above is the PUBLISHED-parameter entrant and is
# deliberately frozen (set_params raises).  The classes below are the
# same physics with the Papers II/III parameters made ADJUSTABLE, so
# ms-eCPA can be re-optimized under the benchmark's own objective like
# every other entrant instead of appearing published-only.
#
# Why this needed new plumbing at all
# -----------------------------------
# The Paper-IV entrant's 56-vector is applied by
# ``phase4_cofit.apply_library_x``, which unconditionally switches the
# five HYDRATION flags ON: the phase-4 vector is not a superset of the
# Papers II/III state, it is a different physics setting.  Refitting
# ms-eCPA inside that vector would not be refitting ms-eCPA, it would
# be re-running the ms-eCPA+ fit from a different start.  The mapping
# below is ``apply_library_x`` with the hydration block removed and
# Ehyd_R/S_hyd pinned at their off values.
#
# The Papers II/III library state IS exactly representable in this
# mapping (checked numerically, tests/test_ecpa_paperII_refit.py):
# b_i = (2/3) pi sigma_i^3 N_A reproduces the pristine b_i to 0 ulp and
# a0_i = Gamma_i R b_i to 1.5e-16 relative, the pristine Uref_ii matrix
# is all zeros, and every other slot is a direct copy.  So the
# published point of this entrant IS ms-eCPA, not an approximation of
# it -- which is what makes the published-vs-refit comparison legible.
_PII_FROZEN = ("Ehyd_R_K", "s_hyd")

#: Two Papers II/III values fall outside the phase-4 (config-C)
#: brackets, which were drawn for the hydration-extended physics where
#: those two ions are treated with explicit hydration shells: sigma_Mg
#: is 3.42 A against a config-C bracket of [1.4, 2.4], and R_B(Ca) is
#: 1.6007 A against [1.66, 2.06].  A refit whose START is clipped onto
#: the bracket is not a refit OF the published model, so those two
#: brackets are widened to contain their own published value with a
#: quarter-width margin.  Every other parameter keeps the phase-4
#: bracket unchanged.
_PII_BRACKET_MARGIN = 0.25


def _paperII_x(mod):
    """The Papers II/III library state as a phase-4-shaped 56-vector."""
    P = mod.P
    pw, pg = mod.PRISTINE_WI, mod.PRISTINE_GAS
    return np.concatenate([
        pw["Sgi"] * 1e10,                       # 0:6    sigma [A]
        pw["Rbi"] * 1e10,                       # 6:12   R_B [A]
        pw["Uref1i"] / (1000.0 * P.R),          # 12:18  dU_w [kK]
        [pw["poli"][4] * 1e40],                 # 18     alpha0_Mg
        pw["B_Peni"],                           # 19:25  B_Pen
        [pw["Uref_ii"][0, 5] / (1000.0 * P.R)],  # 25    dU(Na,SO4)
        [0.0],                                  # 26     Ehyd_R (frozen)
        pg["A_U3i"] / 1000.0, pg["B_U3i"] / 1000.0,    # 27:39  CO2
        pg["A_U2i"] / 1000.0, pg["B_U2i"] / 1000.0,    # 39:51  CH4
        [1.0],                                  # 51     s_hyd (frozen)
        [mod.PRISTINE_ALFA[0], mod.PRISTINE_TALFA[0],
         mod.PRISTINE_ALFA[1], mod.PRISTINE_TALFA[1]],  # 52:56
    ])


def apply_paperII_x(mod, x56):
    """Rebind the library from a 56-vector at PAPERS II/III physics.

    Identical to ``phase4_cofit.apply_library_x`` except that the five
    hydration switches stay OFF and Ehyd_R / S_hyd stay at their
    off values (0 and 1); those two vector slots are frozen and are
    not in the free set.
    """
    P = mod.P
    x = np.asarray(x56, float)
    P.Sgi[:] = x[0:6] * 1e-10
    P.bi[:] = (2.0 / 3.0) * np.pi * P.Sgi ** 3 * P.Na
    P.a0i[:] = mod.GAMMA_K * P.R * P.bi
    P.Rbi[:] = x[6:12] * 1e-10
    P.Uref1i[:] = x[12:18] * 1000.0 * P.R
    P.poli[mod.MG] = x[18] * 1e-40
    P.B_Peni[:] = x[19:25]
    P.Uref_ii[:] = 0.0
    P.set_ion_ion_du("Na", "SO4", x[25] * 1000.0 * P.R)
    from .msecpa_route import hydration_off
    hydration_off(P)
    P.A_U3i[:] = x[27:33] * 1000.0
    P.B_U3i[:] = x[33:39] * 1000.0
    P.A_U2i[:] = x[39:45] * 1000.0
    P.B_U2i[:] = x[45:51] * 1000.0
    P.alfa1i[0], P.Talfa1i[0] = float(x[52]), float(x[53])
    P.alfa1i[1], P.Talfa1i[1] = float(x[54]), float(x[55])


class EcpaPaperIIRefitModel(EcpaOursModel):
    """ms-eCPA (Papers II/III) with its parameters made adjustable.

    Registry name ``ecpa_paperII_p4``.  Separate from ``ecpa_paperII``
    on purpose: ``published_params`` of the two entrants are different
    dicts (this one is the 65-name vector, that one is the flattened
    pristine arrays), so they hash to different cache keys and the
    frozen entrant's published score is untouched by anything done
    here.  At published values the two entrants are the same model and
    must agree row for row; the regression test asserts that.

    Scope: solubility, y_h2o and psat_brine, exactly as
    ``ecpa_paperII``.  phi_osm and rho_brine stay NotAvailable -- the
    phase-4 colligative oracle asserts the TCOEF/hydration stack, so
    there is no Papers II/III route through it, and inventing one for
    the refit would mean refitting a model the entrant does not score.
    The consequence is an objective narrower than ms-eCPA+'s (no
    density, no osmotic coefficients), which is the protocol's
    documented asymmetry, not a special case.
    """

    name = "ecpa_paperII_p4"
    references = [
        "ms-eCPA, Papers II/III (Energy & Fuels): "
        "ion-specific multi-salt eCPA parameterization + TPD stability "
        "and K-value flash algorithms (library default parameters, "
        "made adjustable for the benchmark re-optimization axis)",
    ]

    def __init__(self):
        self._mod = _paperII_mod()
        import ecpa_ms.parameters as _bp
        import ecpa_ms.lnphi as _bl
        import ecpa_ms.eos as _be
        self._bin_mods = (_bp, _bl, _be)
        self._bin_pub = {n: float(getattr(_bp, n)) for n in BIN_NAMES}
        self._names = list(self._mod.PARAM_NAMES) + list(BIN_NAMES)
        self._x_pub = np.concatenate(
            [_paperII_x(self._mod),
             [self._bin_pub[n] for n in BIN_NAMES]])
        # per-gas transfer refit (bench/models/transfer_switch.py; empty by default)
        from .. import transfer_switch as TS
        tn, tv = TS.names_and_values()
        self._names += tn
        self._x_pub = np.concatenate([self._x_pub, tv])
        self._x = self._x_pub.copy()

    # ------------------------------------------------------ parameters
    def free_param_spec(self) -> list:
        n56 = len(self._mod.PARAM_NAMES)
        out = []
        for i, (n, pub) in enumerate(zip(self._names[:n56],
                                         self._x_pub[:n56])):
            if n in _PII_FROZEN:
                continue                  # hydration-only slots, pinned
            lo, hi = float(self._mod.LO[i]), float(self._mod.HI[i])
            pub = float(pub)
            if not (lo <= pub <= hi):     # see _PII_BRACKET_MARGIN
                w = _PII_BRACKET_MARGIN * (hi - lo)
                lo, hi = min(lo, pub - w), max(hi, pub + w)
                nt = ("phase-4 bracket widened to contain the "
                      "Papers II/III published value")
            else:
                nt = "phase-4 co-fit bracket"
            out.append(FreeParam(n, pub, lo, hi, note=nt))
        nb = n56 + len(BIN_NAMES)
        for n, pub in zip(self._names[n56:nb], self._x_pub[n56:nb]):
            lo, hi = _bin_bracket(n, float(pub))
            out.append(FreeParam(n, float(pub), lo, hi, unit="-",
                                 note="water-gas binary (Papers I-III)"))
        from .. import transfer_switch as TS
        out += TS.free_params(self._names, self._x_pub)
        return out

    def _transfer_overrides(self, gas):
        from .. import transfer_switch as TS
        return TS.overrides(gas, self._names, self._x)

    # ------------------------------------------------- parameter hooks
    def _apply(self):
        n56 = len(self._mod.PARAM_NAMES)
        apply_paperII_x(self._mod, self._x[:n56])
        for i, n in enumerate(BIN_NAMES):
            v = float(self._x[n56 + i])
            for m in self._bin_mods:
                setattr(m, n, v)

    def _restore(self):
        for n, v in self._bin_pub.items():
            for m in self._bin_mods:
                setattr(m, n, v)
        self._mod.restore_library()

    # ------------------------------------------------------ properties
    def phi_osm(self, T_K, P_bar, mi):
        raise NotAvailable

    def rho_brine(self, T_K, P_bar, mi):
        raise NotAvailable


class EcpaOursVleModel(EcpaOursModel):
    """Timing variant of ecpa_ours: bare assumed-two-phase VLE route.

    ROUTE PARITY (cost comparisons only). Every competitor's cost
    number reflects a bare "assume two phases, solve isofugacity"
    calculation; ecpa_ours's production route additionally runs a
    Michelsen TPD stability test with retry ladders per point, which
    no other entrant performs. Timing the production route against
    the competitors' bare solves would overstate our cost — this
    entrant is the like-for-like row.

    Identical parameters and physics to ecpa_ours; only the CO2
    solver route differs: direct ``flash_kv`` (accelerated-SSI +
    Newton K-value flash from the Wilson initialization), no TPD
    stage. The z ladder is kept purely as a convergence fallback
    (competitors' solvers carry equivalent fallbacks); the first rung
    is what gets timed on success. The CH4 route (``solve_elv``) is
    already a bare direct VLE solve and is inherited unchanged.

    NOT for accuracy scorecards: without the stability test a
    converged flash is not guaranteed to be the global equilibrium.
    Use ecpa_ours for scoring; use this entrant only in
    run_cost_sweep and the paper's cost table (with the production
    stability+flash time reported separately as the robustness
    product, not as a comparison row).
    """

    name = "ecpa_ours_vle"

    def _co2_flash_res(self, T_K, P_bar, mi):
        from types import SimpleNamespace
        from ecpa_ms import flash_kv
        try:
            self._apply()
            for zC in self._mod.Z_CO2_RETRIES:
                z = np.array([1.0 - zC, 0.0, zC])
                try:
                    fr = flash_kv(float(T_K), float(P_bar), z, mi)
                except Exception:
                    continue
                if not (fr.converged and 0.0 < fr.beta < 1.0):
                    continue
                xH, _, xC = fr.x_aq
                # degenerate-flash artifact guard (see memory
                # feedback_degenerate_flash_artifact): a fake 2-phase
                # solution preserves the feed H2O:CO2 ratio, i.e.
                # salt-free xc == zC.
                if abs(xC / (xH + xC) - zC) < 1e-7:
                    continue
                return SimpleNamespace(flash_result=fr, stability=None)
            return None
        finally:
            self._restore()

    def _co2_xc(self, T_K, P_bar, mi):
        v = super()._co2_xc(T_K, P_bar, mi)
        # no stability stage on this route (0, not None=unobservable)
        self.last_stats["tpd_iters"] = 0
        return v
