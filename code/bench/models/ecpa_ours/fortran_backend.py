"""Fortran-backed evaluator for the ``ecpa_ours`` entrant
(registry name ``ecpa_ours_f``).

Routes the EXPENSIVE gas rows (CO2/CH4 solubility and y_h2o) through
the verified Fortran port of the ``ecpa_ms`` library
(the kernel's fortran/ library, C API via ctypes; kernel/flash agreement vs
the Python reference ~1e-13, iteration counts identical -- see
fortran/README.md "Verified state").  Everything else -- the
colligative rows (rho, phi_osm), psat_brine, and the parameter
bookkeeping -- is INHERITED from :class:`EcpaOursModel` unchanged
(Python oracle route).  That hybrid IS the intended phase-1 refit
configuration (fortran/README.md, Roadmap item 3).

Parameter mapping (65 names -> ``ecpa_set_param``)
--------------------------------------------------
The worker context loads ``fortran/params/paperIV.par`` (the phase4
``allst_a`` published state, hydration flags ON) and then pushes the
current 65-vector before every evaluation batch:

* the 56 phase4 checkpoint names are translated EXACTLY as
  ``phase4_cofit.apply_library_x`` writes them onto the library
  arrays (sigma -> b -> a0 at the printed pristine Gamma_i, Rb, dU_w,
  alpha0_Mg slot, B_Pen, Na-SO4 Uref_ii, Ehyd_R, gas-ion A/B energies,
  S_hyd, NaCl water-ion T-coefficients) -- the .par namespace exposes
  the same library arrays under the same names (``gen_params.py`` is
  the authoritative name map);
* the 9 water-gas binary scalars (adapter.BIN_NAMES) are direct
  scalar entries of the .par namespace (same symbol names).

Array slots NOT covered by the 65-vector (poli slots other than Mg,
alfa1i/Talfa1i slots other than Na/Cl) are held at their pristine
library values, exactly as ``apply_library_x`` leaves them; they are
read from the phase4 module's pristine snapshots so the pushed
vectors are complete.

Verified at published values (tests/test_ecpa_ours_fortran.py):
name-by-name ``ecpa_get_param`` round-trips against the Python
library state after ``_apply()``, plus row-level parity on cached
benchmark rows (<= 1e-6 relative, typically ~1e-9..1e-13) including
perturbed-parameter cases that exercise the mapping.

CH4 route decision (empirical, 2026-09-12)
------------------------------------------
The Python adapter's CH4 route is ``solve_elv`` (MINPACK fsolve
isofugacity solve), which is NOT in the Fortran phase-1 port.  The
Fortran route used here is ``stability_flash`` with a z_CH4 retry
ladder analogous to the CO2 route: at fixed (T, P, mi) the two-phase
equilibrium compositions are feed-independent, so the flash and the
ELV solve target the same solution.  Route parity was verified
empirically on diverse benchmark CH4 rows (mh and x1h vs solve_elv);
see the test module for the measured envelope.  Rows where no ladder
rung yields a 2-phase result raise (same failure contract as the
Python route).

Risk controls (refit enablement report)
---------------------------------------
* CS13 upper bracket tightened to +0.03 (a spurious water-rich "gas"
  phase appears near CS13 ~ +0.041 at low T); all other brackets are
  the committed adapter values.
* Degenerate feed-copy guard on every accepted flash: a fake 2-phase
  solution preserves the feed H2O:gas ratio (salt-free x_gas == z_gas
  -- the known artifact, memory feedback_degenerate_flash_artifact);
  such rungs are rejected and the ladder continues.

Multiprocessing: one Fortran context per WORKER PROCESS, created
lazily on first evaluation (guarded by pid, so a context handle is
never shared across fork/spawn); the refit pool constructs one model
per worker via the registry, so contexts are naturally per-process.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np

from .adapter import (BIN_NAMES, MS_CODE, EcpaOursModel,
                      EcpaPaperIIRefitModel, Unsupported)

FORTRAN = MS_CODE / "fortran"
PAR_FILE = FORTRAN / "params" / "paperIV.par"
#: Papers II/III pristine library state, hydration switches off
#: (fortran/tools/gen_params.py output; used by ecpa_paperII_f)
PAR_FILE_PAPERII = FORTRAN / "params" / "paperII_III.par"
_CTYPES_WRAPPER = FORTRAN / "tools" / "ecpa_ctypes.py"

#: CS13 upper bound (risk control; see module docstring)
CS13_HI = 0.03

#: degenerate feed-copy guard threshold on |salt-free x_gas - z_gas|
DEGENERATE_TOL = 1e-7

_ECT = None            # cached ecpa_ctypes module


def _ecpa_ctypes():
    """Load fortran/tools/ecpa_ctypes.py by file location (the tools
    dir is not a package; loading by path avoids sys.path pollution)."""
    global _ECT
    if _ECT is None:
        spec = importlib.util.spec_from_file_location(
            "ecpa_ctypes_bench", _CTYPES_WRAPPER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _ECT = mod
    return _ECT


class EcpaOursFortranModel(EcpaOursModel):
    """ecpa_ours with the gas rows evaluated by the Fortran engine."""

    name = "ecpa_ours_f"
    engine = "fortran (gas rows) / python (colligative rows)"

    def __init__(self):
        super().__init__()
        m = self._mod
        # constants/pristine slots needed by the apply_library_x
        # translation (phase4_cofit module state; GAMMA_K is the
        # printed pristine Gamma_i = a0i/(R*bi))
        self._gamma_k = np.asarray(m.GAMMA_K, float)
        self._R = float(m.P.R)
        self._Na = float(m.P.Na)
        self._poli_base = np.asarray(m.PRISTINE_WI["poli"], float).copy()
        self._alfa_base = np.asarray(m.PRISTINE_ALFA, float).copy()
        self._talfa_base = np.asarray(m.PRISTINE_TALFA, float).copy()
        self._mw = float(m.P.Mw)          # kg/mol, solve_elv mh basis
        # per-process Fortran context (lazy; pid-guarded)
        self._eng = None
        self._eng_pid = None
        self._pushed_x = None

    # -------------------------------------------------- free parameters
    def free_param_spec(self) -> list:
        """Committed adapter brackets, with the CS13 upper bound
        tightened to +0.03 (risk control, module docstring)."""
        out = super().free_param_spec()
        for i, fp in enumerate(out):
            if fp.name == "CS13":
                out[i] = type(fp)(fp.name, fp.published, fp.lo,
                                  min(fp.hi, CS13_HI), fp.unit,
                                  fp.note + "; hi tightened to +0.03 "
                                  "(spurious low-T phase near +0.041)")
        return out

    # ------------------------------------------------- Fortran context
    def _engine(self):
        """Per-process Engine at the CURRENT parameter vector."""
        pid = os.getpid()
        if self._eng is None or self._eng_pid != pid:
            self._eng = _ecpa_ctypes().Engine(parfile=PAR_FILE)
            self._eng_pid = pid
            self._pushed_x = None
        if (self._pushed_x is None
                or not np.array_equal(self._pushed_x, self._x)):
            self._push_params(self._eng, self._x)
            self._pushed_x = self._x.copy()
        return self._eng

    @staticmethod
    def _set_if_known(eng, name, value):
        """Push a hydration-only parameter.  The hook-based kernel has no
        such name in its parameter store; there the push is a no-op (the
        parameter does not exist, so it cannot be anything but off)."""
        try:
            eng.set_param(name, value)
        except _ecpa_ctypes().EcpaError:
            pass

    def _push_params(self, eng, x65):
        """Translate the 65-vector onto ecpa_set_param calls --
        the exact apply_library_x mapping for the 56 phase4 names
        (docstring), the 9 binary scalars by name.  Hydration flags
        stay ON from paperIV.par (the refit never moves them)."""
        x = np.asarray(x65, float)[:65]      # transfer-refit parameters (if any) follow
        assert x.shape == (65,), x.shape
        MG = 4
        sgi = x[0:6] * 1e-10
        bi = (2.0 / 3.0) * np.pi * sgi ** 3 * self._Na
        a0i = self._gamma_k * self._R * bi
        eng.set_param("Sgi", sgi)
        eng.set_param("bi", bi)
        eng.set_param("a0i", a0i)
        eng.set_param("Rbi", x[6:12] * 1e-10)
        eng.set_param("Uref1i", x[12:18] * 1000.0 * self._R)
        poli = self._poli_base.copy()
        poli[MG] = x[18] * 1e-40
        eng.set_param("poli", poli)
        eng.set_param("B_Peni", x[19:25])
        uref_ii = np.zeros(36)
        du = x[25] * 1000.0 * self._R          # Na-SO4, symmetric
        uref_ii[0 * 6 + 5] = du
        uref_ii[5 * 6 + 0] = du
        eng.set_param("Uref_ii", uref_ii)
        EcpaOursFortranModel._set_if_known(eng, "Ehyd_R", x[26])
        eng.set_param("A_U3i", x[27:33] * 1000.0)
        eng.set_param("B_U3i", x[33:39] * 1000.0)
        eng.set_param("A_U2i", x[39:45] * 1000.0)
        eng.set_param("B_U2i", x[45:51] * 1000.0)
        EcpaOursFortranModel._set_if_known(eng, "S_hyd", x[51])
        alfa = self._alfa_base.copy()
        talfa = self._talfa_base.copy()
        alfa[0], talfa[0] = x[52], x[53]       # Na
        alfa[1], talfa[1] = x[54], x[55]       # Cl
        eng.set_param("alfa1i", alfa)
        eng.set_param("Talfa1i", talfa)
        for i, n in enumerate(BIN_NAMES):
            eng.set_param(n, x[56 + i])

    # ------------------------------------------------------ flash route
    def _flash_ladder(self, gas_idx, T_K, P_bar, mi):
        """stability_flash over the Part-1 z retry ladder with the
        feed gas in slot ``gas_idx`` (1 = CH4, 2 = CO2).  Returns the
        first accepted flash dict, or None.  Acceptance mirrors the
        Python route (phases == 2 with a flash result; rc != 0 is the
        Python-raise case -> next rung) plus the degenerate feed-copy
        guard (module docstring)."""
        eng = self._engine()
        mi = np.asarray(mi, float)
        for zg in self._mod.Z_CO2_RETRIES:
            z = np.zeros(3)
            z[0] = 1.0 - zg
            z[gas_idx] = zg
            r = eng.stability_flash(float(T_K), float(P_bar), z, mi)
            if r["rc"] != 0 or r["phases"] != 2 or not r["has_flash"]:
                continue
            fl = r["flash"]
            if not fl["converged"]:
                continue
            x_aq = fl["x_aq"]
            xg_sf = x_aq[gas_idx] / (x_aq[0] + x_aq[gas_idx])
            if abs(xg_sf - zg) < DEGENERATE_TOL:
                continue                       # feed-copy artifact
            fl["_tpd_min"] = r["tpd_min"]
            return fl
        return None

    # -------------------------------------------------- CO2 properties
    def _co2_flash_f(self, T_K, P_bar, mi):
        fl = self._flash_ladder(2, T_K, P_bar, self._mi6(mi))
        if fl is None:
            raise RuntimeError(
                f"eCPA(F) CO2 flash did not converge at T={T_K} K, "
                f"P={P_bar} bar")
        self.last_stats = {
            "outer_iters": (int(fl["n_iter_ssi"])
                            + int(fl["n_iter_newton"])),
            "inner_iters": None, "helmholtz_evals": None,
            "n_iter_ssi": int(fl["n_iter_ssi"]),
            "n_iter_newton_polish": int(fl["n_iter_newton"]),
            "tpd_iters": None,        # not exposed by the C API
        }
        return fl

    def _co2_xc(self, T_K, P_bar, mi):
        fl = self._co2_flash_f(T_K, P_bar, mi)
        xH, _, xC = fl["x_aq"]
        return float(xC / (xH + xC))

    # -------------------------------------------------- CH4 properties
    def _ch4_flash_f(self, T_K, P_bar, mi):
        fl = self._flash_ladder(1, T_K, P_bar, self._mi6(mi))
        if fl is None:
            raise RuntimeError(
                f"eCPA(F) CH4 flash did not converge at T={T_K} K, "
                f"P={P_bar} bar")
        return fl

    def _ch4_mh(self, T_K, P_bar, mi):
        """CH4 molality from the flash aqueous phase, on the exact
        solve_elv basis mh = x2w / (x1w * Mw) (eos.py)."""
        try:
            fl = self._ch4_flash_f(T_K, P_bar, mi)
        except RuntimeError:
            return float("nan")       # parent solubility() raises
        xW, xM, _ = fl["x_aq"]
        return float(xM / (xW * self._mw))

    def y_h2o(self, gas, T_K, P_bar, mi):
        mi = self._mi6(mi)
        if gas == "co2":
            return float(self._co2_flash_f(T_K, P_bar, mi)["y_gas"][0])
        if gas == "ch4":
            return float(self._ch4_flash_f(T_K, P_bar, mi)["y_gas"][0])
        raise Unsupported(f"gas {gas!r} not parameterized in ecpa_ours")


class EcpaPaperIIFortranModel(EcpaPaperIIRefitModel):
    """ms-eCPA (Papers II/III) with the gas rows on the Fortran engine.

    Registry name ``ecpa_paperII_f``; the refit EVALUATOR for the
    ms-eCPA row of the re-optimization table, exactly as
    ``ecpa_ours_f`` is for ms-eCPA+.  Same 63-parameter free set,
    brackets and property scope as :class:`EcpaPaperIIRefitModel`
    (from which it inherits everything except the flash route); the
    full-database re-scores of its checkpoints are run on the PYTHON
    entrant, so the published and refit columns of the table share one
    engine.

    Two differences from :class:`EcpaOursFortranModel`:

    * the engine is loaded from ``paperII_III.par``, whose
      ``HYDRATION_*`` entries are 0 -- the Papers II/III physics;
    * ``Ehyd_R`` and ``S_hyd`` are pushed at their off values (0, 1)
      and are not in the free set, so the hydration block stays
      inert whatever the optimizer does.

    Parameter push is otherwise the inherited ``_push_params``
    mapping, which is ``apply_library_x`` name for name; the flags it
    does not touch are the ones the .par file already has right.
    """

    name = "ecpa_paperII_f"
    engine = "fortran (gas rows) / python (psat rows)"

    def __init__(self):
        super().__init__()
        m = self._mod
        self._gamma_k = np.asarray(m.GAMMA_K, float)
        self._R = float(m.P.R)
        self._Na = float(m.P.Na)
        self._poli_base = np.asarray(m.PRISTINE_WI["poli"], float).copy()
        self._alfa_base = np.asarray(m.PRISTINE_ALFA, float).copy()
        self._talfa_base = np.asarray(m.PRISTINE_TALFA, float).copy()
        self._mw = float(m.P.Mw)
        self._eng = None
        self._eng_pid = None
        self._pushed_x = None

    # The flash route and the parameter push are the ecpa_ours_f
    # implementations verbatim (they are pure functions of the engine
    # handle and the 65-vector); only the .par the engine is built
    # from differs, which _engine below supplies.
    _push_params = EcpaOursFortranModel._push_params
    _flash_ladder = EcpaOursFortranModel._flash_ladder
    _co2_flash_f = EcpaOursFortranModel._co2_flash_f
    _co2_xc = EcpaOursFortranModel._co2_xc
    _ch4_flash_f = EcpaOursFortranModel._ch4_flash_f

    # ---------------------------------------- solve_elv input domain
    # The Python twin's CH4 rows (solubility, xc_saltfree, y_h2o) go
    # through ms_ecpa.solve_elv, which rejects its inputs before solving
    # (eos.py: T0 < T < Tf, P0 < P < Pf, electroneutrality, all strict).
    # The Fortran flash has no such check, so at T = 283.0 K exactly it
    # answered rows the Python entrant reports as errors (gate uD,
    # 2026-09-30: CHAPOY CH4 rows y_h2o #13/#59).  The same checks are
    # applied here, with the bounds read from the pinned kernel, so the
    # two evaluators fail on the same rows.  CO2 rows go through
    # stability_flash on both routes, which has no such check.
    #
    # 2026-10-05: the T and P bounds are dropped.  They are the range of
    # solve_elv's initial-guess tables (283-533 K, 1-1500 bar), not a
    # validity range stated in Papers II/III, and the Fortran flash
    # ladder needs no guess table: it converges on all 136 CH4
    # solubility rows the bounds rejected (GBB v1.2), which had been
    # recorded as convergence failures.  ms-eCPA+ never had the bounds.
    # Only the electroneutrality check remains.
    def _solve_elv_domain(self, T_K, P_bar, mi):
        """Reject a non-neutral composition (the one solve_elv check
        that is a property of the input, not of the solver)."""
        Zm = float(np.sum(np.asarray(mi, float) * self._mod.P.Zi))
        if abs(Zm) > 1e-8:
            raise ValueError(
                "System is not electrically neutral: sum(m_i * z_i) = "
                f"{Zm:.3e} (must be 0)")

    def _ch4_mh(self, T_K, P_bar, mi):
        """As the Python twin: a solve_elv domain rejection is a NaN,
        which solubility() turns into its RuntimeError."""
        try:
            self._solve_elv_domain(T_K, P_bar, self._mi6(mi))
        except ValueError as exc:
            self._last_ch4_error = repr(exc)
            return float("nan")
        return EcpaOursFortranModel._ch4_mh(self, T_K, P_bar, mi)

    def y_h2o(self, gas, T_K, P_bar, mi):
        """As the Python twin: for CH4 the solve_elv ValueError
        propagates."""
        if gas == "ch4":
            self._solve_elv_domain(T_K, P_bar, self._mi6(mi))
        return EcpaOursFortranModel.y_h2o(self, gas, T_K, P_bar, mi)

    def _engine(self):
        """Per-process Engine at the current vector, built from the
        Papers II/III .par (hydration flags off)."""
        pid = os.getpid()
        if self._eng is None or self._eng_pid != pid:
            self._eng = _ecpa_ctypes().Engine(parfile=PAR_FILE_PAPERII)
            self._eng_pid = pid
            self._pushed_x = None
        if (self._pushed_x is None
                or not np.array_equal(self._pushed_x, self._x)):
            self._push_params(self._eng, self._x)
            self._pushed_x = self._x.copy()
        return self._eng
