"""Papers II/III transfer-gas route (N2, H2, C2H6, C3H8) for the
ecpa adapters.

AUTHORITATIVE MECHANISM (mirrored, not reinvented).  The ms-eCPA
``ecpa_ms`` library has no gas registry: its partitioning vector is
hard-wired to (H2O, CH4, CO2) (ecpa_ms/parameters.py, component
indexing comment).  The Papers II/III validation of every additional
gas therefore RE-BINDS SLOT 2 (the CH4 slot) at runtime in the four
consuming namespaces (ecpa_ms.parameters / lnphi / eos / flash --
lnphi and eos hold import-time scalar copies, flash holds the Wilson
_TC/_PC_BAR/_OMEGA arrays), through the per-gas pilot modules that
produced the published Part-II figures and AAREs:

    pilot_studies/n2_pilot_2026_07/n2_pilot.py
    pilot_studies/h2_pilot_2026_07/h2_pilot.py
    pilot_studies/c2_pilot_2026_08/{c2_pilot,c2_ions}.py
    pilot_studies/c3_pilot_2026_08/c3_pilot.py

(in ``multisalt/pilot_studies/`` of the kernel; this Python route serves
the ``ecpa_ours``/``ecpa_paperII`` models.  Paper V's ms-eCPA model
``ecpa_paperII_f2`` evaluates the transfer gases with the compiled route,
``transfer_fortran.py``, and takes only the gas list from this module.)

This module imports those pilots and drives their own
``rebind_*`` / ``restore_ch4`` pairs (never re-deriving constants),
with the published parameter set of Part II Table "tab:gas_params"
(eCPA_multisalt_part_II.tex) asserted against the pilots' saved fit
states at import:

* n2   -- kij(T) quadratic in T/Tc_H2O fitted to the 18 salt-free
          O'Sullivan-1970 points (n2_results.json "fitB"); gas-ion
          energies transferred from CH4 by the function-preserving
          Tc rescale (slope * Tc_N2/Tc_CH4, intercept unchanged),
          s_NaCl = 1: every brine number is a zero-parameter
          prediction (Part II Fig. N2_brine, solid curves).
* h2   -- Coelho et al. 2025 (IJHE 178:151361) parameterization
          adopted verbatim; the quadratic H2-ion energy is
          represented exactly per point via A_U2i = 0,
          B_U2i = U(T) (h2_pilot.rebind_h2(T)); NaCl-only by
          construction (assert_nacl_only).  The solve reuses
          h2_pilot._predict_point wholesale: it carries the
          published feed-independence check and near-dew rescue
          that the Part-II H2 figures used.
* c2h6 -- kij(T) fitted to the 109-point Culberson/McKetta +
          Mohammadi salt-free set (refit_state.json "fitQ");
          per-ion Setschenow scaling s_NaCl (Na+, Cl-) and s_K (K+)
          via c2_ions.rebind_ions; Ca/Mg/SO4 untested (pure
          transfer) -> Unsupported here.
* c3h8 -- kij(T) fitted to the Kobayashi-Katz + Chapoy set
          (work_state.json "fitB"); s_NaCl via rebind_c3(s_all=...)
          with the K+ energies overridden by s_K, exactly the
          stage_fitK convention of c3_pilot.py.  S12A stays 0 (the
          solvation variant was rejected; fitA converged to ~3e-10).

SOLVE CONVENTION (identical to the pilots): feed ladder
z = (1-zg, zg, 0) over Z_GAS_RETRIES = (0.05, 0.10, 0.02, 0.20,
0.30), ``stability_flash``, converged 2-phase results accepted only
if the aqueous composition is INDEPENDENT of the feed -- the pilots'
degeneracy probe, folded into the solve (see _ladder_flash).  The
aqueous x_aq is on the ion-inclusive dissociated basis; the returned
molality x_aq[1]/(x_aq[0]*Mw) is basis-free, and y_h2o is
y_gas[0] of the same flash.  (H2 goes through the pilot's own
_predict_point, which carries its own feed-independence check.)

PARAMETERIZATION SCOPE: the pilots' rebind uses the PRISTINE
(Papers II/III) library state -- their _ORIG_* captures are the
shipped CH4 slot.  Paper IV re-fitted only the CO2/CH4 gas-ion
energies and the water-ion set; it never re-parameterized the
transfer gases.  Consequently the transfer route is defined at, and
only at, the Papers II/III state, and both ecpa entrants
(ecpa_paperII and ecpa_ours) expose identical transfer-gas numbers
by construction.  The route asserts the library is in its pristine
state before every rebind (the adapters restore after every call, so
this holds between calls) and none of the transfer constants enters
``published_params`` -- they are fixed published constants of
Part II, not refittable benchmark parameters (the transfer gases are
the prediction-only transferability axis).

BRINE DOMAIN (validation scope of Part II; outside it raise
Unsupported): water for all four; single-salt NaCl for n2/h2;
single-salt NaCl or KCl for c2h6/c3h8.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from bench.core.base import Unsupported

#: Same kernel tree as ``adapter.MS_CODE``: both resolve through
#: kernel_pin, so they cannot disagree.
from .kernel_pin import MS_CODE  # noqa: E402
_PILOT_DIRS = {
    "n2_pilot": "n2_pilot_2026_07",
    "h2_pilot": "h2_pilot_2026_07",
    "c2_pilot": "c2_pilot_2026_08",
    "c2_ions": "c2_pilot_2026_08",
    "c3_pilot": "c3_pilot_2026_08",
}

#: published Part-II parameter values (Table tab:gas_params), asserted
#: against the pilots' saved fit-state artifacts in _load_pilots()
N2_KIJ = (5.515920724673105, -3.9678652465461983, 0.46600393134295354)
C2_KIJ = (-2.7028042470390554, 3.7321916675021534, -1.1386920590276022)
C2_S_NACL = 0.7223609951437595
C2_S_K = 1.398339825543222
C3_KIJ = (-2.7473904567896197, 3.496494020709693, -1.0463807662189775)
C3_S_NACL = 0.8415058236550927
C3_S_K = 1.6755006862972093

#: the pilots' shared feed-retry ladder (n2/c2/c3; h2 has its own)
Z_GAS_RETRIES = (0.05, 0.10, 0.02, 0.20, 0.30)

#: feed-independence tolerance of the pilots' degeneracy probe
#: (c3_pilot.py --stage probe: zg = 0.05 vs 0.30, exclude > 2 %)
FEED_RTOL = 0.02

TRANSFER_GASES = ("n2", "h2", "c2h6", "c3h8")

_P = None          # dict of imported pilot modules (lazy singleton)


def _load_pilots():
    """Import the four pilot modules (lazy; library must be pristine
    at first call so their _ORIG captures are the shipped CH4 slot)
    and verify the hardcoded published constants against the saved
    fit-state artifacts."""
    global _P
    if _P is not None:
        return _P
    for d in set(_PILOT_DIRS.values()):
        p = str(MS_CODE / "pilot_studies" / d)
        if p not in sys.path:
            sys.path.insert(0, p)
    mods = {name: importlib.import_module(name) for name in _PILOT_DIRS}
    # pristine-capture check: the CH4 slot the pilots snapshotted must
    # be the production value (Tc_CH4 = 190.56 K)
    for name in ("n2_pilot", "h2_pilot", "c2_pilot", "c3_pilot"):
        assert abs(mods[name]._ORIG["Tc2"] - 190.56) < 1e-9, \
            f"{name} captured a non-pristine library state"
    # provenance: hardcoded constants == saved fit states
    n2_state = json.loads((MS_CODE / "pilot_studies" / "n2_pilot_2026_07"
                           / "n2_results.json").read_text())
    assert np.allclose(n2_state["fitB"]["best"]["x"], N2_KIJ, rtol=0,
                       atol=0), "N2 kij != n2_results.json fitB"
    c2_state = json.loads((MS_CODE / "pilot_studies" / "c2_pilot_2026_08"
                           / "c2_ions_results.json").read_text())
    assert np.allclose(c2_state["kij_quadratic"], C2_KIJ, rtol=0, atol=0)
    assert c2_state["s_nacl"] == C2_S_NACL and c2_state["s_k"] == C2_S_K
    c3_state = json.loads((MS_CODE / "pilot_studies" / "c3_pilot_2026_08"
                           / "work_state.json").read_text())
    assert np.allclose(c3_state["fitB"]["best"]["x"], C3_KIJ, rtol=0,
                       atol=0)
    assert c3_state["fitS"]["best"]["x"][0] == C3_S_NACL
    assert c3_state["fitK"]["best"]["x"][0] == C3_S_K
    _P = mods
    return mods


# ------------------------------------------------------------- domain
def _salt_domain(gas, mi):
    """(m_NaCl, m_KCl) after validating the Part-II brine domain."""
    mi = np.asarray(mi, float)
    if mi.shape != (6,):
        raise Unsupported("mi must be the 6-ion molality vector")
    na, cl, k, ca, mg, so4 = mi
    if ca or mg or so4:
        raise Unsupported(
            f"{gas}: Papers II/III transfer parameterization covers "
            "water/NaCl" + ("/KCl" if gas in ("c2h6", "c3h8") else "")
            + " only (Ca/Mg/SO4 untested)")
    ok_nacl = abs(na + k - cl) < 1e-9 * max(1.0, cl)
    if not ok_nacl:
        raise Unsupported(f"{gas}: charge-unbalanced NaCl/KCl brine")
    if k > 0 and gas in ("n2", "h2"):
        raise Unsupported(
            f"{gas}: transfer parameterization is NaCl-only "
            "(no fitted K+ scaling)")
    if na > 0 and k > 0:
        raise Unsupported(
            f"{gas}: mixed NaCl+KCl brines are outside the Part-II "
            "single-salt Setschenow calibration")
    return float(na), float(k)


# -------------------------------------------------------------- solve
def _ladder_flash(T_K, P_bar, mi):
    """The pilots' shared solve with their degeneracy probe: run the
    z-retry ladder, keep every CONVERGED two-phase result, and accept
    the answer only if it is independent of the feed.

    Why the probe is part of the solve, not an afterthought.
    ``stability_flash`` can return ``phases == 2`` with
    ``converged == True`` and still not have found a real split: the
    aqueous branch then carries a trace gas fraction that scales with
    the feed gas fraction ``zg`` instead of being fixed by the
    equilibrium.  Taking the first such result (the pre-2026-09
    behaviour here) reported a silently wrong number as ``ok`` -- on
    the sub-atmospheric Umano C3H8 block it produced molalities near
    1e-6 mol/kg, two to three orders of magnitude below both the
    measurements and the model's own Henry slope at the same
    temperature.  The published pilots never scored those points: they
    ran a separate feed-independence probe (c3_pilot.py ``--stage
    probe``, "low-P water flashes can collapse to the dew-line rescue
    branch with feed-dependent x2") and dropped whatever failed it.
    This function folds that probe in, so a degenerate branch raises
    non-convergence instead of returning a value.

    A genuine split reproduces x_aq to all printed digits across the
    whole ladder; a degenerate one varies roughly linearly with zg.
    The tolerance is the pilots' own (:data:`FEED_RTOL`, 2 %), and so
    is the pairing: the PRIMARY value is the first converged rung in
    the published ladder order (so accepted points keep exactly the
    number the pilots reported), and it is checked against the
    converged rung FURTHEST from it in feed fraction -- normally
    0.05 against 0.30, the pilots' own probe pair, which costs two
    flashes rather than five.  The salt-free feed-ratio artifact
    documented for the CO2 grid (aqueous phase preserving the feed
    H2O:gas ratio) is a feed-dependent branch too and is rejected by
    the same test; it is additionally screened explicitly below, so it
    can never become the primary result.

    Returns the accepted ``flash_result`` or None.
    """
    from ecpa_ms import stability_flash
    import ecpa_ms.parameters as prm

    def solve(zg):
        """(flash_result, molality) of one feed, or None."""
        z = np.array([1.0 - zg, zg, 0.0])
        try:
            res = stability_flash(float(T_K), float(P_bar), z,
                                  np.asarray(mi, float))
        except Exception:
            return None
        fr = res.flash_result
        if res.phases != 2 or fr is None or not fr.converged:
            return None
        x1w, x2w = float(fr.x_aq[0]), float(fr.x_aq[1])
        if not (x1w > 0.0 and np.isfinite(x2w) and x2w > 0.0):
            return None
        if abs(x2w / (x1w + x2w) - zg) < 1e-3 * zg:
            return None             # feed-ratio-preserving fake split
        return fr, x2w / (x1w * prm.Mw)

    primary = None
    for i, zg in enumerate(Z_GAS_RETRIES):
        got = solve(zg)
        if got is not None:
            primary = (zg, *got)
            rest = Z_GAS_RETRIES[i + 1:]
            break
    if primary is None:
        return None
    zg0, fr0, m0 = primary
    for zg in sorted(rest, key=lambda z: -abs(np.log(z / zg0))):
        got = solve(zg)
        if got is None:
            continue
        return fr0 if abs(got[1] / m0 - 1.0) <= FEED_RTOL else None
    return None                     # no second feed: cannot verify


def _rebind(gas, mods, T_K):
    """Bind slot 2 to ``gas`` at the published Part-II parameters."""
    if gas == "n2":
        # s_nacl=1: the paper's zero-parameter brine prediction
        mods["n2_pilot"].rebind_n2(*N2_KIJ, s_nacl=1.0)
    elif gas == "c2h6":
        mods["c2_ions"].rebind_ions(C2_KIJ, C2_S_NACL, C2_S_K)
    elif gas == "c3h8":
        # stage_fitK convention: s_all = s_NaCl, then K+ overridden
        c3 = mods["c3_pilot"]
        c3.rebind_c3(*C3_KIJ, s_all=C3_S_NACL)
        import ecpa_ms.parameters as prm
        prm.A_U2i[2] = c3._ORIG_A_U2i[2] * c3.TC_RATIO * C3_S_K
        prm.B_U2i[2] = c3._ORIG_B_U2i[2] * C3_S_K
    elif gas == "h2":
        mods["h2_pilot"].rebind_h2(float(T_K))
    else:  # pragma: no cover
        raise Unsupported(f"gas {gas!r} is not a transfer gas")


def _restore(gas, mods):
    {"n2": mods["n2_pilot"], "h2": mods["h2_pilot"],
     "c2h6": mods["c2_pilot"], "c3h8": mods["c3_pilot"]}[gas] \
        .restore_ch4()


def evaluate(gas, T_K, P_bar, mi):
    """(molality [mol/kg-w], y_H2O) of the transfer-gas flash at the
    published Papers II/III parameterization.  Raises Unsupported
    outside the validated brine domain, RuntimeError on
    non-convergence."""
    if gas not in TRANSFER_GASES:
        raise Unsupported(f"gas {gas!r} is not a transfer gas")
    m_na, m_k = _salt_domain(gas, mi)
    mods = _load_pilots()
    import ecpa_ms.parameters as prm
    assert abs(prm.Tc2 - 190.56) < 1e-9, \
        "library not in its pristine state before transfer rebind"
    if gas == "h2":
        # the published H2 solve (feed-independence check + near-dew
        # rescue); restores in its own finally block
        hp = mods["h2_pilot"]
        x2w, y_w, m_h2, _rescued = hp._predict_point(
            (hp.DU_REF, hp.K23_DISK, float(T_K), float(P_bar), m_na))
        if not (np.isfinite(m_h2) and m_h2 > 0):
            raise RuntimeError(
                f"eCPA H2 transfer flash did not converge at "
                f"T={T_K} K, P={P_bar} bar")
        return float(m_h2), float(y_w)
    try:
        _rebind(gas, mods, T_K)
        fr = _ladder_flash(T_K, P_bar, mi)
    finally:
        _restore(gas, mods)
    if fr is None:
        raise RuntimeError(
            f"eCPA {gas} transfer flash did not converge at "
            f"T={T_K} K, P={P_bar} bar")
    x1w, x2w = float(fr.x_aq[0]), float(fr.x_aq[1])
    m_gas = x2w / (x1w * prm.Mw)             # basis-free molality
    return float(m_gas), float(fr.y_gas[0])
