"""ms-eCPA repository route for the Papers II/III entrants.

Replaces, for ``ecpa_paperII`` / ``ecpa_paperII_p4`` / ``ecpa_paperII_f``,
the legacy harness module ``phase4_cofit`` (not public) that
the adapter used to take its library handle, pristine snapshot and
parameter layout from.  Everything computed here goes through the
ms-eCPA kernel (``ms_ecpa``; the ``ecpa_ms`` name in that repository is
an alias that installs the same module objects) at the commit pinned in
``kernel_pin`` (route ``ms-ecpa``).

What this module provides, attribute for attribute, is the subset of
the ``phase4_cofit`` namespace that the Papers II/III classes read:

    P                  ms_ecpa.parameters (the live module object)
    PRISTINE_WI/GAS    library arrays captured at first import
    PRISTINE_ALFA/TALFA
    GAMMA_K            a0i / (R bi) at the pristine state
    MG, Z_CO2_RETRIES  constants
    PARAM_NAMES/LO/HI  the 56-slot vector layout and brackets
    restore_library()  put every array/flag back to the pristine state

The vector layout and the brackets are DATA, frozen in
``msecpa/phase4_layout.json`` (read once from the legacy harness so the
free set is slot-for-slot the one rounds u1/u2 used).  No legacy code
runs on this route.

``restore_library`` is the legacy function's body applied to the
ms-eCPA module; with the hydration flags off it leaves exactly the
shipped Papers II/III state.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .kernel_pin import KERNEL, MS_CODE, ROUTE

LAYOUT_FILE = Path(__file__).resolve().parent / "msecpa" / "phase4_layout.json"

_MOD = None

#: the ion-hydration switches.  Older kernels carried them; the
#: hook-based kernel moved them into the ms-eCPA+ layer, so on that
#: kernel none of these attributes exists and there is nothing to switch off.
HYDRATION_SWITCHES = ("HYDRATION_EPSR", "EPSR_PENELOUX_DIPOLE", "HYDRATION_HELMHOLTZ",
                      "HYDRATION_VPEN", "HYDRATION_VANTHOFF")
HYDRATION_OFF_VALUES = {"Ehyd_R": 0.0, "S_hyd": 1.0}


def hydration_off(P):
    """Put every hydration switch/parameter that this kernel has into its
    Papers II/III (off) state; absent ones are skipped."""
    for f in HYDRATION_SWITCHES:
        if hasattr(P, f):
            setattr(P, f, False)
    for k, v in HYDRATION_OFF_VALUES.items():
        if hasattr(P, k):
            setattr(P, k, v)


def msecpa_mod():
    """The phase4-shaped namespace over the ms-eCPA kernel (singleton
    per process)."""
    global _MOD
    if _MOD is not None:
        return _MOD
    root = str(MS_CODE)
    if root not in sys.path:
        sys.path.insert(0, root)
    import ms_ecpa
    import ms_ecpa.parameters as P
    import ecpa_ms
    import ecpa_ms.parameters as P_alias
    # the loaded kernel must be the pinned tree, and the alias must be
    # the same module object (a second copy would silently ignore
    # rebinds -- see ms-eCPA ecpa_ms/__init__.py)
    here = Path(ms_ecpa.__file__).resolve()
    if MS_CODE.resolve() not in here.parents:
        raise RuntimeError(f"ms_ecpa imported from {here}, not {MS_CODE}")
    if P_alias is not P:
        raise RuntimeError("ecpa_ms.parameters is not ms_ecpa.parameters")
    assert not any(getattr(P, f, False) for f in HYDRATION_SWITCHES), \
        "ms-eCPA must import with every hydration switch off"

    lay = json.loads(LAYOUT_FILE.read_text())
    pw = dict(Sgi=P.Sgi.copy(), bi=P.bi.copy(), a0i=P.a0i.copy(),
              Rbi=P.Rbi.copy(), Uref1i=P.Uref1i.copy(), poli=P.poli.copy(),
              B_Peni=P.B_Peni.copy(), Uref_ii=P.Uref_ii.copy())
    pg = dict(A_U3i=P.A_U3i.copy(), B_U3i=P.B_U3i.copy(),
              A_U2i=P.A_U2i.copy(), B_U2i=P.B_U2i.copy())
    alfa, talfa = P.alfa1i.copy(), P.Talfa1i.copy()

    def restore_library():
        P.Sgi[:] = pw["Sgi"]
        P.bi[:] = pw["bi"]
        P.a0i[:] = pw["a0i"]
        P.Rbi[:] = pw["Rbi"]
        P.Uref1i[:] = pw["Uref1i"]
        P.poli[:] = pw["poli"]
        P.B_Peni[:] = pw["B_Peni"]
        P.Uref_ii[:] = pw["Uref_ii"]
        P.A_U3i[:] = pg["A_U3i"]
        P.B_U3i[:] = pg["B_U3i"]
        P.A_U2i[:] = pg["A_U2i"]
        P.B_U2i[:] = pg["B_U2i"]
        hydration_off(P)
        P.alfa1i[:] = alfa
        P.Talfa1i[:] = talfa

    _MOD = SimpleNamespace(
        P=P, PRISTINE_WI=pw, PRISTINE_GAS=pg,
        PRISTINE_ALFA=alfa, PRISTINE_TALFA=talfa,
        GAMMA_K=pw["a0i"] / (P.R * pw["bi"]),
        MG=int(lay["MG"]), Z_CO2_RETRIES=tuple(lay["Z_CO2_RETRIES"]),
        PARAM_NAMES=list(lay["PARAM_NAMES"]),
        LO=np.asarray(lay["LO"], float), HI=np.asarray(lay["HI"], float),
        NPAR=len(lay["PARAM_NAMES"]),
        restore_library=restore_library,
        kernel=dict(KERNEL), kernel_file=str(here),
    )
    return _MOD


def pristine_diff_vs_legacy():
    """{array: max |ms-eCPA - legacy|} for the pristine snapshot; the
    interface-difference record for the re-pin report."""
    m = msecpa_mod()
    lay = json.loads(LAYOUT_FILE.read_text())
    out = {}
    for grp, src in (("legacy_pristine_WI", m.PRISTINE_WI),
                     ("legacy_pristine_GAS", m.PRISTINE_GAS)):
        for k, v in lay[grp].items():
            a = np.asarray(src[k], float).ravel()
            b = np.asarray(v, float)
            out[k] = float(np.max(np.abs(a - b))) if a.shape == b.shape \
                else f"shape {a.shape} vs {b.shape}"
    out["alfa1i"] = float(np.max(np.abs(m.PRISTINE_ALFA
                                        - np.asarray(lay["legacy_pristine_ALFA"]))))
    out["Talfa1i"] = float(np.max(np.abs(m.PRISTINE_TALFA
                                         - np.asarray(lay["legacy_pristine_TALFA"]))))
    return out
