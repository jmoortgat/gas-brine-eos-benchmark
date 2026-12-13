"""Per-gas choice for the transfer gases (N2, H2, C2H6, C3H8): published transfer, or refit.

The physics lives in the model code base (``ms_ecpa.transfer``); this module only decides,
for the benchmark entrants, which gases carry free parameters.

* Default (``TRANSFER_REFIT`` unset or empty): every gas is a pure transfer with the
  model's published constants; no parameter is added, so parameter vectors, cache keys and
  every existing fit are unchanged.
* ``TRANSFER_REFIT=n2,c3h8`` (any subset): for each listed gas the refit frees
    tr_<gas>_k0, tr_<gas>_k1, tr_<gas>_k2   water kij(T) = k0 (T/Tc1)^2 + k1 (T/Tc1) + k2
    tr_<gas>_snacl                          Setschenow scaling of the Na+/Cl- energies
    tr_<gas>_sk                             K+ scaling (C2H6, C3H8 only)
  H2 has no s (its ion energies are the Coelho U(T)), so only its kij is freed.

Brackets: kij coefficients published +-50 % (at least +-0.05); s in [0.25, 4].
"""
from __future__ import annotations

import os

import numpy as np

from bench.core.base import FreeParam

PREFIX = "tr_"


def refit_gases(fixed=None) -> tuple:
    """The gases with free transfer parameters: an entrant's own declaration (``fixed``, its
    class attribute TRANSFER_GASES; the final-run entrants use this, so the choice is part of
    the entrant and of its parameter names, not an environment setting), else TRANSFER_REFIT.
    Both at once is refused."""
    raw = os.environ.get("TRANSFER_REFIT", "")
    if fixed is not None:
        if raw.strip():
            raise ValueError("TRANSFER_REFIT is set, but this entrant declares its own transfer "
                             "gases (TRANSFER_GASES); unset TRANSFER_REFIT")
        raw = ",".join(fixed)
    gases = tuple(g.strip().lower() for g in raw.split(",") if g.strip())
    for g in gases:
        if g not in ("n2", "h2", "c2h6", "c3h8", "o2"):
            raise ValueError(f"TRANSFER_REFIT: unknown transfer gas {g!r}")
    return gases


def _gases_table():
    from ms_ecpa.transfer import GASES
    return GASES


def names_and_values(kij_published=None, fixed=None) -> tuple:
    """(names, published values) of the free transfer parameters, in a fixed order.
    kij_published: {gas: (k0, k1, k2)} of a model with its own kij (e.g. PR)."""
    G = _gases_table()
    names, vals = [], []
    for g in refit_gases(fixed):
        k = (kij_published or {}).get(g, G[g]["kij"])
        for i in range(3):
            names.append(f"{PREFIX}{g}_k{i}"); vals.append(float(k[i]))
        if g != "h2":
            names.append(f"{PREFIX}{g}_snacl"); vals.append(float(G[g]["s_nacl"]))
            if G[g]["s_k"] is not None:
                names.append(f"{PREFIX}{g}_sk"); vals.append(float(G[g]["s_k"]))
    return names, np.array(vals, float)


def bracket(name, pub) -> tuple:
    if name.endswith(("_snacl", "_sk")):
        return 0.25, 4.0
    w = max(0.5 * abs(pub), 0.05)
    return pub - w, pub + w


def free_params(names, pubs) -> list:
    out = []
    for n, p in zip(names, pubs):
        if n.startswith(PREFIX):
            lo, hi = bracket(n, float(p))
            out.append(FreeParam(n, float(p), lo, hi, unit="-",
                                 note="transfer gas refitted (TRANSFER_REFIT)"))
    return out


def overrides(gas, names, x, kij_published=None) -> dict:
    """kij / s_nacl / s_k for ms_ecpa.transfer: the refitted values when ``gas`` is in
    TRANSFER_REFIT, else the model's own published kij (if it has one), else {}."""
    d = dict(zip(names, map(float, x)))
    out = {}
    if f"{PREFIX}{gas}_k0" in d:
        out["kij"] = tuple(d[f"{PREFIX}{gas}_k{i}"] for i in range(3))
        if f"{PREFIX}{gas}_snacl" in d:
            out["s_nacl"] = d[f"{PREFIX}{gas}_snacl"]
        if f"{PREFIX}{gas}_sk" in d:
            out["s_k"] = d[f"{PREFIX}{gas}_sk"]
    elif kij_published and gas in kij_published:
        out["kij"] = tuple(kij_published[gas])
    return out
