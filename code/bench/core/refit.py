"""Generic published-vs-reoptimized refit driver (Phase C).

One least-squares harness that can re-optimize ANY benchmark model
through its declared :meth:`bench.core.base.BrineGasModel.free_param_spec`,
so that every model's published-parameter score can be reported next to
a refit score obtained by the SAME machinery (implementation plan,
"Refit protocol").

Objective
---------
For each benchmark row i the residual is

    r_i = w_i * (model_value_i - row_value_i) / sigma_i

* ``sigma_i`` is the row's ``uncertainty`` column where the database
  provides one; blank uncertainties fall back to the per-family
  defaults in :data:`SIGMA_DEFAULTS` (one dict, below).
* ``w_i`` is an OPTIONAL per-family balance weight
  ``sqrt(B_f / N_f)`` (``N_f`` = number of fitted rows of property
  family f, ``B_f`` = family budget, default 1) so that a family's
  influence on the fit is decoupled from its point count — the same
  scheme as the ms-eCPA trend-fix harness weight vector.  Balance
  is OFF by default (``w_i = 1``): with a single property family
  (the common CLI case) it only rescales the objective.
* Rows with quality 'U' (author-flagged / unverifiable, see
  bench/data/README.md) are excluded by default at load time.
* Cost is the scipy least_squares convention ``0.5 * sum(r_i^2)``.

Reparameterization (z-space)
----------------------------
Physical parameters x (the model's FreeParam brackets [lo, hi]) are
mapped affinely onto z in [1, 2]:

    z = 1 + (x - lo) / (hi - lo),      x = lo + (z - 1) * (hi - lo)

and ``least_squares(..., method='trf', bounds=(1, 2), diff_step=1e-3,
x_scale=1)`` differentiates with a UNIFORM fraction-of-bracket step.
Rationale (copied from the ms-eCPA trend-fix harness, run_fit_t.py /
trend_model.py to_z/from_z): scipy's ``diff_step`` is RELATIVE to the
parameter value, so parameters whose published value is at or near
zero (e.g. interaction energies seeded at 0) would get a near-zero
finite-difference step and be effectively FROZEN by relative-step
differencing; in z-space every parameter sits in [1, 2] and gets the
same absolute step 1e-3 z-units = 0.1% of its physical bracket.

Robustness
----------
* Any model exception or non-finite value during a fitting evaluation
  becomes a PENALTY residual ``penalty_sigma * w_i`` (default 10,
  i.e. a 10-sigma miss); penalties are counted per evaluation and
  reported (``n_fail``) so a fit that "improves" by crashing rows is
  visible.
* Rows the model structurally cannot do — :class:`Unsupported` or
  :class:`NotAvailable` at the PUBLISHED parameters — are dropped in a
  prescreen pass (not penalized: a constant penalty would only inflate
  the cost without informing the fit) and their ids are reported.
* Per objective evaluation the rows are mapped over a multiprocessing
  pool (spawn context; each worker constructs the model once in its
  initializer, so the model object itself is never pickled when a
  string/registry spec is used).  ``nproc<=1`` runs serially in
  process, which is also the automatic fallback when a caller passes
  a live model instance that cannot be pickled.
* Wall-clock budget: when ``budget_s`` is exceeded the driver
  checkpoints and returns ``done=False``; re-invoking with the same
  checkpoint path RESUMES from the best-so-far z (same pattern as
  ms-eCPA run_fit_t.py: json checkpoint with best x, cost, nfev,
  per-family table, rewritten on every improvement).

Parallel finite-difference Jacobian (``parallel_jac=True``)
-----------------------------------------------------------
scipy's TRF spends most objective evaluations on the 2-point
finite-difference Jacobian: every TRF iteration needs n_params
perturbed objective evaluations (one per column) on top of the 1-2
trial-step evaluations, so with the default sequential scheme the
Jacobian phase dominates wall-clock roughly n_params : 1 over the
step phase.  Each objective evaluation already fans its rows out
over the worker pool, but the pool then synchronizes at every
column: each of the n_params columns waits for its slowest row
(straggler barrier), and columns cannot overlap.

``parallel_jac=True`` replaces scipy's internal column loop with a
custom ``jac`` callable that evaluates ALL n_params perturbed
objective vectors in ONE (param-column x row) tiled map over the
same worker pool: n_params * n_rows independent tasks, no per-column
barrier, one barrier per Jacobian.  The perturbed points themselves
are obtained from scipy's own ``approx_derivative`` (record/replay,
see :func:`_fd_jac_replay`), so the step sizes, bound-side
adjustments, and the difference quotient are BIT-IDENTICAL to what
``least_squares(..., diff_step=1e-3)`` computes internally; since
the row evaluations are deterministic the whole TRF trajectory is
bit-identical to the sequential default.  Expected speedup of the
Jacobian phase: up to n_params-fold when nproc exceeds n_rows
(columns now fill otherwise-idle workers), and the removal of
n_params-1 straggler barriers per iteration otherwise; the flag is
OFF by default so existing behavior (including checkpoint nfev
accounting) is bit-preserved.  ``nfev`` counts each Jacobian column
as one evaluation, exactly like the sequential scheme; best-so-far
tracking and checkpointing also see the column evaluations, as
before.

Caveat: the bit-identity statement assumes STATELESS row
evaluations.  Models with a warm-start carry-over between
neighboring rows (eSAFT-VR Mie, ``prefers_neighbor_ordering``) see
different worker chunk boundaries under the tiled map, so their
sequential and parallel Jacobians agree to the model's solver
tolerance (~1e-5 relative on the underlying property) rather than
bitwise — the same variation any nproc change produces for such
models.

Subset selection
----------------
:func:`stratified_subset` thins to at most N rows per
(gas, salt-label, source) group, spread evenly over the group's
(T, P) range (sort by (T, P), evenly spaced indices; a seeded shuffle
before the stable sort breaks (T, P) ties deterministically).  The
selected row ids are stored in the checkpoint, and a resume verifies
the row set matches — reproducibility over convenience.

Registry
--------
Models are resolved lazily: first via ``bench.models.REGISTRY`` (being
written by the scoring agent in parallel — imported inside the
function, tolerated absent), then via the :data:`_FALLBACK_FACTORIES`
bootstrap map that constructs models directly from their packages.

Design decisions worth flagging
-------------------------------
* ``psat_ratio`` rows evaluate ``psat_brine`` twice (brine and
  gas-free water) per row per evaluation — matches the database's
  ratio construction (Haas 1976); no caching, the models are cheap
  relative to a solubility flash.
* ``dh_sol`` rows: the database stores P in bar, the frozen base
  signature takes P_MPa — converted here (bar * 0.1).
* Selecting both ``solubility_molality`` and ``xc_saltfree`` (the CLI
  example) fits the SAME measurements on two bases, i.e. each point
  counts twice; use the balance weights or a single basis if that is
  not wanted.
* After a completed fit the caller's model instance (when one was
  passed) is left at the BEST parameters, for immediate scoring.
"""
from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import pickle
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from .base import IONS, BrineGasModel, NotAvailable, Unsupported
from . import conventions
from .conventions import EXCLUDED_TAGS, fit_only, flagged_out, reliable_rows

#: default database location (bench/data next to bench/core)
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

#: fallback 1-sigma per property family, used where the database row's
#: uncertainty column is blank.  ("rel", f) means sigma = f * |value|
#: (solubility-type families: 5% relative, the typical inter-source
#: scatter of the Part-1 gas DBs); ("abs", s) is an absolute sigma in
#: the property's unit.  Absolute values follow the ms-eCPA harness
#: assignments documented in bench/data/README.md: rho 0.5 kg/m3,
#: phi_osm 0.005, psat_ratio 0.002, plus dh_sol 0.4 kJ/mol (Koschel
#: author-stated ~5% of the typical -8 kJ/mol) and eps_r 2 units
#: (digitization uncertainty; eps_r is a database extension, no model
#: currently exposes it).
SIGMA_DEFAULTS = {
    "solubility_molality": ("rel", 0.05),
    "xc_saltfree": ("rel", 0.05),
    "y_h2o": ("rel", 0.186),  # measured cross-source floor (noise_floor analysis)
    "rho": ("abs", 0.5),
    "phi_osm": ("abs", 0.005),
    "psat_ratio": ("abs", 0.002),
    "dh_sol": ("abs", 0.4),
    "eps_r": ("abs", 2.0),
}

#: penalty residual (in sigma units, multiplied by the row's balance
#: weight) for model exceptions / non-finite values during fitting
PENALTY_SIGMA = 10.0

# ------------------------------------------------ AAD objective (round uD)
#: Families whose paper metric is an ABSOLUTE deviation (pred - obs);
#: every other family is relative percent 100 (pred - obs) / obs.  Must
#: (uD) is empty: all families relative; see PAPER_ABS_PROPS.
AAD_ABS_PROPS = frozenset()
#: Author decision 2026-09-30 (round uD): EVERY family, including
#: phi_osm and psat_ratio, uses the RELATIVE deviation 100(pred-obs)/obs
#: in the objective, so each family's AAD is in percent and carries
#: comparable weight (as in the Paper IV objective).  The paper REPORTS
#: phi_osm and psat_ratio as absolute deviations (scoring.ABS_PROPS);
#: the re-score writes both.  Kept as a set so the basis is explicit.
PAPER_ABS_PROPS = frozenset(("phi_osm", "psat_ratio"))

#: |dev| charged for a row that fails during the fit, in the family's
#: own AAD units: 100 (%) for relative families -- the Paper IV cap --
#: and 1.0 for the two absolute families, i.e. the same "100 % of an
#: O(1) quantity" (phi ~ 1, psat ratio ~ 1).  Deviations of rows that
#: DO evaluate are not capped, so at a point with no failures the
#: objective is exactly the sum of the per-family AADs the paper
#: reports.
AAD_PENALTY = {"rel": 100.0, "abs": 1.0}

#: smoothing of |dev| at dev = 0 (in the family's dev units).  The
#: residual is r = dev / sqrt(N_f * sqrt(dev^2 + delta^2)), so
#: r^2 = dev^2 / (N_f sqrt(dev^2 + delta^2)) -> |dev| / N_f; it is C-inf
#: with finite slope 1/sqrt(N_f delta) at 0, and differs from |dev|/N_f
#: by at most delta/N_f per row (by ~delta^2/(2|dev| N_f) once
#: |dev| >> delta).  The sign of dev is kept so Gauss-Newton sees the
#: direction.
AAD_DELTA = 1e-9

#: property family -> database csv file
_PROP_FILES = {
    "solubility_molality": "solubility.csv",
    "xc_saltfree": "solubility.csv",
    "y_h2o": "y_h2o.csv",
    "rho": "rho.csv",
    "phi_osm": "phi_osm.csv",
    "psat_ratio": "psat_ratio.csv",
    "dh_sol": "dh_sol.csv",
    "eps_r": "eps_r.csv",
}

#: 1 -> no record of the objective that produced the fit (the row
#: selection had to be decoded to reconstruct it).
#: 2 -> carries an ``objective`` block: the resolved configuration the
#:      caller asked for, plus code/data md5s.  Readers must treat a
#:      missing/None ``objective`` as "version-1, unknown objective"
#:      rather than as "default objective".
_CHECKPOINT_VERSION = 2


# ===================================================================== rows
@dataclass
class Row:
    """One benchmark data point in the refit objective."""
    row_id: str
    dataset_id: str
    source: str
    gas: str                 # '' for gas-free families
    prop: str                # property family (SIGMA_DEFAULTS key)
    T_K: float
    P_bar: float             # NaN where the database leaves it blank
    mi: tuple                # 6-ion molality vector, bench.core.base.IONS order
    value: float
    sigma: float
    quality: str = "T"
    tag: str = ""


def _sigma_for(prop: str, value: float, unc: str) -> float:
    """Row sigma for the fit objective: the stated uncertainty where
    given, FLOORED by the family default from SIGMA_DEFAULTS.

    The floor matters: stated uncertainties are single-lab precision,
    but the fit compares across laboratories, where the measured
    reproducibility is systematically larger (solubility: 2.8%
    median stated vs 4.8-6% observed; water content: ppm-level
    stated vs 18.6% observed — bench/noise_floor.py and the
    yh2o_reconciliation report). Weighting rows by lab precision
    lets numerically noisy families dominate a multi-property
    objective; the 2026-09-13 round-2 ecpa/epcsaft refits
    demonstrated the failure mode (solubility traded away 2-5x to
    chase water-content rows). Sigma floors keep every family's
    influence tied to what the data can actually resolve."""
    kind, f = SIGMA_DEFAULTS[prop]
    floor = max(f * abs(value), 1e-12) if kind == "rel" else f
    if unc not in ("", None):
        s = float(unc)
        if s > 0.0:
            return max(s, floor)
    return floor


def salt_label(mi) -> str:
    """Coarse salt-composition label for stratification / filtering:
    single common salts get their formula name, salt-free is 'water',
    anything else is 'mixed(<ions>)'."""
    nz = tuple(sorted(ion for ion, m in zip(IONS, mi) if abs(m) > 1e-12))
    named = {
        (): "water",
        ("Cl", "Na"): "NaCl",
        ("Cl", "K"): "KCl",
        ("Ca", "Cl"): "CaCl2",
        ("Cl", "Mg"): "MgCl2",
        ("Na", "SO4"): "Na2SO4",
        ("K", "SO4"): "K2SO4",
        ("Mg", "SO4"): "MgSO4",
    }
    return named.get(nz, "mixed(" + "+".join(nz) + ")")


def load_rows(props, gases=None, salts=None, data_dir=None,
              exclude_quality=("U",), tags=None,
              exclude_tags=EXCLUDED_TAGS,
              t_range=None, p_range=None):
    """Load benchmark rows for the requested property families.

    props            iterable of property names (SIGMA_DEFAULTS keys)
    gases            optional iterable of gas names; gas-free families
                     (rho, phi_osm, ...) are unaffected by this filter
    salts            optional iterable of salt_label() values
                     (e.g. {"NaCl"}; "water" = salt-free)
    exclude_quality  quality codes to drop (default: 'U' rows, per the
                     assignment; pass () to keep everything)
    tags             optional iterable restricting the train/test tag
                     (e.g. {"fit-eligible"})
    exclude_tags     tags dropped unconditionally (default
                     EXCLUDED_TAGS = the liquid-liquid-regime
                     hydrocarbon rows, which are not gas solubility;
                     pass () to keep them).  Applied after ``tags``,
                     so an explicit ``tags={"lle-regime"}`` request
                     still has to clear this filter.
    t_range/p_range  optional (lo, hi) filters on T_K / P_bar (rows
                     with blank P pass any p_range)

    Row ids are '<csv-name>#<0-based-data-row-index>' — deterministic
    and stable as long as the database files are unchanged.
    """
    data_dir = Path(data_dir) if data_dir else DATA_DIR
    props = list(props)
    unknown = [p for p in props if p not in _PROP_FILES]
    if unknown:
        raise ValueError(f"unknown property families: {unknown}")
    gases = set(gases) if gases else None
    salts = set(salts) if salts else None
    tags = set(tags) if tags else None
    exclude_tags = set(exclude_tags) if exclude_tags else set()
    files = sorted({_PROP_FILES[p] for p in props})
    # the refits fit only GasBrineBench's reliable rows (decided 2026-10-04) plus the
    # fit-only targets.  No switch: an environment toggle would be an input the checkpoint
    # does not record (run_refit records the md5 of GBB_RELIABLE.csv instead).
    rel = reliable_rows()
    rows = []
    for fname in files:
        path = data_dir / fname
        with open(path, newline="") as fh:
            for i, rec in enumerate(csv.DictReader(fh)):
                prop = rec["property"]
                if prop not in props:
                    continue
                if rec["quality"] in exclude_quality:
                    continue
                gas = rec["gas"]
                if gases is not None and gas != "" and gas not in gases:
                    continue
                if tags is not None and rec["tag"] not in tags:
                    continue
                if rec["tag"] in exclude_tags:
                    continue
                fl = rec.get("flags", "")
                fo = fit_only(rec["source"], fl)
                if flagged_out(fl) and not fo:
                    continue                 # GasBrineBench default view + fit-only targets
                if rel is not None and not fo and (fname, i) not in rel:
                    continue                 # reliable rows only
                mi = tuple(float(rec[f"m_{ion}"]) for ion in IONS)
                if salts is not None and salt_label(mi) not in salts:
                    continue
                T = float(rec["T_K"])
                if t_range and not (t_range[0] <= T <= t_range[1]):
                    continue
                P = float(rec["P_bar"]) if rec["P_bar"] != "" else math.nan
                if p_range and not math.isnan(P) and not (
                        p_range[0] <= P <= p_range[1]):
                    continue
                value = float(rec["value"])
                rows.append(Row(
                    row_id=f"{fname}#{i}",
                    dataset_id=rec["dataset_id"], source=rec["source"],
                    gas=gas, prop=prop, T_K=T, P_bar=P, mi=mi,
                    value=value,
                    sigma=_sigma_for(prop, value, rec["uncertainty"]),
                    quality=rec["quality"], tag=rec["tag"]))
    return rows


def stratified_subset(rows, max_rows_per_group, seed=0, by_prop=False,
                      source_map=None):
    """Deterministic (seeded) thinning to <= max_rows_per_group rows
    per (gas, salt-label, source) group, spread over (T, P).

    Within a group the rows are shuffled with random.Random(seed) and
    then STABLY sorted by (T, P): the shuffle only decides ties, so
    the spread over conditions is deterministic and reproducible for
    a given seed.  Evenly spaced indices over the sorted group are
    kept.  Output preserves the input row order (so the residual
    vector layout is independent of the grouping).

    ``by_prop`` makes the selection SCOPE-STABLE, in two ways at once:

    1. the property family joins the grouping key, so the quota is per
       (family, gas, salt, source) and every family is guaranteed its
       own coverage instead of competing for one shared quota;
    2. each group draws its tie-break order from its OWN generator,
       ``Random((seed, key))``, instead of consuming one shared stream
       in group order.

    Both are needed for the property this mode exists to provide: the
    rows a solubility-only objective selects are EXACTLY the
    solubility rows a wider objective selects over the same database.
    Without (1) adding a family steals quota from solubility; without
    (2) adding a family shifts every later group's position in the
    shared random stream.  Either way, a round-1-vs-round-2 difference
    stops being attributable to objective scope alone.

    ``source_map`` (source cell -> publication id, e.g. bench/data/
    source_groups.csv 'paper') replaces the raw source cell in the
    grouping key.  GasBrineBench stores some papers as one source cell
    per data file (ALGHAFRI(2012) / EXP_NaCl_T298K.txt, ...), so without
    the map each temperature file of one paper gets its own quota and a
    single laboratory is over-represented (905 brine-density rows, all
    from one laboratory, kept 500 of 905 under a quota of 12 per file).

    It is OFF by default because every checkpoint written before
    2026-09-14 was thinned without it, and turning it on silently
    would invalidate those row selections."""
    rows = list(rows)
    if max_rows_per_group is None or max_rows_per_group <= 0:
        return rows
    rng = random.Random(seed)
    groups = defaultdict(list)
    for r in rows:
        src = source_map.get(r.source, r.source) if source_map else r.source
        key = (r.gas, salt_label(r.mi), src)
        groups[(r.prop,) + key if by_prop else key].append(r)
    keep_ids = set()
    for key in sorted(groups):
        g = list(groups[key])
        # seeded tie-break only (see the by_prop note above)
        (random.Random(repr((seed, key))) if by_prop else rng).shuffle(g)
        g.sort(key=lambda r: (r.T_K,
                              r.P_bar if math.isfinite(r.P_bar) else 0.0))
        k = min(max_rows_per_group, len(g))
        if k == 1:
            idx = [0]
        else:
            idx = sorted({round(j * (len(g) - 1) / (k - 1))
                          for j in range(k)})
        keep_ids.update(g[j].row_id for j in idx)
    return [r for r in rows if r.row_id in keep_ids]


# ============================================================ row evaluation
def evaluate_row(model: BrineGasModel, row: Row) -> float:
    """Dispatch one database row to the frozen BrineGasModel contract.
    Raises whatever the model raises (classified by the caller)."""
    mi = list(row.mi)
    p = row.prop
    if p == "solubility_molality":
        return float(model.solubility(row.gas, row.T_K, row.P_bar, mi))
    if p == "xc_saltfree":
        m = float(model.solubility(row.gas, row.T_K, row.P_bar, mi))
        return conventions.molality_to_xc_saltfree(m)
    if p == "y_h2o":
        return float(model.y_h2o(row.gas, row.T_K, row.P_bar, mi))
    if p == "rho":
        return float(model.rho_brine(row.T_K, row.P_bar, mi))
    if p == "phi_osm":
        return float(model.phi_osm(row.T_K, row.P_bar, mi))
    if p == "psat_ratio":
        # database stores P(mi, T) / P(0, T) — Haas 1976 construction
        return (float(model.psat_brine(row.T_K, mi))
                / float(model.psat_brine(row.T_K, [0.0] * 6)))
    if p == "dh_sol":
        # base contract takes P in MPa; database stores bar
        return float(model.dh_sol(row.gas, row.T_K, row.P_bar * 0.1, mi))
    # eps_r (and any future family) has no capability on the frozen
    # contract -> structurally absent, dropped at prescreen
    raise NotAvailable(f"no model capability for property {p!r}")


def _classified_eval(model, row):
    """(status, value): 'ok' | 'nonfinite' | 'unsupported' |
    'notavailable' | 'error'."""
    try:
        v = evaluate_row(model, row)
    except Unsupported:
        return ("unsupported", None)
    except NotAvailable:
        return ("notavailable", None)
    except Exception:
        return ("error", None)
    if v is None or not math.isfinite(v):
        return ("nonfinite", None)
    return ("ok", float(v))


# ========================================================= model resolution
def _fallback_factories():
    """Bootstrap constructors, used when bench.models.REGISTRY is
    absent or does not know the name (the registry is written by the
    scoring agent in parallel).  Imports are lazy so that one broken
    model package cannot break the others."""
    def sw(variant):
        def make():
            from bench.models.soreide_whitson import SoreideWhitson
            return SoreideWhitson(variant)
        return make

    def pkg(module, cls):
        def make():
            import importlib
            m = importlib.import_module(f"bench.models.{module}")
            return getattr(m, cls)()
        return make

    return {
        "sw_original": sw("original"),
        "sw_msw": sw("msw"),
        "sw_liu2022": sw("liu2022"),
        "sw_liu2022_ascomputed": sw("liu2022_ascomputed"),
        "soreide_whitson": sw("original"),
        "duan_sun_co2": pkg("correlations", "DuanSun2006CO2"),
        "duan_mao_ch4": pkg("correlations", "DuanMao2006CH4"),
        "e_pr_cpa": pkg("e_pr_cpa", "EPRCPA"),
        "e_pr_cpa_nb": (lambda: __import__(
            "bench.models.e_pr_cpa.model_nb", fromlist=["EPRCPANumba"]).EPRCPANumba()),
        "epcsaft": pkg("epcsaft", "EpcSaftHeld"),
        "esaft_vr_mie": pkg("esaft_vr_mie", "ESaftVRMie"),
        "esaft_vr_mie_teqp": (lambda: __import__(
            "bench.models.esaft_vr_mie", fromlist=["ESaftVRMie"]
        ).ESaftVRMie(engine="teqp")),
        "esaft_vr_mie_teqp_nb": (lambda: __import__(
            "bench.models.esaft_vr_mie", fromlist=["ESaftVRMie"]
        ).ESaftVRMie(engine="teqp_nb")),
        "ecpa_ours": pkg("ecpa_ours", "EcpaOursModel"),
    }


def resolve_model(spec):
    """Turn a model spec into a live BrineGasModel.

    * BrineGasModel instance -> returned as-is
    * callable               -> called (factory)
    * str                    -> bench.models.REGISTRY[name] first
      (registry entries may be instances, classes, or factories),
      then the _fallback_factories bootstrap map.
    """
    if isinstance(spec, BrineGasModel):
        return spec
    if callable(spec):
        return spec()
    if not isinstance(spec, str):
        raise TypeError(f"cannot resolve model spec {spec!r}")
    obj = None
    try:                                   # registry access kept inside
        from bench.models import REGISTRY  # the function, per the plan
        obj = REGISTRY.get(spec) if hasattr(REGISTRY, "get") else None
    except Exception:
        obj = None
    if obj is None:
        fac = _fallback_factories().get(spec)
        if fac is None:
            raise KeyError(
                f"unknown model {spec!r}: not in bench.models.REGISTRY "
                f"and not in the refit fallback map "
                f"{sorted(_fallback_factories())}")
        return fac()
    if isinstance(obj, BrineGasModel):
        return obj
    if callable(obj):                      # class or factory
        return obj()
    raise TypeError(f"registry entry for {spec!r} is not usable: {obj!r}")


# ============================================================ pool plumbing
_G = {}                                    # worker-process globals


def _pool_init(model_spec, rows):
    """Pool initializer: build the model ONCE per worker."""
    _G["model"] = resolve_model(model_spec)
    _G["rows"] = rows


def _pool_eval(task):
    params, idx = task
    model = _G["model"]
    try:
        model.set_params(params)
    except Exception:
        return ("error", None)
    return _classified_eval(model, _G["rows"][idx])


class _Evaluator:
    """Maps a free-parameter dict onto (status, value) per row, either
    serially in-process or over a spawn pool.

    ``neighbor_order=True`` (set from the model's
    ``prefers_neighbor_ordering`` attribute, e.g. eSAFT-VR Mie)
    EVALUATES the rows sorted by (gas, salt composition, T, P) so
    that successive tasks in a worker are physical neighbors and the
    model's warm-start carry-over can reuse the previous converged
    state; results are always RETURNED in the original row order, so
    the residual layout, checkpoints and row ids are unaffected."""

    def __init__(self, model_spec, rows, nproc, neighbor_order=False):
        self.rows = rows
        self.note = ""
        self.pool = None
        if neighbor_order and len(rows) > 1:
            self._order = sorted(
                range(len(rows)),
                key=lambda i: (rows[i].gas, rows[i].mi, rows[i].T_K,
                               rows[i].P_bar
                               if math.isfinite(rows[i].P_bar) else 0.0))
        else:
            self._order = list(range(len(rows)))
        if nproc and nproc > 1:
            try:                       # instance specs must survive pickle
                pickle.dumps(model_spec)
            except Exception:
                self.note = ("model spec not picklable -> serial "
                             "evaluation despite nproc>1")
                nproc = 1
        if nproc and nproc > 1:
            ctx = mp.get_context("spawn")
            self.pool = ctx.Pool(nproc, initializer=_pool_init,
                                 initargs=(model_spec, rows))
            self.chunk = max(1, len(rows) // (nproc * 4))
            self._nproc = nproc
        else:
            self.model = resolve_model(model_spec)
            self._nproc = 1

    def _unscramble(self, res_in_eval_order):
        out = [None] * len(self.rows)
        for pos, i in enumerate(self._order):
            out[i] = res_in_eval_order[pos]
        return out

    def __call__(self, params):
        if self.pool is not None:
            tasks = [(params, i) for i in self._order]
            return self._unscramble(
                self.pool.map(_pool_eval, tasks, chunksize=self.chunk))
        out = [None] * len(self.rows)
        for i in self._order:
            try:
                self.model.set_params(params)
            except Exception:
                out[i] = ("error", None)
                continue
            out[i] = _classified_eval(self.model, self.rows[i])
        return out

    def eval_many(self, params_list):
        """Evaluate SEVERAL parameter dicts in one tiled map over the
        pool: tasks are laid out (param-set major, row minor) so the
        n_sets * n_rows independent evaluations share the pool with a
        single barrier at the end instead of one barrier per set.
        Returns one results list (as from __call__) per parameter
        dict, in order.  Serial fallback evaluates set-by-set — same
        numbers, no tiling."""
        n = len(self.rows)
        if self.pool is not None and len(params_list) > 1:
            tasks = [(p, i) for p in params_list for i in self._order]
            chunk = max(1, len(tasks) // (self._nproc * 8))
            flat = self.pool.map(_pool_eval, tasks, chunksize=chunk)
            return [self._unscramble(flat[k * n:(k + 1) * n])
                    for k in range(len(params_list))]
        return [self(p) for p in params_list]

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool.join()
            self.pool = None


# ================================================================== result
class RefitResult:
    """Outcome of run_refit (also reconstructed from a 'done'
    checkpoint on re-invocation)."""

    def __init__(self, **kw):
        self.done = kw["done"]
        self.message = kw["message"]
        self.param_names = kw["param_names"]
        self.x_published = kw["x_published"]
        self.x_best = kw["x_best"]
        self.cost_published = kw["cost_published"]
        self.cost = kw["cost"]
        self.nfev = kw["nfev"]
        self.n_fail = kw["n_fail"]
        self.n_rows_fit = kw["n_rows_fit"]
        self.selected_row_ids = kw["selected_row_ids"]
        self.dropped_row_ids = kw["dropped_row_ids"]
        self.family_table_published = kw["family_table_published"]
        self.family_table = kw["family_table"]
        self.checkpoint_path = kw.get("checkpoint_path")
        self.evaluator_note = kw.get("evaluator_note", "")

    def improvement(self):
        """Fractional objective reduction vs the published start."""
        if not self.cost_published:
            return 0.0
        return 1.0 - self.cost / self.cost_published

    def param_table(self):
        lines = [f"{'parameter':<22}{'published':>16}{'refit':>16}"]
        for n in self.param_names:
            lines.append(f"{n:<22}{self.x_published[n]:>16.7g}"
                         f"{self.x_best[n]:>16.7g}")
        return "\n".join(lines)

    def family_report(self):
        hdr = (f"{'family':<22}{'n':>5}{'nfail':>6}"
               f"{'AAD%pub':>9}{'AAD%fit':>9}")
        lines = [hdr]
        for fam in sorted(self.family_table):
            tp = self.family_table_published.get(fam, {})
            tb = self.family_table[fam]
            def fmt(t):
                a = t.get("aad_rel_pct")
                return f"{a:>9.2f}" if a is not None else f"{'-':>9}"
            lines.append(f"{fam:<22}{tb['n']:>5}{tb['n_fail']:>6}"
                         f"{fmt(tp)}{fmt(tb)}")
        return "\n".join(lines)


def aad_dev(prop, value, obs):
    """Paper-metric deviation of one evaluated row (scoring.py basis):
    relative percent, or absolute for AAD_ABS_PROPS.  None when a
    relative deviation is undefined (zero reference; the scorer
    demotes such rows to failed)."""
    if prop in AAD_ABS_PROPS:
        return value - obs
    if obs == 0.0 or not math.isfinite(obs):
        return None
    return 100.0 * (value - obs) / obs


#: property families that round uD3 splits by gas (see family_key)
GAS_SPLIT_PROPS = ("solubility_molality", "xc_saltfree", "y_h2o")


def family_key(row, split_gases=None):
    """Objective family of one row.  Without ``split_gases`` (rounds
    u1/u2/uD/uD2) the family is the property.  With ``split_gases``
    (round uD3, e.g. ("co2", "ch4")) each gas-phase property in
    GAS_SPLIT_PROPS is split: one family per listed gas, and ONE pooled
    family "<prop>@other" for every other gas.  Each family has weight
    one in the AAD objective."""
    if not split_gases or row.prop not in GAS_SPLIT_PROPS:
        return row.prop
    g = row.gas if row.gas in split_gases else "other"
    return f"{row.prop}@{g}"


def aad_objective(rows, results, keep, penalty=None, split_gases=None):
    """Exact (unsmoothed) uD objective: sum over families of the mean
    |dev| over the family's fitted rows, failed rows charged the
    AAD_PENALTY.  Returns (total, {family: dict(n, n_fail, aad)})."""
    penalty = penalty or AAD_PENALTY
    fam = defaultdict(lambda: [0, 0, 0.0])
    for row, (status, v), k in zip(rows, results, keep):
        if not k:
            continue
        t = fam[family_key(row, split_gases)]
        t[0] += 1
        d = aad_dev(row.prop, v, row.value) if status == "ok" else None
        if d is None or not math.isfinite(d):
            t[1] += 1
            t[2] += penalty["abs" if row.prop in AAD_ABS_PROPS else "rel"]
        else:
            t[2] += abs(d)
    per = {f: dict(n=n, n_fail=nf, aad=tot / n)
           for f, (n, nf, tot) in fam.items()}
    return float(sum(v["aad"] for v in per.values())), per


def _family_table(rows, results, keep, split_gases=None):
    """Per-family {n, n_fail, aad_rel_pct, rmse_sigma} from one
    evaluation.  AAD is over 'ok' rows with nonzero data value."""
    fam = defaultdict(lambda: dict(n=0, n_fail=0, _ad=[], _rs=[], _pd=[]))
    for row, (status, v), k in zip(rows, results, keep):
        if not k:
            continue
        t = fam[family_key(row, split_gases)]
        t["n"] += 1
        if status != "ok":
            t["n_fail"] += 1
            continue
        if row.value != 0.0:
            t["_ad"].append(abs(v - row.value) / abs(row.value))
        t["_rs"].append((v - row.value) / row.sigma)
        d = aad_dev(row.prop, v, row.value)
        if d is not None:
            t["_pd"].append(abs(d))
    out = {}
    for f, t in fam.items():
        out[f] = dict(
            n=t["n"], n_fail=t["n_fail"],
            aad_rel_pct=(100.0 * float(np.mean(t["_ad"]))
                         if t["_ad"] else None),
            rmse_sigma=(float(np.sqrt(np.mean(np.square(t["_rs"]))))
                        if t["_rs"] else None),
            # paper metric (rel % or abs, scoring.py basis), ok rows only
            aad_paper=(float(np.mean(t["_pd"])) if t["_pd"] else None),
            aad_kind=("abs" if f.split("@")[0] in AAD_ABS_PROPS
                      else "rel%"))
    return out


class _StopFit(Exception):
    """Internal: budget exhausted or eval-count stop requested."""


# =============================================== parallel FD Jacobian
def _fd_jac_replay(z, f0, eval_columns, rel_step, bounds):
    """2-point FD Jacobian, bit-identical to scipy's internal one,
    with the perturbed objective vectors computed in one batch.

    scipy's ``least_squares(..., jac='2-point', diff_step=rel_step,
    bounds=bounds)`` builds its Jacobian as
    ``approx_derivative(fun, x, rel_step, method='2-point', f0=f0,
    bounds=bounds)`` — one SEQUENTIAL ``fun`` call per column, with
    step sizes and bound-side flips decided inside approx_derivative.
    Rather than re-implementing (and version-chasing) that step
    logic, this helper runs approx_derivative TWICE with the same
    arguments:

    1. record pass — the callable stores each perturbed point and
       returns ``f0`` (the produced Jacobian is garbage, discarded);
    2. the recorded points are evaluated by ``eval_columns(points)``
       — typically a (column x row) tiled map over the worker pool —
       returning one residual vector per point, in order;
    3. replay pass — the callable hands back the batch results in
       the same order, so approx_derivative assembles the Jacobian
       from exactly the values the sequential scheme would have used.

    Because approx_derivative is deterministic in its query points,
    the result is bitwise identical to scipy's internal Jacobian
    whenever the objective itself is deterministic.
    """
    from scipy.optimize._numdiff import approx_derivative
    z = np.asarray(z, float)
    f0 = np.asarray(f0, float)
    points = []

    def record(zz):
        points.append(np.array(zz, float))
        return f0

    approx_derivative(record, z, rel_step=rel_step, method="2-point",
                      f0=f0, bounds=bounds)
    values = eval_columns(points)
    if len(values) != len(points):
        raise RuntimeError("eval_columns returned "
                           f"{len(values)} vectors for {len(points)} points")
    it = iter(values)

    def replay(zz):
        return next(it)

    J = approx_derivative(replay, z, rel_step=rel_step, method="2-point",
                          f0=f0, bounds=bounds)
    return np.atleast_2d(J)


# ================================================================== driver
def run_refit(model_spec, rows, *, checkpoint=None, budget_s=None,
              nproc=1, balance=None, penalty_sigma=PENALTY_SIGMA,
              seed=0, max_rows_per_group=None, stop_after_nfev=None,
              parallel_jac=False, verbose=False, label="refit",
              objective=None, thin_by_prop=False,
              ftol=1e-8, xtol=1e-8, gtol=1e-8, max_nfev=None,
              objective_kind="sigma", aad_penalty=None,
              aad_delta=AAD_DELTA, x_start=None, x_start_label=None,
              split_gases=None, thin_source_map=None):
    """Re-optimize a model's free parameters against benchmark rows.

    model_spec          str (registry / fallback name), factory
                        callable, or a live BrineGasModel instance
                        (instances force serial evaluation unless
                        picklable)
    rows                list[Row] (from load_rows or hand-built)
    checkpoint          json path for CHECKPOINT/RESUME; rewritten on
                        every cost improvement, marked done=True on
                        least_squares convergence
    budget_s            wall-clock budget for THIS invocation; on
                        expiry the driver checkpoints and returns
                        done=False (rerun with the same checkpoint to
                        resume from best z)
    balance             None/False = sigma weighting only (w=1);
                        True = sqrt(1/N_f) per family; dict = per-
                        family budgets B_f, w = sqrt(B_f/N_f)
    penalty_sigma       residual (in sigma units) for rows the model
                        fails on during fitting
    seed                stratified-subset seed (recorded either way)
    max_rows_per_group  optional stratified thinning applied here (so
                        the selection is recorded in the checkpoint)
    stop_after_nfev     stop (checkpointing) after this many objective
                        evaluations IN THIS RUN — deterministic
                        interruption for tests and dry runs
    parallel_jac        evaluate the n_params finite-difference
                        Jacobian columns of every TRF iteration as
                        ONE (column x row) tiled batch over the
                        worker pool instead of scipy's sequential
                        column loop (see the module docstring,
                        "Parallel finite-difference Jacobian"): same
                        steps, bit-identical trajectory, off by
                        default; budget/stop checks happen once per
                        Jacobian batch instead of once per column
    objective           OPTIONAL dict serialized verbatim into the
                        checkpoint under the key ``objective``.  The
                        caller is expected to put there everything
                        needed to rebuild this objective from scratch
                        -- property families, gas/salt/tag filters,
                        thinning, sigma policy, weights, and the md5
                        of the code and data that produced it.  The
                        driver adds nothing and validates nothing: it
                        is the CALLER's record of what it asked for.
                        Checkpoints written before version 2 have no
                        such block, and their objective had to be
                        reverse-engineered from ``selected_row_ids``.
    thin_by_prop        pass the property family into the thinning
                        group key (see :func:`stratified_subset`)
    ftol/xtol/gtol      least_squares termination tolerances (scipy
                        defaults); these, not a clock, are what
                        "converged" means here
    max_nfev            cap on least_squares' OWN function-evaluation
                        count; None keeps scipy's default (100 * n
                        parameters), which for a 60-parameter model is
                        a silent ~6000-evaluation ceiling.  Exceeding
                        it returns status 0 and is recorded as NOT
                        converged.
    objective_kind      "sigma" (rounds u1/u2: r = w (model-obs)/sigma)
                        or "aad" (round uD: r_i = smoothed
                        sign(dev) sqrt(|dev_i| / N_f), dev in the
                        paper's units, so sum r^2 = sum_f AAD_f; see
                        AAD_PENALTY / AAD_DELTA).  ``balance`` and
                        sigma are ignored under "aad" (the 1/N_f is
                        built in; there are no sigma floors).
    split_gases         round uD3: tuple of gases whose solubility /
                        xc_saltfree / y_h2o rows form their own AAD
                        families (others pooled per property); None =
                        one family per property (all earlier rounds).
                        See :func:`family_key`.
    x_start             optional {name: value} START point (fresh fits
                        only).  The prescreen and cost_published are
                        still evaluated at the PUBLISHED parameters, so
                        every start of one entrant has the same row set
                        and the same reference cost.

    NOTE (spawn semantics): with nproc > 1 the pool uses the spawn
    context, so a SCRIPT calling run_refit must protect the call with
    ``if __name__ == "__main__":`` — an unguarded module-level call is
    re-executed in every worker (the standard multiprocessing
    recursion trap).  bench/run_refit.py is guarded; pytest is safe.
    """
    rows = stratified_subset(list(rows), max_rows_per_group, seed=seed,
                             by_prop=thin_by_prop,
                             source_map=thin_source_map)
    if not rows:
        raise ValueError("no rows to fit")
    selected_ids = [r.row_id for r in rows]

    # ---- parameter space from the model's own declaration
    probe = resolve_model(model_spec)
    spec_list = probe.free_param_spec()
    if not spec_list:
        raise ValueError(
            f"model {getattr(probe, 'name', model_spec)!r} declares no "
            f"free parameters (free_param_spec is empty)")
    names = [s.name for s in spec_list]
    lo = np.array([s.lo for s in spec_list], float)
    hi = np.array([s.hi for s in spec_list], float)
    if np.any(hi <= lo):
        bad = [n for n, l, h in zip(names, lo, hi) if h <= l]
        raise ValueError(f"degenerate bracket(s) for {bad}")
    pub = np.clip(np.array([s.published for s in spec_list], float),
                  lo, hi)
    x_published = dict(zip(names, map(float, pub)))

    def to_z(x):
        return 1.0 + (np.asarray(x, float) - lo) / (hi - lo)

    def from_z(z):
        return lo + (np.asarray(z, float) - 1.0) * (hi - lo)

    # if a live instance was passed, evaluate through THAT instance
    ev_spec = probe if isinstance(model_spec, BrineGasModel) else model_spec
    evaluator = _Evaluator(
        ev_spec, rows, nproc,
        neighbor_order=bool(getattr(probe, "prefers_neighbor_ordering",
                                    False)))

    ck = Path(checkpoint) if checkpoint else None
    model_name = (model_spec if isinstance(model_spec, str)
                  else getattr(probe, "name", type(probe).__name__))

    # ---- resume or prescreen
    state = dict(nfev=0, best=None, evals=[], wall_prev=0.0)
    resumed = False
    if ck is not None and ck.exists():
        prev = json.loads(ck.read_text())
        if prev.get("param_names") != names:
            raise ValueError(
                f"checkpoint {ck} was written for parameters "
                f"{prev.get('param_names')}, current model declares "
                f"{names}; use a fresh checkpoint path/tag")
        if prev.get("selected_row_ids") != selected_ids:
            raise ValueError(
                f"checkpoint {ck} was fitted on a different row "
                f"selection; use a fresh checkpoint path/tag")
        # The row selection catches a changed family/gas/thinning
        # choice, but not a changed WEIGHTING of the same rows -- and
        # resuming a balanced fit from an unbalanced iterate (or with
        # a different failure penalty) silently mixes two objectives
        # into one trajectory.
        if (prev.get("split_gases") or None) != (
                list(split_gases) if split_gases else None):
            raise ValueError(
                f"checkpoint {ck} was fitted with split_gases="
                f"{prev.get('split_gases')}, this run asks for "
                f"{split_gases}; use a fresh checkpoint path/tag")
        if prev.get("objective_kind", "sigma") != objective_kind:
            raise ValueError(
                f"checkpoint {ck} was fitted with objective_kind="
                f"{prev.get('objective_kind', 'sigma')}, this run asks "
                f"for {objective_kind}; use a fresh checkpoint path/tag")
        if (bool(prev.get("balance")) != bool(balance)
                or float(prev.get("penalty_sigma", PENALTY_SIGMA))
                != float(penalty_sigma)):
            raise ValueError(
                f"checkpoint {ck} was fitted with balance="
                f"{bool(prev.get('balance'))} penalty_sigma="
                f"{prev.get('penalty_sigma')}, this run asks for "
                f"balance={bool(balance)} penalty_sigma={penalty_sigma}; "
                f"use a fresh checkpoint path/tag")
        # For a model that carries a warm start between calls, the
        # WORKER COUNT is part of the objective, not just of the speed.
        # The pool chunk is n_rows // (nproc * 4), so nproc decides
        # which rows are a worker's neighbours and therefore which
        # flashes start warm.  Measured on eSAFT-VR Mie over the full
        # round-2 row set: identical to the bit across reruns at a
        # fixed nproc, but DIFFERENT between nproc 48 and 96 (same
        # statuses, converged values differing within solver
        # tolerance).  Resuming across a change would splice two
        # slightly different objectives into one trajectory.
        prev_nproc = (prev.get("objective") or {}).get("nproc")
        if (getattr(probe, "prefers_neighbor_ordering", False)
                and prev_nproc is not None and int(prev_nproc) != int(nproc)):
            raise ValueError(
                f"checkpoint {ck} was fitted by a warm-start model at "
                f"nproc={prev_nproc}, this run asks for nproc={nproc}. "
                f"For this model the worker count changes the objective "
                f"(pool chunking decides which flashes start warm); "
                f"resume at nproc={prev_nproc} or use a fresh tag")
        if prev.get("done"):
            evaluator.close()
            return RefitResult(
                done=True, message="checkpoint already done",
                param_names=names, x_published=x_published,
                x_best=prev["x_best"],
                cost_published=prev["cost_published"],
                cost=prev["cost"], nfev=prev["nfev_total"],
                n_fail=prev["n_fail"], n_rows_fit=prev["n_rows_fit"],
                selected_row_ids=selected_ids,
                dropped_row_ids=prev["dropped_row_ids"],
                family_table_published=prev["family_table_published"],
                family_table=prev["family_table_best"],
                checkpoint_path=str(ck),
                evaluator_note=evaluator.note)
        resumed = True
        dropped_ids = list(prev["dropped_row_ids"])
        cost_published = prev["cost_published"]
        fam_pub = prev["family_table_published"]
        z0 = np.clip(np.array(prev["z_best"], float), 1.0, 2.0)
        state["nfev"] = prev.get("nfev_total", 0)
        state["wall_prev"] = prev.get("wall_s_total", 0.0)
        keep = [r.row_id not in set(dropped_ids) for r in rows]
        if verbose:
            print(f"[refit/{model_name}] resuming from {ck} "
                  f"(cost {prev['cost']:.6e}, nfev {state['nfev']})")
    else:
        res0 = evaluator(x_published)
        dropped_ids = [row.row_id for row, (st, _) in zip(rows, res0)
                       if st in ("unsupported", "notavailable")]
        keep = [r.row_id not in set(dropped_ids) for r in rows]
        z0 = to_z(pub)
        if x_start is not None:
            missing = [n for n in names if n not in x_start]
            if missing:
                evaluator.close()
                raise ValueError(f"x_start lacks parameters {missing}")
            xs = np.array([float(x_start[n]) for n in names])
            z0 = to_z(np.clip(xs, lo, hi))
            # A model whose validity guard depends on its parameter values (e-PR-CPA:
            # its 3.5 mol/kg guard applies to the published set only) is screened at
            # the START point, so the fit is offered every row the started model can
            # evaluate.  For every other model support is structural and this branch
            # is skipped (no extra evaluation, identical dropped set).
            if getattr(probe, "support_depends_on_params", False):
                res_s = evaluator(dict(zip(names, map(float, np.clip(xs, lo, hi)))))
                dropped_ids = [row.row_id for row, (st, _) in zip(rows, res_s)
                               if st in ("unsupported", "notavailable")]
                keep = [r.row_id not in set(dropped_ids) for r in rows]

    n_fit = sum(keep)
    if n_fit == 0:
        evaluator.close()
        raise ValueError("model supports none of the selected rows "
                         f"(all {len(rows)} dropped at prescreen)")

    # ---- per-row weights (balance sqrt(B_f/N_f), else 1)
    if balance:
        n_by_fam = defaultdict(int)
        for row, k in zip(rows, keep):
            if k:
                n_by_fam[row.prop] += 1
        b_of = balance if isinstance(balance, dict) else {}
        weight = [math.sqrt(b_of.get(row.prop, 1.0) / n_by_fam[row.prop])
                  if k else 0.0 for row, k in zip(rows, keep)]
    else:
        weight = [1.0 if k else 0.0 for k in keep]

    if objective_kind not in ("sigma", "aad"):
        raise ValueError(f"objective_kind {objective_kind!r}")
    pen_aad = dict(AAD_PENALTY if aad_penalty is None else aad_penalty)
    n_fam = defaultdict(int)
    for row, k in zip(rows, keep):
        if k:
            n_fam[family_key(row, split_gases)] += 1

    def residuals_aad(results):
        r = np.empty(n_fit)
        n_fail = 0
        j = 0
        for row, (status, v), k in zip(rows, results, keep):
            if not k:
                continue
            nf = n_fam[family_key(row, split_gases)]
            d = aad_dev(row.prop, v, row.value) if status == "ok" else None
            if d is None or not math.isfinite(d):
                pen = pen_aad["abs" if row.prop in AAD_ABS_PROPS
                              else "rel"]
                r[j] = math.sqrt(pen / nf)
                n_fail += 1
            else:
                r[j] = d / math.sqrt(nf * math.sqrt(d * d
                                                    + aad_delta ** 2))
            j += 1
        return r, n_fail

    def residuals(results):
        if objective_kind == "aad":
            return residuals_aad(results)
        r = np.empty(n_fit)
        n_fail = 0
        j = 0
        for row, (status, v), k, w in zip(rows, results, keep, weight):
            if not k:
                continue
            if status == "ok":
                r[j] = w * (v - row.value) / row.sigma
            else:
                r[j] = penalty_sigma * w
                n_fail += 1
            j += 1
        return r, n_fail

    if not resumed:
        r0, nfail0 = residuals(res0)
        cost_published = 0.5 * float(r0 @ r0)
        fam_pub = _family_table(rows, res0, keep, split_gases)
        aad_pub = (aad_objective(rows, res0, keep, pen_aad, split_gases)
                   if objective_kind == "aad" else None)
    else:
        aad_pub = prev.get("aad_published")
    start_info = (prev.get("start") if resumed else dict(
        label=x_start_label or ("published" if x_start is None
                                else "x_start"),
        x0={n: float(v) for n, v in zip(names, from_z(z0))}))

    t0 = time.time()

    def write_checkpoint(done, ls_summary=None):
        if ck is None or state["best"] is None:
            return
        c, zb, results_b, nfail_b = state["best"]
        xb = from_z(zb)
        ck.parent.mkdir(parents=True, exist_ok=True)
        ck.write_text(json.dumps(dict(
            version=_CHECKPOINT_VERSION, model=model_name, label=label,
            done=done, seed=seed, balance=bool(balance),
            penalty_sigma=penalty_sigma,
            objective=objective,
            param_names=names,
            published=x_published,
            x_best={n: float(v) for n, v in zip(names, xb)},
            z_best=[float(v) for v in zb],
            cost=c, cost_published=cost_published,
            nfev_total=state["nfev"], n_fail=nfail_b,
            n_rows_total=len(rows), n_rows_fit=n_fit,
            selected_row_ids=selected_ids, dropped_row_ids=dropped_ids,
            family_table_published=fam_pub,
            family_table_best=_family_table(rows, results_b, keep, split_gases),
            objective_kind=objective_kind,
            split_gases=(list(split_gases) if split_gases else None),
            aad_penalty=(pen_aad if objective_kind == "aad" else None),
            aad_delta=(aad_delta if objective_kind == "aad" else None),
            aad_published=aad_pub,
            aad_best=(aad_objective(rows, results_b, keep, pen_aad, split_gases)
                      if objective_kind == "aad" else None),
            start=start_info,
            t_eval_mean_s=(round(float(np.mean(state["evals"])), 4)
                           if state["evals"] else None),
            wall_s_total=round(state["wall_prev"] + time.time() - t0, 1),
            ls=ls_summary), indent=1))

    def _check_stops():
        if budget_s is not None and time.time() - t0 > budget_s:
            raise _StopFit("wall-clock budget exhausted")
        if (stop_after_nfev is not None
                and len(state["evals"]) >= stop_after_nfev):
            raise _StopFit(f"stop_after_nfev={stop_after_nfev} reached")

    def _track(z, results, dt):
        """Shared bookkeeping for one objective evaluation."""
        state["evals"].append(dt)
        state["nfev"] += 1
        r, n_fail = residuals(results)
        c = 0.5 * float(r @ r)
        if state["best"] is None or c < state["best"][0]:
            state["best"] = (c, np.array(z, float), results, n_fail)
            write_checkpoint(done=False)
            if verbose:
                print(f"[refit/{model_name}] nfev {state['nfev']:4d}  "
                      f"cost {c:.6e}  n_fail {n_fail}", flush=True)
        return r

    state["last"] = None       # (z, residual vector) of the newest eval

    def fun_z(z):
        _check_stops()
        te = time.time()
        results = evaluator({n: float(v)
                             for n, v in zip(names, from_z(z))})
        r = _track(z, results, time.time() - te)
        state["last"] = (np.array(z, float), r.copy())
        return r

    def _eval_columns(points):
        """Batch-evaluate the FD-perturbed points of one Jacobian
        over the pool ((column x row) tiling), with the same per-
        evaluation bookkeeping as fun_z."""
        _check_stops()
        te = time.time()
        params_list = [{n: float(v) for n, v in zip(names, from_z(p))}
                       for p in points]
        results_list = evaluator.eval_many(params_list)
        dt = (time.time() - te) / max(len(points), 1)
        return [_track(p, results, dt)
                for p, results in zip(points, results_list)]

    def jac_z(z):
        z = np.asarray(z, float)
        last = state["last"]
        if last is not None and np.array_equal(last[0], z):
            f0 = last[1]     # TRF always evaluates fun at x first
        else:                # defensive: recompute (counts as an eval)
            f0 = fun_z(z)
        return _fd_jac_replay(z, f0, _eval_columns, 1e-3, (1.0, 2.0))

    message, ls_summary, done = "", None, False
    try:
        if parallel_jac:
            # jac_z reproduces the diff_step=1e-3 2-point scheme
            # bit-identically (see _fd_jac_replay); diff_step itself
            # is meaningless to scipy once jac is a callable
            res = least_squares(fun_z, np.clip(z0, 1.0, 2.0),
                                jac=jac_z, bounds=(1.0, 2.0),
                                method="trf", x_scale=1.0,
                                ftol=ftol, xtol=xtol, gtol=gtol,
                                max_nfev=max_nfev)
        else:
            res = least_squares(fun_z, np.clip(z0, 1.0, 2.0),
                                bounds=(1.0, 2.0), method="trf",
                                diff_step=1e-3, x_scale=1.0,
                                ftol=ftol, xtol=xtol, gtol=gtol,
                                max_nfev=max_nfev)
        ls_summary = dict(status=int(res.status), message=res.message,
                          cost=float(res.cost), nfev=int(res.nfev),
                          optimality=float(res.optimality),
                          ftol=ftol, xtol=xtol, gtol=gtol,
                          max_nfev=max_nfev)
        # trf's final iterate is its best; but our tracked best is
        # authoritative (it can only be <= the final by construction).
        #
        # status > 0 means one of TRF's own termination criteria fired
        # (1 gtol, 2 ftol, 3 xtol, 4 ftol+xtol).  status == 0 means it
        # ran out of function evaluations -- a BUDGET, not a
        # convergence, and recording it as done=True is precisely the
        # error that let three stopped iterates be quoted as refit
        # results.  -1 is improper input.
        done = int(res.status) > 0
        message = (f"converged: {res.message}" if done else
                   f"NOT CONVERGED (least_squares status "
                   f"{res.status}): {res.message}")
        write_checkpoint(done=done, ls_summary=ls_summary)
    except _StopFit as e:
        message = str(e)
        write_checkpoint(done=False)
    finally:
        evaluator.close()

    if state["best"] is None:
        # stopped before a single evaluation (e.g. budget_s=0 resume)
        raise RuntimeError(f"no objective evaluation completed: {message}")

    c_best, z_best, results_best, nfail_best = state["best"]
    x_best = {n: float(v) for n, v in zip(names, from_z(z_best))}
    # leave a passed-in live instance at the best parameters
    if isinstance(model_spec, BrineGasModel):
        probe.set_params(x_best)
    return RefitResult(
        done=done, message=message, param_names=names,
        x_published=x_published, x_best=x_best,
        cost_published=cost_published, cost=c_best,
        nfev=state["nfev"], n_fail=nfail_best, n_rows_fit=n_fit,
        selected_row_ids=selected_ids, dropped_row_ids=dropped_ids,
        family_table_published=fam_pub,
        family_table=_family_table(rows, results_best, keep, split_gases),
        checkpoint_path=str(ck) if ck else None,
        evaluator_note=evaluator.note)
