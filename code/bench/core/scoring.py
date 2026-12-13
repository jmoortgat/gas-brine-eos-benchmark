"""Scoring engine: evaluate one benchmark model against the database.

Entry point: :func:`score` -> ``(scored_rows, summary)`` DataFrames.
The row loader (:func:`load_rows`) and grouped metrics
(:func:`summarize`) are also public so the CLI and tests reuse them.

Design decisions
----------------

**Dispatch** (per-row, on the ``property`` column):

======================  ============================================
property                model call / basis
======================  ============================================
``solubility_molality`` ``solubility(gas,T,P,mi)`` (native molality)
``xc_saltfree``         ``solubility`` then
                        ``conventions.molality_to_xc_saltfree`` —
                        i.e. the model always speaks molality (frozen
                        contract) and scoring converts to the ROW's
                        native basis, never the other way around
``y_h2o``               ``y_h2o(gas,T,P,mi)``
``rho``                 ``rho_brine(T,P,mi)``  [kg/m3]
``phi_osm``             ``phi_osm(T,P,mi)``
``psat_ratio``          ``psat_brine(T,mi) / psat_brine(T,0)`` (two
                        calls; either raising NotAvailable -> absent)
``dh_sol``              ``dh_sol(gas,T,P_MPa,mi)`` — NOTE the frozen
                        base signature takes **MPa** while the
                        database stores bar; converted here (P/10)
anything else           row counted ``unsupported`` (e.g. the
                        ``eps_r`` extension family; excluded from
                        :func:`load_rows` defaults anyway)
======================  ============================================

**Capability bookkeeping** — every row lands in exactly one status,
nothing is silently dropped and no failure is ever scored as a value:

- ``ok``          finite prediction, deviation recorded
- ``unsupported`` model raised :class:`bench.core.base.Unsupported`
                  (system outside its parameterization)
- ``absent``      model raised :class:`bench.core.base.NotAvailable`
                  (property not provided at all)
- ``failed``      any other exception, or a non-finite / non-numeric
                  prediction, or a zero reference value for a
                  relative-deviation property (error text kept)

**Deviation / AAD basis** (documented choice): relative percent
``100*(pred-obs)/obs`` on the row's native basis for
solubility_molality, xc_saltfree, y_h2o, rho and dh_sol (all far from
zero in the database; a zero reference is demoted to ``failed`` rather
than dividing); ABSOLUTE deviation ``pred-obs`` for ``phi_osm`` and
``psat_ratio``, whose natural O(1) scales make absolute numbers the
literature convention (phi in phi-units, ratio in ratio-units).
``dev_kind`` ("rel%"/"abs") is carried in the summary so units are
never mixed: grouped metrics are only aggregated within one property.

**Parallelism** — a ``multiprocessing`` *spawn* pool (fork is unsafe
under the numeric stacks); the pool initializer constructs the model
ONCE per worker process from the registry name (and applies the
optional ``params`` override), so per-point cost excludes model
construction. Spawn re-imports ``bench`` in the child from the same
interpreter (``sys.executable``) and inherited ``PYTHONPATH`` /
``sys.path[0]``, which is exactly what makes the venv-only engines
work when the parent runs under the SAFT interpreter. ``nproc=1``
runs serially in-process (no pickling — used by the FakeModel tests).

**Point cache** — one file per model in ``bench/cache/``, keyed
``(params_hash, row_id)``:

- ``row_id`` = md5 over the raw csv identity fields (dataset_id,
  source, gas, property, T_K, P_bar, the six molalities, value), so
  ids are stable across reloads and row reordering, and change when
  a data value changes (correct: the point is then new).
- ``params_hash`` = md5 over the model's current flat param dict
  (published set merged with any ``params`` override), so a refit
  automatically invalidates the cache while the published entry keeps
  its rows. Rows for other hashes are retained in the file
  (incremental across parameter sets).
- All statuses are cached, including ``failed`` (slow failures are
  real information); ``use_cache=False`` forces full re-evaluation
  (CLI ``--fresh``) after a code fix.
- Format: parquet via pyarrow when available, else a csv twin with
  the same stem (the project venv currently has no pyarrow); the
  loader accepts either, preferring parquet.

**Timing** — wall-clock ``t_s`` per point is measured around the
single property evaluation in the worker (median reported per group;
cache hits carry their originally measured ``t_s``, which is a real
evaluation time). Engine language is taken from ``model.engine`` and
stamped on the summary for the timing caveat.

**Stress mode** (``score(..., stress=True)``, CLI ``--stress``) —
opt-in evaluation OUTSIDE the models' published/tested validity
domains, distinguishing two kinds of "unsupported":

- STRUCTURAL: the model cannot compute at all (missing ion or gas
  parameters, e.g. Soreide-Whitson with CaCl2, ePC-SAFT with
  sulfate). These raise ``Unsupported`` in every mode; stress mode
  changes nothing.
- POLICY: validity-range caps the model authors (or we) imposed where
  the model CAN compute (e.g. the e-PR-CPA ``MS_MAX_GAS = 3.5``
  mol/kgw gas-brine guard). Under stress these guards are bypassed
  and the model's honest out-of-domain prediction is scored — large
  deviations (or convergence failures) are exactly the information
  the stress tables exist to expose.

Convention: before any evaluation the harness sets the attribute
``model.stress = True/False`` on the constructed model (both in the
serial probe and in every spawn worker); models consult
``self.stress`` inside their POLICY guards only. Models without
policy guards simply never read it. In stress mode every scored row
carries the extra column ``stress_evaluated = True`` so downstream
tables can separate in-domain from stress numbers; in default mode
the column is NOT added, keeping default outputs byte-identical.
The cache key incorporates the flag: :func:`params_hash_of` injects
a reserved ``"__stress__": True`` entry into the hashed parameter
blob when (and only when) stress is on, so stress rows and default
rows never collide in the per-model cache file while all existing
default-mode cache entries keep their hash.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

from .base import IONS, NotAvailable, Unsupported
from .conventions import EXCLUDED_TAGS, flagged_out, molality_to_xc_saltfree, reliable_rows

# ---------------------------------------------------------------- paths
_BENCH_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = _BENCH_DIR / "data"
CACHE_DIR = _BENCH_DIR / "cache"
RESULTS_DIR = _BENCH_DIR / "results"

ION_COLS = [f"m_{ion}" for ion in IONS]

#: properties the engine can dispatch (order = presentation order)
SCORED_PROPS = ("solubility_molality", "xc_saltfree", "y_h2o", "rho",
                "phi_osm", "psat_ratio", "dh_sol")
#: relative-percent properties; the rest of SCORED_PROPS are absolute
REL_PROPS = frozenset(("solubility_molality", "xc_saltfree", "y_h2o",
                       "rho", "dh_sol"))
ABS_PROPS = frozenset(("phi_osm", "psat_ratio"))

SOLUBILITY_PROPS = frozenset(("solubility_molality", "xc_saltfree"))

#: csv families shipped by the data agent (eps_r deliberately not
#: loaded by default: it is outside the scoring vocabulary)
_DATA_FILES = ("solubility.csv", "y_h2o.csv", "rho.csv", "phi_osm.csv",
               "psat_ratio.csv", "dh_sol.csv")

_NUMERIC_COLS = ["T_K", "P_bar", "value", "uncertainty"] + ION_COLS
_ID_FIELDS = (["dataset_id", "source", "gas", "property", "T_K", "P_bar"]
              + ION_COLS + ["value"])


# ================================================================ loader
def load_rows(props=None, data_dir=None, limit=None,
              exclude_tags=EXCLUDED_TAGS) -> pd.DataFrame:
    """Load benchmark rows from the csv database (schema in
    bench/data/README.md) with a stable content-hash ``row_id``.

    ``props`` filters on the ``property`` column (sequence of names);
    ``exclude_tags`` drops rows carrying any of those ``tag`` values
    (default :data:`EXCLUDED_TAGS`, i.e. the liquid-liquid-regime
    hydrocarbon rows; pass ``()`` to score them deliberately);
    ``limit`` truncates AFTER filtering (deterministic csv order).
    Reads with ``keep_default_na=False`` so the empty ``gas`` of
    gas-free rows survives as ``''`` (README requirement); row_ids
    are computed from the raw csv strings BEFORE numeric conversion
    so float formatting can never change an id.
    """
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    frames = []
    for fname in _DATA_FILES:
        fpath = data_dir / fname
        if fpath.exists():
            fr = pd.read_csv(fpath, dtype=str, keep_default_na=False)
            fr["_file"], fr["_pos"] = fname, range(len(fr))
            frames.append(fr)
    if not frames:
        raise FileNotFoundError(f"no benchmark csv files under {data_dir}")
    df = pd.concat(frames, ignore_index=True)
    # content-hash id from raw strings (stable across reload/reorder)
    df["row_id"] = [
        hashlib.md5("|".join(vals).encode()).hexdigest()[:16]
        for vals in df[_ID_FIELDS].itertuples(index=False, name=None)
    ]
    # GasBrineBench load(reliable=True) membership, by file and position (GBB_RELIABLE.csv);
    # only when the vendored version ships it, so older outputs keep their columns
    rel = reliable_rows()
    if rel is not None:
        df["reliable"] = [(f, int(p)) in rel for f, p in zip(df["_file"], df["_pos"])]
    df = df.drop(columns=["_file", "_pos"])
    if "flags" in df.columns:                  # GasBrineBench v1.2 default view
        df = df[~df["flags"].fillna("").map(flagged_out)].reset_index(drop=True)
    for col in _NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col].replace("", None), errors="raise")
    if props is not None:
        df = df[df["property"].isin(set(props))].reset_index(drop=True)
    if exclude_tags:
        df = df[~df["tag"].isin(set(exclude_tags))].reset_index(drop=True)
    if limit is not None:
        df = df.iloc[:limit].reset_index(drop=True)
    return df


# ======================================================= per-row worker
def _eval_row(model, row: dict) -> dict:
    """Evaluate one benchmark row against a constructed model.

    Returns {'row_id', 'status', 'pred', 't_s', 'error'}; the
    deviation is computed later in the parent (it needs only obs and
    pred). Exceptions map to the status vocabulary in the module
    docstring; timing wraps exactly the model call(s).
    """
    prop = row["property"]
    gas = row["gas"]
    T = row["T_K"]
    P = row["P_bar"]
    mi = [row[c] for c in ION_COLS]
    out = {"row_id": row["row_id"], "status": "ok", "pred": float("nan"),
           "t_s": float("nan"), "error": ""}
    t0 = time.perf_counter()
    try:
        if prop == "solubility_molality":
            pred = model.solubility(gas, T, P, mi)
        elif prop == "xc_saltfree":
            pred = molality_to_xc_saltfree(model.solubility(gas, T, P, mi))
        elif prop == "y_h2o":
            pred = model.y_h2o(gas, T, P, mi)
        elif prop == "rho":
            pred = model.rho_brine(T, P, mi)
        elif prop == "phi_osm":
            pred = model.phi_osm(T, P, mi)
        elif prop == "psat_ratio":
            pred = model.psat_brine(T, mi) / model.psat_brine(T, [0.0] * 6)
        elif prop == "dh_sol":
            # frozen base signature takes P in MPa; database stores bar
            pred = model.dh_sol(gas, T, P / 10.0, mi)
        else:
            out["status"] = "unsupported"
            out["error"] = f"property {prop!r} not in scoring vocabulary"
            out["t_s"] = time.perf_counter() - t0
            return out
    except Unsupported as exc:
        out["status"] = "unsupported"
        out["error"] = str(exc) or exc.__class__.__name__
    except NotAvailable as exc:
        out["status"] = "absent"
        out["error"] = str(exc) or "NotAvailable"
    except Exception as exc:  # noqa: BLE001 -- bucketed, never dropped
        out["status"] = "failed"
        out["error"] = f"{exc.__class__.__name__}: {exc}"
    else:
        try:
            pred = float(pred)
        except (TypeError, ValueError):
            pred = float("nan")
        if math.isfinite(pred):
            out["pred"] = pred
        else:
            out["status"] = "failed"
            out["error"] = f"non-finite prediction {pred!r}"
    out["t_s"] = time.perf_counter() - t0
    return out


# -------------------------------------------------- multiprocessing glue
_WORKER_MODEL = None


def _pool_init(model_name: str, params, stress: bool = False):
    """Spawn-pool initializer: build the model once per process."""
    global _WORKER_MODEL
    from ..models import get_model
    _WORKER_MODEL = get_model(model_name)
    if params:
        _WORKER_MODEL.set_params(params)
    # stress-mode convention (module docstring): models consult
    # self.stress inside POLICY validity guards only
    _WORKER_MODEL.stress = bool(stress)


def _pool_eval(row: dict) -> dict:
    return _eval_row(_WORKER_MODEL, row)


# ================================================================= cache
def params_hash_of(model, params=None, stress: bool = False) -> str:
    """md5 (12 hex chars) of the model's current flat param dict =
    published set merged with the override actually applied.

    ``stress=True`` injects a reserved ``"__stress__": True`` entry
    into the hashed blob (no model parameter may use that key), so
    stress-mode evaluations get their own cache namespace; with
    ``stress=False`` (default) nothing is added and the hash is
    byte-identical to the pre-stress-mode convention, preserving all
    existing cache entries."""
    merged = dict(model.published_params())
    if params:
        merged.update(params)
    if stress:
        merged["__stress__"] = True
    blob = json.dumps(merged, sort_keys=True, default=float)
    return hashlib.md5(blob.encode()).hexdigest()[:12]


_CACHE_COLS = ["params_hash", "row_id", "status", "pred", "t_s", "error"]


def _cache_paths(model_name: str, cache_dir: Path):
    return (cache_dir / f"{model_name}.parquet",
            cache_dir / f"{model_name}.parquet.csv")


def _have_pyarrow() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def _load_cache(model_name: str, cache_dir: Path) -> pd.DataFrame:
    pq, csv = _cache_paths(model_name, cache_dir)
    if pq.exists() and _have_pyarrow():
        return pd.read_parquet(pq)
    if csv.exists():
        # empty error strings must stay ""; empty numeric cells -> NaN
        df = pd.read_csv(csv, dtype={"params_hash": str, "row_id": str,
                                     "status": str, "error": str},
                         keep_default_na=False)
        df["error"] = df["error"].fillna("")
        for col in ("pred", "t_s"):
            df[col] = pd.to_numeric(df[col].replace("", None),
                                    errors="coerce")
        return df
    return pd.DataFrame(columns=_CACHE_COLS)


def _save_cache(model_name: str, cache_dir: Path, df: pd.DataFrame):
    cache_dir.mkdir(parents=True, exist_ok=True)
    pq, csv = _cache_paths(model_name, cache_dir)
    df = df[_CACHE_COLS].drop_duplicates(subset=["params_hash", "row_id"],
                                         keep="last")
    if _have_pyarrow():
        df.to_parquet(pq, index=False)
    else:  # venv fallback, same stem + .csv (documented in docstring)
        df.to_csv(csv, index=False)


# ================================================================= score
def score(model_name: str, rows: pd.DataFrame, nproc: int = 1,
          params=None, use_cache: bool = True, cache_dir=None,
          stress: bool = False):
    """Evaluate ``model_name`` on ``rows`` (from :func:`load_rows`).

    Returns ``(scored, summary)``:

    - ``scored``: rows + ``salts``, ``status``, ``pred``, ``dev``,
      ``dev_kind``, ``t_s``, ``error``, ``cached`` (per-row file).
    - ``summary``: grouped metrics from :func:`summarize`, stamped
      with model/engine/params_hash.

    ``params`` optionally overrides parameters (applied via
    ``set_params`` in every worker; changes the cache hash).

    ``stress=True`` bypasses the models' POLICY validity guards (see
    the stress-mode section of the module docstring): the flag is set
    as ``model.stress`` on every constructed model, the cache hash
    gains the reserved ``__stress__`` entry, ``scored`` carries the
    extra column ``stress_evaluated=True``, and ``summary`` a
    ``stress=True`` column. Default (``stress=False``) output is
    byte-identical to before stress mode existed.
    """
    from ..models import get_model
    probe = get_model(model_name)          # also validates availability
    if params:
        probe.set_params(params)
    # stress-mode convention (module docstring): serial-path twin of
    # the _pool_init attribute set
    probe.stress = bool(stress)
    phash = params_hash_of(probe, params, stress=stress)
    engine = probe.engine

    rows = rows.reset_index(drop=True)
    cache_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    # The cache file is ALWAYS loaded, even under --fresh: a fresh run must
    # still preserve rows belonging to other parameter sets, and must purge
    # the stale rows it is about to supersede (see the write below).
    cache = _load_cache(model_name, cache_dir)
    hits = (cache[cache["params_hash"] == phash]
            .drop_duplicates(subset="row_id", keep="last")
            .set_index("row_id")
            if use_cache else
            pd.DataFrame(columns=_CACHE_COLS).set_index("row_id"))

    todo = rows[~rows["row_id"].isin(hits.index)]
    results = {}
    if len(todo):
        row_dicts = todo.to_dict("records")
        # warm-start row ordering (models with the
        # prefers_neighbor_ordering attribute, e.g. eSAFT-VR Mie):
        # evaluate rows sorted by (gas, salt composition, T, P) with a
        # chunked dispatch, so successive tasks inside one worker are
        # physical neighbors and the model can reuse its previous
        # converged flash state.  Result assembly is keyed by row_id,
        # so the evaluation order never affects the outputs.
        chunksize = 1
        if getattr(probe, "prefers_neighbor_ordering", False):
            def _key(rd):
                p = rd["P_bar"]
                return (rd["gas"], tuple(rd[c] for c in ION_COLS),
                        rd["T_K"], p if p == p else 0.0)
            row_dicts = sorted(row_dicts, key=_key)
            if nproc > 1:
                chunksize = max(1, len(row_dicts) // (nproc * 4))
        if nproc > 1:
            ctx = get_context("spawn")
            with ctx.Pool(nproc, initializer=_pool_init,
                          initargs=(model_name, params, stress)) as pool:
                for res in pool.imap_unordered(_pool_eval, row_dicts,
                                               chunksize=chunksize):
                    results[res["row_id"]] = res
        else:
            # serial path reuses the probe (already has params applied)
            for rd in row_dicts:
                res = _eval_row(probe, rd)
                results[res["row_id"]] = res
        new = pd.DataFrame(list(results.values()))
        new.insert(0, "params_hash", phash)
        # Persist in BOTH modes. Under --fresh the freshly evaluated rows
        # replace the stale ones for this params_hash (which is the whole
        # point of --fresh after a code fix); rows for other parameter sets
        # are carried through untouched. Writing only when use_cache was
        # true meant a --fresh run threw away everything it computed AND
        # left the superseded rows in place for the next non-fresh run.
        # Purge ONLY the rows this run actually re-evaluated, not the whole
        # params_hash block. There is no --cache-dir flag, so a partial
        # `--fresh --limit N` smoke run scores a subset against the real
        # cache; dropping the entire block would silently discard the rows
        # outside the subset. Scoped this way, a partial fresh run refreshes
        # what it touched and leaves the rest intact.
        if use_cache:
            keep = cache
        else:
            superseded = ((cache["params_hash"] == phash)
                          & cache["row_id"].isin(rows["row_id"]))
            keep = cache[~superseded]
        # avoid the pandas FutureWarning on concat with an empty
        # frame: an empty cache contributes nothing anyway
        merged = (new if not len(keep)
                  else pd.concat([keep, new], ignore_index=True))
        _save_cache(model_name, cache_dir, merged)

    # ---------------------------------------------- assemble per-row
    scored = rows.copy()
    stat, pred, t_s, err, was_cached = [], [], [], [], []
    for rid in scored["row_id"]:
        if rid in results:
            r, c = results[rid], False
        elif rid in hits.index:
            r, c = hits.loc[rid].to_dict(), True
        else:  # pragma: no cover — cannot happen
            raise RuntimeError(f"row {rid} neither evaluated nor cached")
        stat.append(r["status"])
        pred.append(float(r["pred"]) if r["pred"] == r["pred"] else
                    float("nan"))
        t_s.append(float(r["t_s"]))
        err.append(r["error"] if isinstance(r["error"], str) else "")
        was_cached.append(c)
    scored["status"] = stat
    scored["pred"] = pred
    scored["t_s"] = t_s
    scored["error"] = err
    scored["cached"] = was_cached
    scored["salts"] = [
        "+".join(ion for ion, c in zip(IONS, ION_COLS) if row[c] > 0)
        or "none"
        for row in scored[ION_COLS].to_dict("records")]

    # deviation on the row's native basis (see module docstring)
    devs, kinds = [], []
    for row in scored.to_dict("records"):
        prop, obs = row["property"], row["value"]
        kind = "rel%" if prop in REL_PROPS else "abs"
        kinds.append(kind)
        if row["status"] != "ok":
            devs.append(float("nan"))
            continue
        if kind == "rel%":
            if obs == 0 or not math.isfinite(obs):
                devs.append(float("nan"))
                row_ix = len(devs) - 1
                scored.iat[row_ix, scored.columns.get_loc("status")] = \
                    "failed"
                scored.iat[row_ix, scored.columns.get_loc("error")] = \
                    "zero/non-finite reference value"
            else:
                devs.append(100.0 * (row["pred"] - obs) / obs)
        else:
            devs.append(row["pred"] - obs)
    scored["dev"] = devs
    scored["dev_kind"] = kinds

    # stress-mode marker columns: only added under stress so that
    # default-mode outputs stay byte-identical (module docstring)
    if stress:
        scored["stress_evaluated"] = True

    summary = summarize(scored)
    summary.insert(0, "model", model_name)
    summary.insert(1, "engine", engine)
    summary.insert(2, "params_hash", phash)
    if stress:
        summary.insert(3, "stress", True)
    return scored, summary


# =============================================================== metrics
def in_slice(scored: pd.DataFrame, slc: str) -> pd.Series:
    """Boolean mask for a condition slice.

    - ``all``:      every row.
    - ``storage``:  CO2/gas-storage window 297-433 K AND P >= 50 bar,
      restricted to solubility rows (assignment definition; NaN P
      excludes itself).
    - ``high_m``:   total ion molality >= 4 mol/kg (any property).
    """
    if slc == "all":
        return pd.Series(True, index=scored.index)
    if slc == "storage":
        return (scored["property"].isin(SOLUBILITY_PROPS)
                & scored["T_K"].between(297.0, 433.0)
                & (scored["P_bar"] >= 50.0))
    if slc == "high_m":
        return scored[ION_COLS].sum(axis=1) >= 4.0
    raise ValueError(f"unknown slice {slc!r}")


SLICES = ("all", "storage", "high_m")
GROUP_KEYS = ["property", "gas", "salts", "source"]


def _metrics(block: pd.DataFrame) -> dict:
    ok = block[block["status"] == "ok"]
    m = {
        "N": int(len(ok)),
        "n_failed": int((block["status"] == "failed").sum()),
        "n_unsupported": int((block["status"] == "unsupported").sum()),
        "n_absent": int((block["status"] == "absent").sum()),
        "aad": float("nan"), "bias": float("nan"), "worst": float("nan"),
        "t_med_s": float(block["t_s"].median()) if len(block) else
                   float("nan"),
    }
    if len(ok):
        m["aad"] = float(ok["dev"].abs().mean())
        m["bias"] = float(ok["dev"].mean())
        m["worst"] = float(ok["dev"].abs().max())
    return m


def summarize(scored: pd.DataFrame) -> pd.DataFrame:
    """Grouped metrics table.

    For every slice in :data:`SLICES`: one row per
    (property, gas, salts, source) group, PLUS an overall row per
    property with gas/salts/source = 'ALL'. AAD/bias/worst carry the
    property's ``dev_kind`` units ("rel%" or "abs"); they are never
    aggregated across properties (a property='ALL' grand row exists
    per slice but reports counts and median timing only, its
    deviation columns stay NaN — mixing rel% with abs would be
    meaningless).
    """
    recs = []
    for slc in SLICES:
        sub = scored[in_slice(scored, slc)]
        if not len(sub):
            continue
        # fine groups
        for keys, block in sub.groupby(GROUP_KEYS, sort=True):
            rec = dict(zip(GROUP_KEYS, keys))
            rec["slice"] = slc
            rec["dev_kind"] = block["dev_kind"].iloc[0]
            rec.update(_metrics(block))
            recs.append(rec)
        # per-property overall
        for prop, block in sub.groupby("property", sort=True):
            rec = {"property": prop, "gas": "ALL", "salts": "ALL",
                   "source": "ALL", "slice": slc,
                   "dev_kind": block["dev_kind"].iloc[0]}
            rec.update(_metrics(block))
            recs.append(rec)
        # grand row: counts + timing only (units would mix)
        rec = {"property": "ALL", "gas": "ALL", "salts": "ALL",
               "source": "ALL", "slice": slc, "dev_kind": "mixed"}
        rec.update(_metrics(sub))
        rec["aad"] = rec["bias"] = rec["worst"] = float("nan")
        recs.append(rec)
    cols = (["slice"] + GROUP_KEYS
            + ["dev_kind", "N", "aad", "bias", "worst",
               "n_failed", "n_unsupported", "n_absent", "t_med_s"])
    return pd.DataFrame(recs, columns=cols)
