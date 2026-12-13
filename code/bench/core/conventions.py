"""Basis conversions shared by all models and the scoring harness.

Experimental papers report gas solubility on several bases; the
benchmark database stores molality [mol gas / kg water] and these
helpers convert for scoring against sources that use other bases.
"""
M_W = 0.01801528          # kg/mol, water

#: database ``tag`` values that no default row loader admits.
#: ``lle-regime`` marks condensable-hydrocarbon rows measured below the
#: hydrocarbon's critical temperature and at or above its own vapor
#: pressure: the hydrocarbon-rich phase there is a LIQUID, so the point
#: is a liquid--liquid mutual solubility, not a gas solubility, and
#: scoring it in the gas-solubility families would compare a model
#: against the wrong equilibrium.  The rows stay in the database (see
#: bench/data/QUALITY.md, "Phase-regime classification") and both
#: ``bench.core.scoring.load_rows`` and ``bench.core.refit.load_rows``
#: accept ``exclude_tags=()`` to score them deliberately.
EXCLUDED_TAGS = ("lle-regime",)

#: GasBrineBench v1.2 ``flags`` (';'-separated) that its own default loader drops.  Read
#: from bench/data/GBB_EXCLUDED_FLAGS.txt, which vendor_gbb.py copies from the vendored
#: version's gasbrinebench/vocab.py (DEFAULT_EXCLUDED_FLAGS), so the bench's default view
#: is the database's by construction and there is no second copy to drift.  Data vendored
#: before that file existed (v1.2-dev 60b16c4) fall back to the list of that version.
#: v1.1.1 files have no ``flags`` column and are unaffected.
_LEGACY_EXCLUDED_FLAGS = ("gas-out-of-scope", "hydrate-regime", "condensed-phase-uncertain",
                          "fugacity-as-pressure", "subfreezing", "volume-basis-uncertain",
                          "pressure-unstated")


def _gbb_excluded_flags():
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "data" / "GBB_EXCLUDED_FLAGS.txt"
    if not f.exists():
        return _LEGACY_EXCLUDED_FLAGS
    return tuple(ln.strip() for ln in f.read_text().splitlines()
                 if ln.strip() and not ln.startswith("#"))


EXCLUDED_FLAGS = _gbb_excluded_flags()

def reliable_rows():
    """{(family file name, position)} of GasBrineBench load(reliable=True), or None if the
    vendored version ships no GBB_RELIABLE.csv (then every default-view row is fitted)."""
    from pathlib import Path
    f = Path(__file__).resolve().parents[1] / "data" / "GBB_RELIABLE.csv"
    if not f.exists():
        return None
    out = set()
    for ln in f.read_text().splitlines()[1:]:
        if ln.strip():
            fam, pos = ln.split(",")
            out.add((f"{fam}.csv", int(pos)))
    return out


#: Fit-only targets (decided 2026-10-04): three blocks of calculated reference values that
#: ms-eCPA+ has been fitted to since Paper IV and that GasBrineBench v1.2 flags out of its
#: default view.  They enter the refit OBJECTIVE only (bench.core.refit.load_rows); they are
#: never scored, never in a table, never held out by a CV fold (they are not measurements).
#:   PitzerMayorga1973_TI_TVI       osmotic coefficients at 298.15 K (Pitzer-equation values)
#:   Schlaikjer2018_Fig3_digitized  osmotic coefficients at 373.15 K (model curves, digitized)
#:   Haas1976_USGS1421A_T1_4_9_18   NaCl vapor-pressure ratios (correlation values)
#: A row is fit-only if its source is listed AND every flag it carries is in FIT_ONLY_FLAGS.
FIT_ONLY_SOURCES = ("PitzerMayorga1973_TI_TVI", "Schlaikjer2018_Fig3_digitized",
                    "Haas1976_USGS1421A_T1_4_9_18")
FIT_ONLY_FLAGS = ("calculated-not-measured", "figure-digitized")


def fit_only(source: str, flags: str = "") -> bool:
    """True for a fit-only target row (see FIT_ONLY_SOURCES)."""
    if source not in FIT_ONLY_SOURCES:
        return False
    fl = [f.strip() for f in (flags or "").split(";") if f.strip()]
    return all(f in FIT_ONLY_FLAGS for f in fl)


def flagged_out(flags: str, excluded=EXCLUDED_FLAGS) -> bool:
    """True if a row's ``flags`` cell carries any default-excluded flag."""
    return bool(flags) and any(f.strip() in excluded for f in flags.split(";"))

# ions per formula unit, for salt <-> ion bookkeeping
SALT_STOICH = {
    "NaCl":   {"Na": 1, "Cl": 1},
    "KCl":    {"K": 1, "Cl": 1},
    "CaCl2":  {"Ca": 1, "Cl": 2},
    "MgCl2":  {"Mg": 1, "Cl": 2},
    "Na2SO4": {"Na": 2, "SO4": 1},
    "K2SO4":  {"K": 2, "SO4": 1},
    "MgSO4":  {"Mg": 1, "SO4": 1},
}


def mi_from_salt(salt: str, m_s: float):
    """6-ion molality vector for a single salt at molality m_s."""
    from .base import IONS
    st = SALT_STOICH[salt]
    return [st.get(ion, 0) * m_s for ion in IONS]


def molality_to_xc_saltfree(m_gas: float) -> float:
    """Salt-free-basis gas mole fraction (Part-1 CO2 convention)."""
    n_w = 1.0 / M_W
    return m_gas / (m_gas + n_w)


def xc_saltfree_to_molality(xc: float) -> float:
    n_w = 1.0 / M_W
    return xc * n_w / (1.0 - xc)
