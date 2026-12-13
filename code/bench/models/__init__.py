"""Model registry for the EoS benchmark.

``REGISTRY`` maps every benchmark entry name to a **zero-argument
factory** returning a fresh :class:`bench.core.base.BrineGasModel`.

Design decisions (Phase C, scoring agent):

- **Lazy imports.** Each factory imports its model package only when
  called, so ``import bench.models`` always succeeds even when a
  model's dependencies are absent in the current interpreter
  (``epcsaft`` and ``esaft_vr_mie`` need the SAFT interpreter,
  requirements-saft.txt; the ``ecpa_*`` entrants need the ms-eCPA kernel,
  bench/models/ms_ecpa_kernel.py). A factory that cannot construct raises
  :class:`ModelUnavailable` (via :func:`get_model`) with the
  underlying reason and a per-model hint.
- **Composite 'duan' entry.** The correlations package ships two
  independent single-gas models (Duan-Sun 2003/2006 for CO2,
  Duan-Mao 2006 for CH4). The benchmark wants them as ONE baseline
  named ``duan``; :class:`DuanComposite` dispatches on the ``gas``
  argument. The composite lives *here*, in the registry module, so
  the Phase-B rule "no model package imports another model package"
  stays intact. Parameters of the two sub-models are exposed with
  ``co2:`` / ``ch4:`` key prefixes so the refit harness can address
  either side through the single entry.
- **Four Soreide-Whitson entries** map to the four variant subclasses
  (original / m-SW / Liu-2022-as-printed / Liu-2022-as-computed);
  they are separate benchmark entries because the published-vs-
  reoptimized axis treats each printed parameter set as a model.
- Registry keys are the benchmark entry names used by the scoring
  cache and the results files; they are intentionally short and
  differ from the models' own ``name`` attributes where the entry is
  a variant (e.g. ``sw_msw`` -> class name ``soreide_whitson_msw``).

Usage::

    from bench.models import get_model, REGISTRY
    model = get_model("sw_msw")          # fresh instance
    sorted(REGISTRY)                     # all benchmark entries
"""
from __future__ import annotations

from ..core.base import BrineGasModel, Unsupported


class ModelUnavailable(RuntimeError):
    """A registered model could not be constructed in this
    interpreter (missing dependency, missing tree, engine error)."""


# ------------------------------------------------------------------ duan
class DuanComposite(BrineGasModel):
    """One benchmark entry wrapping Duan-Sun 2006 (co2) and Duan-Mao
    2006 (ch4).

    - ``solubility`` / ``y_h2o`` dispatch on ``gas``; other gases
      raise :class:`Unsupported` (the correlations exist only for
      CO2 and CH4).
    - Brine-only capabilities (rho, phi_osm, psat_brine) and dh_sol
      are not provided by either correlation -> inherited
      :class:`NotAvailable` defaults from the base class.
    - Parameter keys are prefixed ``co2:<key>`` / ``ch4:<key>`` (flat
      dict, per the frozen contract); ``set_params`` accepts any
      subset and routes by prefix.
    - ``stress`` is a FORWARDING property: the scoring harness sets the
      flag on the entrant it constructed (this composite), but the
      POLICY validity guards live in the two sub-models, so the
      attribute has to travel down or ``--stress`` would silently do
      nothing for this entrant. Each correlation carries its own
      authors' salinity ceiling (Duan & Sun 4.3 mol/kg, Duan & Mao
      6 mol/kg).
    """

    name = "duan"
    engine = "python"
    #: cost-sweep instrumentation: mirrors the dispatched sub-model's
    #: last_stats after every solubility() call (see solubility below).
    last_stats = None

    def __init__(self, co2_model, ch4_model):
        self._co2 = co2_model
        self._ch4 = ch4_model
        self._stress = False
        self.references = list(co2_model.references) + list(ch4_model.references)

    # ------------------------------------------------- stress plumbing
    @property
    def stress(self) -> bool:
        return self._stress

    @stress.setter
    def stress(self, value) -> None:
        self._stress = bool(value)
        self._co2.stress = bool(value)
        self._ch4.stress = bool(value)

    # ------------------------------------------------------ dispatch
    def _sub(self, gas: str):
        if gas == "co2":
            return self._co2
        if gas == "ch4":
            return self._ch4
        raise Unsupported(
            f"duan composite covers co2 (Duan-Sun 2006) and ch4 "
            f"(Duan-Mao 2006) only, not {gas!r}")

    # ---------------------------------------------------- parameters
    def published_params(self) -> dict:
        out = {}
        for prefix, sub in (("co2", self._co2), ("ch4", self._ch4)):
            for k, v in sub.published_params().items():
                out[f"{prefix}:{k}"] = v
        return out

    def set_params(self, params: dict) -> None:
        split = {"co2": {}, "ch4": {}}
        for key, val in params.items():
            prefix, _, rest = key.partition(":")
            if prefix not in split or not rest:
                raise KeyError(
                    f"duan composite parameter keys must be "
                    f"'co2:<key>' or 'ch4:<key>', got {key!r}")
            split[prefix][rest] = val
        if split["co2"]:
            self._co2.set_params(split["co2"])
        if split["ch4"]:
            self._ch4.set_params(split["ch4"])

    def free_param_spec(self) -> list:
        from ..core.base import FreeParam
        out = []
        for prefix, sub in (("co2", self._co2), ("ch4", self._ch4)):
            for fp in sub.free_param_spec():
                out.append(FreeParam(f"{prefix}:{fp.name}", fp.published,
                                     fp.lo, fp.hi, fp.unit, fp.note))
        return out

    # ---------------------------------------------------- properties
    def solubility(self, gas, T_K, P_bar, mi):
        sub = self._sub(gas)
        out = sub.solubility(gas, T_K, P_bar, mi)
        # cost instrumentation (bench/run_cost_sweep.py): surface the
        # dispatched sub-model's counters on the composite entry.
        self.last_stats = getattr(sub, "last_stats", None)
        return out

    def y_h2o(self, gas, T_K, P_bar, mi):
        return self._sub(gas).y_h2o(gas, T_K, P_bar, mi)


# ------------------------------------------------------------- factories
# Each factory imports lazily; keep them dumb (all error wrapping is in
# get_model so direct REGISTRY[...]() calls surface the raw traceback).

def _sw_original():
    from .soreide_whitson import SoreideWhitsonOriginal
    return SoreideWhitsonOriginal()


def _sw_msw():
    from .soreide_whitson import SoreideWhitsonMSW
    return SoreideWhitsonMSW()


def _sw_liu2022():
    from .soreide_whitson import SoreideWhitsonLiu2022
    return SoreideWhitsonLiu2022()


def _sw_liu2022_ascomputed():
    from .soreide_whitson import SoreideWhitsonLiu2022AsComputed
    return SoreideWhitsonLiu2022AsComputed()


def _duan():
    from .correlations import DuanSun2006CO2, DuanMao2006CH4
    return DuanComposite(DuanSun2006CO2(), DuanMao2006CH4())


def _spycher_pruess():
    from .correlations import SpycherPruess2010
    return SpycherPruess2010()


def _e_pr_cpa():
    from .e_pr_cpa import EPRCPA
    return EPRCPA()


def _e_pr_cpa_nb():
    # e-PR-CPA with the association iteration compiled by numba (identical algorithm);
    # separate registry entry so its scoring cache never mixes with the reference
    from .e_pr_cpa.model_nb import EPRCPANumba
    return EPRCPANumba()


def _esaft_vr_mie():
    from .esaft_vr_mie import ESaftVRMie
    return ESaftVRMie()


def _esaft_vr_mie_teqp():
    # same model/parameters, teqp C++ monomer/chain backend with
    # analytic derivatives (~5-6x faster; ~1e-5..1e-4 relative vs the
    # sgtpy backend — see esaft_vr_mie.engine_teqp).  Separate registry
    # entry so its scoring cache never mixes with the sgtpy numbers.
    from .esaft_vr_mie import ESaftVRMie
    return ESaftVRMie(engine="teqp")


def _esaft_vr_mie_teqp_nb():
    # the teqp backend with the association/electrolyte layers compiled by numba
    # (esaft_vr_mie.engine_teqp_nb): used for the cross-validated refits of 2026-10-02,
    # ~16x faster per row.  Separate entry so its scoring cache never mixes with "teqp".
    from .esaft_vr_mie import ESaftVRMie
    return ESaftVRMie(engine="teqp_nb")


def _epcsaft():
    from .epcsaft import EpcSaftHeld
    return EpcSaftHeld()


def _ecpa_ours():
    from .ecpa_ours import EcpaOursModel
    return EcpaOursModel()


def _ecpa_paperII():
    from .ecpa_ours.adapter import EcpaPaperIIModel
    return EcpaPaperIIModel()


def _ecpa_paperII_p4():
    # ms-eCPA with its Papers II/III parameters made adjustable: the
    # entrant the round-1/round-2 ms-eCPA checkpoints are re-scored
    # through (published-parameter scoring stays on ecpa_paperII).
    from .ecpa_ours.adapter import EcpaPaperIIRefitModel
    return EcpaPaperIIRefitModel()


def _ecpa_paperII_f():
    # Fortran-engine evaluator for the ms-eCPA refits (twin of
    # ecpa_ours_f; loads params/paperII_III.par).
    from .ecpa_ours.fortran_backend import EcpaPaperIIFortranModel
    return EcpaPaperIIFortranModel()


def _ecpa_paperII_f2():
    # ecpa_paperII_f plus the compiled transfer-gas and NaCl-psat routes
    # (same numbers as the Python routes to ~1e-13; see transfer_fortran).
    from .ecpa_ours.transfer_fortran import EcpaPaperIIFortranV2Model
    return EcpaPaperIIFortranV2Model()


def _ecpa_ours_vle():
    # cost-sweep-only route-parity variant (bare VLE, no TPD stage);
    # never use for accuracy scorecards — see the class docstring.
    from .ecpa_ours.adapter import EcpaOursVleModel
    return EcpaOursVleModel()


def _ecpa_ours_f():
    # Fortran-engine hybrid: gas rows (solubility, y_h2o) through the
    # verified ms-eCPA Fortran port, colligative rows on the Python
    # oracle route — the round-2 refit evaluator (see
    # ecpa_ours.fortran_backend).
    from .ecpa_ours.fortran_backend import EcpaOursFortranModel
    return EcpaOursFortranModel()


def _ecpa_plus_v2():
    # ms-eCPA+ V2 (final Paper IV model), gas flashes on the Python
    # kernel: the scoring / re-scoring entrant.
    from .ecpa_plus_v2 import EcpaPlusV2Model
    return EcpaPlusV2Model()


def _ecpa_plus_v2_f():
    # ms-eCPA+ V2 with the gas flashes on the compiled engine: the refit
    # evaluator (twin of ecpa_ours_f).
    from .ecpa_plus_v2 import EcpaPlusV2FortranModel
    return EcpaPlusV2FortranModel()


def _ecpa_plus_v2_vle():
    # cost-sweep-only bare-flash variant of ecpa_plus_v2
    from .ecpa_plus_v2 import EcpaPlusV2VleModel
    return EcpaPlusV2VleModel()


def _ecpa_plus_v2_betapos():
    from .ecpa_plus_v2.adapter import EcpaPlusV2BetaPosModel
    return EcpaPlusV2BetaPosModel()


def _ecpa_plus_v2_betapos_f():
    from .ecpa_plus_v2.adapter import EcpaPlusV2BetaPosFortranModel
    return EcpaPlusV2BetaPosFortranModel()


def _ecpa_plus_v2_born_f():
    # ms-eCPA+ with the divalent-brine extension (Born(T) radius + Peneloux law, Ca/Mg)
    from .ecpa_plus_v2.adapter import EcpaPlusV2BornFortranModel
    return EcpaPlusV2BornFortranModel()


def _ecpa_plus_pr_born_f():
    # ms-eCPA+(PR) with the divalent-brine extension
    from .ecpa_plus_pr.adapter import EcpaPlusPRBornFortranModel
    return EcpaPlusPRBornFortranModel()


def _ecpa_plus_v2_noborn_f():
    from .ecpa_plus_v2.adapter import EcpaPlusV2NoBornFortranModel
    return EcpaPlusV2NoBornFortranModel()


def _ecpa_plus_v2_born_sym_f():
    from .ecpa_plus_v2.adapter import EcpaPlusV2BornSymFortranModel
    return EcpaPlusV2BornSymFortranModel()


def _ecpa_plus_pr_noborn_f():
    from .ecpa_plus_pr.adapter import EcpaPlusPRNoBornFortranModel
    return EcpaPlusPRNoBornFortranModel()


def _ecpa_plus_pr():
    # ms-eCPA+(PR): V2 with the Peng-Robinson cubic, Python PR-fork gas
    # flashes (scoring / re-scoring entrant); beta(T) >= 0 as betapos.
    from .ecpa_plus_pr import EcpaPlusPRModel
    return EcpaPlusPRModel()


def _ecpa_plus_pr_f():
    # ms-eCPA+(PR), gas flashes on libecpa_plus_pr: the refit evaluator.
    from .ecpa_plus_pr import EcpaPlusPRFortranModel
    return EcpaPlusPRFortranModel()


def _ecpa_plus_pr_vle():
    # cost-sweep-only bare-flash variant of ecpa_plus_pr
    from .ecpa_plus_pr import EcpaPlusPRVleModel
    return EcpaPlusPRVleModel()


REGISTRY = {
    "sw_original": _sw_original,
    "sw_msw": _sw_msw,
    "sw_liu2022": _sw_liu2022,
    "sw_liu2022_ascomputed": _sw_liu2022_ascomputed,
    "duan": _duan,
    "spycher_pruess": _spycher_pruess,
    "e_pr_cpa": _e_pr_cpa,
    "e_pr_cpa_nb": _e_pr_cpa_nb,
    "esaft_vr_mie": _esaft_vr_mie,
    "esaft_vr_mie_teqp": _esaft_vr_mie_teqp,
    "esaft_vr_mie_teqp_nb": _esaft_vr_mie_teqp_nb,
    "epcsaft": _epcsaft,
    "ecpa_ours": _ecpa_ours,
    "ecpa_paperII": _ecpa_paperII,
    "ecpa_ours_vle": _ecpa_ours_vle,
    "ecpa_ours_f": _ecpa_ours_f,
    "ecpa_paperII_p4": _ecpa_paperII_p4,
    "ecpa_paperII_f": _ecpa_paperII_f,
    "ecpa_paperII_f2": _ecpa_paperII_f2,
    "ecpa_plus_v2": _ecpa_plus_v2,
    "ecpa_plus_v2_f": _ecpa_plus_v2_f,
    "ecpa_plus_v2_vle": _ecpa_plus_v2_vle,
    "ecpa_plus_v2_betapos": _ecpa_plus_v2_betapos,
    "ecpa_plus_v2_betapos_f": _ecpa_plus_v2_betapos_f,
    "ecpa_plus_v2_born_f": _ecpa_plus_v2_born_f,
    "ecpa_plus_pr": _ecpa_plus_pr,
    "ecpa_plus_pr_f": _ecpa_plus_pr_f,
    "ecpa_plus_pr_born_f": _ecpa_plus_pr_born_f,
    "ecpa_plus_v2_noborn_f": _ecpa_plus_v2_noborn_f,
    "ecpa_plus_v2_born_sym_f": _ecpa_plus_v2_born_sym_f,
    "ecpa_plus_pr_noborn_f": _ecpa_plus_pr_noborn_f,
    "ecpa_plus_pr_vle": _ecpa_plus_pr_vle,
}

# hints appended to ModelUnavailable messages
_KH = "needs the ms-eCPA kernel at the pinned commit (bench/models/ms_ecpa_kernel.py)"
_DEP_HINTS = {
    "esaft_vr_mie": "needs the SAFT interpreter, requirements-saft.txt (sgtpy, numpy, scipy)",
    "esaft_vr_mie_teqp": "needs the SAFT interpreter, requirements-saft.txt (teqp, sgtpy)",
    "esaft_vr_mie_teqp_nb": "needs the SAFT interpreter, requirements-saft.txt (teqp, numba)",
    "epcsaft": "needs the SAFT interpreter, requirements-saft.txt (zmeri pcsaft build)",
    "ecpa_ours": "historical Paper IV entrant: its harness is not public",
    "ecpa_ours_vle": "historical Paper IV entrant: its harness is not public",
    "ecpa_ours_f": "historical Paper IV entrant: its harness is not public",
    "ecpa_paperII": _KH,
    "ecpa_paperII_p4": _KH,
    "ecpa_paperII_f": _KH + " and its built libecpa (make -C multisalt/fortran)",
    "ecpa_paperII_f2": _KH + " and its built libecpa (make -C multisalt/fortran)",
    "ecpa_plus_v2": _KH + " and its built libecpa_plus (multisalt/ms_ecpa_plus/fortran/build.sh)",
    "ecpa_plus_v2_f": "as ecpa_plus_v2",
    "ecpa_plus_v2_vle": "as ecpa_plus_v2",
    "ecpa_plus_v2_born_f": "as ecpa_plus_v2",
    "ecpa_plus_pr": (_KH + " and its built libecpa_plus_pr "
                     "(PLUS=1 multisalt/ms_ecpa_plus/pr/fortran/build.sh)"),
    "ecpa_plus_pr_f": "as ecpa_plus_pr",
    "ecpa_plus_pr_vle": "as ecpa_plus_pr",
    "ecpa_plus_pr_born_f": "as ecpa_plus_pr",
}


def get_model(name: str) -> BrineGasModel:
    """Construct a fresh model instance for a registry entry.

    Raises ``KeyError`` for an unknown name and
    :class:`ModelUnavailable` (chained to the original exception) when
    the factory cannot construct in this interpreter.
    """
    if name not in REGISTRY:
        raise KeyError(
            f"unknown model {name!r}; registered: {sorted(REGISTRY)}")
    try:
        return REGISTRY[name]()
    except Exception as exc:
        hint = _DEP_HINTS.get(name, "")
        raise ModelUnavailable(
            f"model {name!r} could not be constructed: {exc!r}"
            + (f" [{hint}]" if hint else "")) from exc


__all__ = ["REGISTRY", "get_model", "ModelUnavailable", "DuanComposite"]
