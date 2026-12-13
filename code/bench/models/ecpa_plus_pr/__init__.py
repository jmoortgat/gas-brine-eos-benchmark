"""ms-eCPA+(PR) (Peng-Robinson variant of ms-eCPA+ V2) as a benchmark
entrant.

Registry names: ``ecpa_plus_pr`` (Python PR-fork gas flashes; the scoring
and re-scoring entrant) and ``ecpa_plus_pr_f`` (compiled libecpa_plus_pr
gas flashes; the refit evaluator).  Both carry the beta(T) >= 0
constraint of the V2 betapos entrants.  See adapter.py.
"""
from .adapter import (EcpaPlusPRModel, EcpaPlusPRFortranModel,
                      EcpaPlusPRVleModel)

__all__ = ["EcpaPlusPRModel", "EcpaPlusPRFortranModel", "EcpaPlusPRVleModel"]
