"""ms-eCPA+ V2 (Paper IV final model) as a benchmark entrant.

Registry names: ``ecpa_plus_v2`` (Python gas flashes; the scoring and
re-scoring entrant), ``ecpa_plus_v2_f`` (Fortran gas flashes; the refit
evaluator) and ``ecpa_plus_v2_vle`` (bare-flash timing variant for the
cost sweep only).  See adapter.py.
"""
from .adapter import (EcpaPlusV2Model, EcpaPlusV2FortranModel,
                      EcpaPlusV2VleModel)

__all__ = ["EcpaPlusV2Model", "EcpaPlusV2FortranModel",
           "EcpaPlusV2VleModel"]
