"""Soreide-Whitson PR EoS gas-brine model (three kij variants).

* :class:`SoreideWhitsonOriginal` -- original 1992 correlations
  (CO2, CH4, N2; NaCl through the brine alpha + aqueous kij).
* :class:`SoreideWhitsonMSW` -- Chabab et al. 2019 m-SW (CO2 only).
* :class:`SoreideWhitsonLiu2022` -- Liu et al. 2022 improved aqueous
  kij, Table 2 coefficients as printed (CO2 only).
* :class:`SoreideWhitsonLiu2022AsComputed` -- same functional form
  with the reverse-engineered coefficients that actually reproduce
  the Liu et al. appendix (see model.py docstring for the defect).
"""
from .model import (SoreideWhitson, SoreideWhitsonOriginal,
                    SoreideWhitsonMSW, SoreideWhitsonLiu2022,
                    SoreideWhitsonLiu2022AsComputed,
                    LIU2022_COEFS_PUBLISHED, LIU2022_COEFS_AS_COMPUTED)

__all__ = [
    "SoreideWhitson", "SoreideWhitsonOriginal", "SoreideWhitsonMSW",
    "SoreideWhitsonLiu2022", "SoreideWhitsonLiu2022AsComputed",
    "LIU2022_COEFS_PUBLISHED", "LIU2022_COEFS_AS_COMPUTED",
]
