"""Gamma-phi correlation baselines (non-iterative literature models).

* :class:`DuanSun2006CO2` — Duan & Sun (2003) CO2-brine model with the
  Duan, Sun, Zhu & Chou (2006) non-iterative fugacity and multi-ion
  (Na, K, Ca, Mg, Cl, SO4) extension.
* :class:`DuanMao2006CH4` — Duan & Mao (2006) CH4-brine model
  (GCA 70:3369) with the same multi-ion extension (their eq. 15).
* :class:`SpycherPruess2010` — Spycher & Pruess (2003/2005/2010)
  CO2-H2O-NaCl mutual solubilities (TOUGH3 ECO2N V2.0).
"""
from .duan_sun_co2 import DuanSun2006CO2
from .duan_mao_ch4 import DuanMao2006CH4
from .spycher_pruess import SpycherPruess2010

__all__ = ["DuanSun2006CO2", "DuanMao2006CH4", "SpycherPruess2010"]
