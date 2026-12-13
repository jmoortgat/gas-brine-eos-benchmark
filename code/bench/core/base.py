"""Common contract for all benchmark models.

FROZEN INTERFACE — model implementations code against this and must
not modify it. Conventions:

- Ion molality vector ``mi`` is always the 6-vector
  (Na+, Cl-, K+, Ca2+, Mg2+, SO4 2-) in mol per kg of water,
  matching the ms-eCPA convention. A model that does not carry a
  required ion raises :class:`Unsupported`.
- Gases are lowercase strings: "co2", "ch4", "h2", "n2", "o2",
  "c2h6", "c3h8".
- ``solubility`` returns the dissolved-gas molality in mol per kg of
  water. Basis conversions (salt-free mole fraction xc_W, etc.) live
  in :mod:`bench.core.conventions`, never inside models.
- Optional capabilities raise :class:`NotAvailable`; the scoring
  harness records them as absent (never as zero or NaN-as-data).
- ``published_params()`` returns the exact literature parameter set
  (the shipped default). ``set_params`` accepts a flat dict of the
  same keys; ``free_param_spec`` declares what the refit harness may
  vary, with physically motivated brackets and the published value
  as the start.
"""
from __future__ import annotations

import abc

IONS = ("Na", "Cl", "K", "Ca", "Mg", "SO4")
GASES = ("co2", "ch4", "h2", "n2", "o2", "c2h6", "c3h8")


class Unsupported(Exception):
    """System outside the model's parameterization (e.g. missing ion)."""


class NotAvailable(Exception):
    """Property not provided by this model."""


class FreeParam:
    """One refittable parameter: name, published value, bracket."""

    def __init__(self, name: str, published: float, lo: float, hi: float,
                 unit: str = "", note: str = ""):
        self.name = name
        self.published = published
        self.lo = lo
        self.hi = hi
        self.unit = unit
        self.note = note

    def __repr__(self):
        return (f"FreeParam({self.name}={self.published} "
                f"[{self.lo}, {self.hi}] {self.unit})")


class BrineGasModel(abc.ABC):
    """Base class for every benchmark model."""

    #: short registry key, e.g. "soreide_whitson"
    name: str = ""
    #: implementation language of the numeric engine ("python",
    #: "rust/feos", ...) — recorded for the timing caveat
    engine: str = "python"
    #: list of citation strings for the model + parameter provenance
    references: list = []

    # ---------------------------------------------------- parameters
    @abc.abstractmethod
    def published_params(self) -> dict:
        """Flat {name: value} of the literature parameter set."""

    @abc.abstractmethod
    def set_params(self, params: dict) -> None:
        """Adopt (a subset of) parameter values; keys as in
        :meth:`published_params`."""

    def free_param_spec(self) -> list:
        """FreeParam list for the refit harness. Default: nothing
        refittable."""
        return []

    def reset(self) -> None:
        """Restore the published parameter set."""
        self.set_params(self.published_params())

    # ---------------------------------------------------- properties
    @abc.abstractmethod
    def solubility(self, gas: str, T_K: float, P_bar: float,
                   mi) -> float:
        """Dissolved-gas molality [mol/kg water] at (T, P) in the
        brine defined by ``mi``."""

    def y_h2o(self, gas: str, T_K: float, P_bar: float, mi) -> float:
        """Water mole fraction in the gas-rich phase."""
        raise NotAvailable

    def rho_brine(self, T_K: float, P_bar: float, mi) -> float:
        """Gas-free brine density [kg/m3]."""
        raise NotAvailable

    def phi_osm(self, T_K: float, P_bar: float, mi) -> float:
        """Osmotic coefficient of the gas-free brine."""
        raise NotAvailable

    def psat_brine(self, T_K: float, mi) -> float:
        """Bubble/saturation pressure [bar] of the gas-free brine."""
        raise NotAvailable

    def dh_sol(self, gas: str, T_K: float, P_MPa: float, mi) -> float:
        """Enthalpy of gas dissolution [kJ/mol gas]."""
        raise NotAvailable
