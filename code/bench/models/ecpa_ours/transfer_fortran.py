"""Compiled transfer-gas and vapour-pressure routes for ms-eCPA
(registry name ``ecpa_paperII_f2``).

``ecpa_paperII_f`` puts the CO2/CH4 rows on the compiled library; this entrant also puts
the transfer gases (N2, H2, C2H6, C3H8) and the NaCl brine vapour pressure there.  Those
rows were 98 % of the cost of one objective evaluation on the Python kernel.

Transfer gases: ``ms_ecpa.transfer.evaluate_engine`` -- the one definition every model
uses (constants, CH4-slot re-binding from the model's CURRENT CH4-ion energies, published
solves, brine domain).  It runs on this entrant's compiled engine at the current
parameter vector, so it agrees with the Python route ``_transfer_eval`` (same module,
Python kernel) to ~1e-13.  A gas listed in TRANSFER_REFIT is evaluated with its refitted
kij / s (bench/models/transfer_switch.py).
"""
from __future__ import annotations

import numpy as np

from bench.core.base import Unsupported

from .fortran_backend import EcpaPaperIIFortranModel
from .transfer_gases import TRANSFER_GASES


class EcpaPaperIIFortranV2Model(EcpaPaperIIFortranModel):
    """ms-eCPA refit evaluator with compiled transfer-gas and psat rows."""

    name = "ecpa_paperII_f2"
    engine = "fortran (gas, transfer and NaCl psat rows) / python (other psat)"

    def _transfer_eval(self, gas, T_K, P_bar, mi):
        from ms_ecpa import transfer as TR
        try:
            return TR.evaluate_engine(self._engine(), gas, float(T_K), float(P_bar),
                                      np.asarray(mi, float), self._R, self._mw,
                                      **self._transfer_overrides(gas))
        except TR.Unsupported as exc:
            raise Unsupported(str(exc)) from None

    def solubility(self, gas, T_K, P_bar, mi):
        if gas in TRANSFER_GASES:
            return self._transfer_eval(gas, T_K, P_bar, self._mi6(mi))[0]
        return super().solubility(gas, T_K, P_bar, mi)

    def y_h2o(self, gas, T_K, P_bar, mi):
        if gas in TRANSFER_GASES:
            y = self._transfer_eval(gas, T_K, P_bar, self._mi6(mi))[1]
            if not np.isfinite(y) or y <= 0.0:
                raise RuntimeError(
                    f"eCPA {gas} transfer flash returned no gas-phase "
                    f"water fraction at T={T_K} K, P={P_bar} bar")
            return float(y)
        return super().y_h2o(gas, T_K, P_bar, mi)

    # ------------------------------------------------------------- psat
    def psat_brine(self, T_K, mi):
        """Compiled brine vapour pressure for any six-ion brine
        (ecpa_psat_brine_mi, the refit engine, so it sees the pushed
        parameters).  Matches the Python multi-salt route of Papers II/III
        to 1e-14 relative at a fraction of its cost; for water and NaCl it
        is bit-identical to the former NaCl-only call."""
        mi = self._mi6(mi)
        eng = self._engine()
        T = float(T_K)
        v = eng.psat_brine_mi(T, mi, float(self._psat_iapws_aux(T)))
        if not np.isfinite(v) or v <= 0:
            raise RuntimeError(f"psat_brine failed mi={mi.tolist()} T={T}")
        return float(v)          # ecpa_psat_brine_mi returns bar
