"""Benchmark adapter for our multi-salt eCPA (ms-eCPA, ``ecpa_ms``).

Exposes :class:`EcpaOursModel`, the Paper-IV 56-parameter optimum
(phase-4 co-fit, variant ``allst_a``) behind the frozen
:class:`bench.core.base.BrineGasModel` interface.
"""
from .adapter import EcpaOursModel

__all__ = ["EcpaOursModel"]
