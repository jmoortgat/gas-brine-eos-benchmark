"""e-PR-CPA with the residual Helmholtz energy compiled by numba (2026-10-02).

Identical model, parameters, flash and derivatives.  EPRCPA._F (cubic + association + MSA +
Born) is replaced by nb_kernels.F_nb for the model's default options; any other option
setting falls back to the Python _F, whose association loop is still the compiled ssi_nb.
Registry entry ``e_pr_cpa_nb`` (separate scoring cache).  Agreement with the Python model:
complex arithmetic throughout, so values agree to rounding (checked in tests/test_e_pr_cpa_nb.py).
"""
import numpy as np

from .model import (ASSOC_MAXITER, ASSOC_TOL, E_CHG, EPRCPA, EPS0, M_W, MSA_MAXITER,
                    MSA_RTOL, NAV, R, UF_RHO0, UF_T0)
from .nb_kernels import F_nb, ssi_nb


class EPRCPANumba(EPRCPA):
    def __init__(self):
        super().__init__()
        self._sp_cache = {}

    def set_params(self, params: dict) -> None:
        super().set_params(params)
        self._sp_cache = {}

    def _default_options(self):
        return (self.dielectric_mode == "full" and self.msa_uses == "D"
                and self.born_uses == "D" and self.simonin_basis == "x_ions"
                and self.x_ion_denominator == "total")

    def _arrays(self, species):
        # keyed on the CONTENTS: species objects are rebuilt per call and id() is reused
        key = tuple((s.name, s.a0, s.b, s.m, s.Tref, s.Z, s.sigma) for s in species)
        c = self._sp_cache.get(key)
        if c is None:
            names = [s.name for s in species]
            c = (np.array([s.a0 for s in species], float),
                 np.array([s.b for s in species], float),
                 np.array([s.m for s in species], float),
                 np.array([s.Tref for s in species], float),
                 np.array([s.Z for s in species], np.int64),
                 np.array([s.sigma for s in species], float),
                 names.index("H2O") if "H2O" in names else -1,
                 names.index("co2") if "co2" in names else -1)
            self._sp_cache[key] = c
        return c

    def _F(self, T, V, n, species, K):
        if not self._default_options():
            return super()._F(T, V, n, species, K)
        self._n_F += 1
        a0, b, m, Tref, Zc, sig, iw, ic = self._arrays(species)
        p = self._params
        beta_c = self._beta_cross(T) if ic >= 0 else 0.0
        nn = np.array(n, dtype=np.complex128)
        F, nsw, nit, status = F_nb(
            float(T), complex(V), nn, a0, b, m, Tref, Zc, sig,
            np.ascontiguousarray(K, dtype=float), iw, ic,
            float(p["H2O.eps_assoc"]), float(p["H2O.beta_assoc"]), float(beta_c),
            bool(self.delta_minus_one), float(p["alpha_simonin"]), float(self.x_ion_scale),
            R, NAV, E_CHG, EPS0, M_W, UF_T0, UF_RHO0,
            ASSOC_MAXITER, ASSOC_TOL, MSA_MAXITER, MSA_RTOL)
        self._n_assoc_inner += nsw
        self._n_msa_inner += nit
        if status == 1:
            raise RuntimeError(f"e-PR-CPA association site fractions did not converge at "
                               f"T={T} K ({ASSOC_MAXITER} sweeps)")
        if status == 2:
            raise RuntimeError(f"e-PR-CPA MSA screening length did not converge at "
                               f"T={T} K ({MSA_MAXITER} iterations)")
        if not (np.iscomplexobj(V) or any(np.iscomplexobj(x) for x in n)):
            return F.real
        return F

    def _assoc_ssi(self, T, cw, cc, d_ww, d_wc):
        args = (cw, cc, d_ww, d_wc)
        if any(np.iscomplexobj(a) for a in args):
            args = tuple(complex(a) for a in args)
            conv = complex
        else:
            args = tuple(float(a) for a in args)
            conv = float
        Xa, Xd, Xc, n, err, ok = ssi_nb(*args, ASSOC_MAXITER, ASSOC_TOL)
        if not ok:
            raise RuntimeError(
                f"e-PR-CPA association site fractions did not "
                f"converge at T={T} K ({ASSOC_MAXITER} sweeps, "
                f"residual {abs(err):.3e} > {ASSOC_TOL:g})")
        return conv(Xa), conv(Xd), conv(Xc), n
