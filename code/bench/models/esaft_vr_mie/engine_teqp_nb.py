"""teqp engine with the native association + electrolyte layers compiled by numba.

PROTOTYPE (2026-10-02): a drop-in subclass of :class:`.engine_teqp.TeqpEngine` that overrides
only ``_a_assoc``, ``_a_elec`` and ``_a_py`` (the ~90 % of the run time that is plain
Python).  Everything that depends only on (species, T) is computed once and cached:

* the Dufal association kernel I(rho*, T*) = sum_n c_n(T) rho*^n, with the temperature sum
  c_n(T) = sum_m a_nm T*^m folded into 11 coefficients per pair (water-water, water-CO2);
* the Barker-Henderson ion diameters, the Zuo-Furst permittivity and the Debye-Hueckel /
  Born prefactors.

The cache is cleared by :meth:`invalidate`, which the model calls whenever parameters change.
"""
import numpy as np

from .dufal_kernel import DUFAL_B
from .engine_teqp import TeqpEngine
from .engine import A2M
from .nb_kernels import a_assoc_nb, a_elec_nb
from .params import EC, EPS0, KB, WATER, GASES, IONS, eps_r_water


class NumbaTeqpEngine(TeqpEngine):
    def __init__(self, store):
        self._nb_cache = {}
        super().__init__(store)

    def invalidate(self):
        super().invalidate()
        self._nb_cache.clear()

    # ----------------------------------------------------------- context
    def _nb_ctx(self, species, T):
        key = (tuple(species), round(float(T), 10))
        c = self._nb_cache.get(key)
        if c is not None:
            return c
        sp = list(species)
        s = self.store
        iw = sp.index("h2o") if "h2o" in sp else -1
        ic = sp.index("co2") if "co2" in sp else -1
        sig = np.array([self._comp_params(n)[1] for n in sp]) * A2M
        sij3 = np.ascontiguousarray(((sig[:, None] + sig[None, :]) / 2.0) ** 3)
        k = np.arange(11)
        ca_ww = np.zeros(11)
        ca_wc = np.zeros(11)
        F_ww = K_ww = F_wc = K_wc = 0.0
        if iw >= 0:
            F_ww = float(np.expm1(WATER["eps_hb"] / T))
            K_ww = WATER["K_ab"] * 1e-30
            a_ww = np.tensordot(WATER["lambda_r"] ** np.arange(7), DUFAL_B, axes=(0, 0))
            ca_ww = a_ww @ ((T / WATER["eps"]) ** k)
            if ic >= 0:
                lr_wc = 3.0 + np.sqrt((WATER["lambda_r"] - 3.0) * (GASES["co2"]["lambda_r"] - 3.0))
                F_wc = float(np.expm1(s["epsHB_h2o_co2"] / T))
                K_wc = s["Kab_h2o_co2"] * 1e-30
                a_wc = np.tensordot(lr_wc ** np.arange(7), DUFAL_B, axes=(0, 0))
                ca_wc = a_wc @ ((T / self._eps_wc_K(T)) ** k)
        ions = [(i, n) for i, n in enumerate(sp) if n in IONS]
        ion_idx = np.array([i for i, _ in ions], dtype=np.int64)
        z = np.array([IONS[n]["z"] for _, n in ions], dtype=float)
        d_i = np.array([self._bh_ion(n, T) * A2M for _, n in ions], dtype=float)
        born_w = np.array([1.0 / (IONS[n]["d_born"] * A2M) for _, n in ions], dtype=float)
        kappa_pref = s_len = born_pref = 0.0
        if ions:
            epsr = eps_r_water(T)
            if epsr <= 1.0:
                raise ValueError(f"Zuo-Furst permittivity invalid at T={T} K")
            s_len = EC ** 2 / (4.0 * np.pi * EPS0 * epsr * KB * T)
            kappa_pref = EC ** 2 / (EPS0 * epsr * KB * T)
            born_pref = EC ** 2 / (4.0 * np.pi * EPS0 * KB * T) * (1.0 / epsr - 1.0)
        c = (iw, ic, sij3, F_ww, K_ww, np.ascontiguousarray(ca_ww), F_wc, K_wc,
             np.ascontiguousarray(ca_wc), ion_idx, z, d_i, born_w, kappa_pref, s_len, born_pref)
        self._nb_cache[key] = c
        return c

    # ------------------------------------------------- Helmholtz pieces
    def _a_assoc(self, species, x, rhoN, T):
        c = self._nb_ctx(species, T)
        a, nit = a_assoc_nb(np.asarray(x, dtype=float), float(rhoN), c[0], c[1], c[2], c[3], c[4],
                            c[5], c[6], c[7], c[8])
        self.n_assoc_inner += nit
        return a

    def _a_elec(self, species, x, rhoN, T):
        c = self._nb_ctx(species, T)
        return a_elec_nb(np.asarray(x, dtype=float), float(rhoN), c[9], c[10], c[11], c[12],
                         c[13], c[14], c[15])

    def _a_py(self, species, x, rhoN, T):
        x = np.asarray(x, dtype=float)
        c = self._nb_ctx(species, T)
        a, nit = a_assoc_nb(x, float(rhoN), c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8])
        self.n_assoc_inner += nit
        return a + a_elec_nb(x, float(rhoN), c[9], c[10], c[11], c[12], c[13], c[14], c[15])
