"""Spycher-Pruess (2003/2005/2010) CO2-H2O-NaCl mutual-solubility model.

Model
-----
The fugacity-activity (gamma-phi) model used by TOUGH2/TOUGH3 (ECO2N
V2.0), ECLIPSE CO2STORE, PFLOTRAN and OPM for CO2 storage.  Water and
CO2 partition between an aqueous phase and a compressed-gas phase:

    y_H2O = A (1 - x_CO2 - x_salt),      x_CO2 = B' (1 - y_H2O)

    A  = K0_H2O gamma_H2O / (phi_H2O P) exp((P - Pref) V_H2O / RT)
    B  = phi_CO2 P / (55.508 gamma_CO2 K0_CO2) exp(-(P - Pref) V_CO2 / RT)
    B' = B / gamma'_x(salt)

with phi from a tuned Redlich-Kwong equation of state, K0 the 1-bar
equilibrium constants (log K polynomials in t [deg C]) and gamma'_x the
salting-out coefficient on the mole-fraction scale.  Spycher & Pruess (2010), Sec. 2:

* T < 99 C: the low-temperature parameters (Table 1, unchanged from
  Spycher et al. 2003): water-free RK gas (y_H2O = 0 in the mixing
  rules, a_CO2-H2O entered directly), unit gamma_H2O and gamma_CO2,
  Pref = 1 bar, constant partial molar volumes, K0_CO2 for liquid CO2
  when T < 31 C and V < 94 cm3/mol (Spycher et al. 2003, Sec. 4.1);
  closed form, eq. (16) / (B-7).
* T > 109 C: the high-temperature parameters: RK mixing rules of
  Panagiotopoulos & Reid (eqs. A-3 to A-6, asymmetric K_ij), Margules
  activity coefficients (eqs. 12-15), Pref = water saturation
  pressure, T-dependent partial molar volumes (eq. 7); solved by
  back-substitution from y_H2O = Psat/P, x_CO2 = 0.009 (Sec. 2.2).
* 99-109 C: fugacity coefficients and K0 of both parameter sets
  blended linearly in T (Sec. 2.2), solved as the high-T branch.
  (ECO2N V2.0 instead interpolates the results with a cubic; Pan et
  al. 2015, Sec. 2.1.)

Salt (all temperatures): eqs. (17)-(18) and Appendix B,

    B' = B / gamma'_CO2,
    gamma'_CO2 = (1 + sum m_i / 55.508)
                 exp{2 lambda (mNa + mK + 2 mCa + 2 mMg)
                     + xi mCl (mNa + mK + mCa + mMg) - 0.07 mSO4},
    lambda, xi = a T + b / T + c / T^2           (eq. 19, Table 1)

y_H2O from eq. (B-7) with nu m_salt = sum m_i (total ion molality of
the fully dissociated salts), x_CO2 = B' (1 - y_H2O), and m_CO2 from
eq. (B-6).

Fugacity coefficients above 99 C: eq. (A-8) with the composition-
dependent k of eq. (A-6) held constant in the derivative (see _high).
Of the three readings of A-8 found in open codes -- this one (OPM),
the exact derivative of the mixing rule, and MOOSE's (a second,
non-A-6 k_ij and aqueous mole fractions) -- only this one reproduces
the authors' Figs. 6-7.

Parameter provenance
--------------------
The papers are Spycher, Pruess & Ennis-King (2003) GCA 67:3015-3031
(Tables 1-2), Spycher & Pruess (2005) GCA 69:3309-3320, and Spycher &
Pruess (2010) Transp. Porous Media 82:173-196.  Every coefficient was
checked against Table 1 of the 2010 paper (and the 2003 paper's Table 2
for the liquid-CO2 K0), and agrees digit for digit with OPM opm-common
``Brine_CO2.hpp`` (activity model 2), GEOS
``CO2SolubilitySpycherPruess.cpp`` (low-T) and MOOSE
``PorousFlowBrineCO2.C``.  Those codes take the CO2 molar volume from a
Span-Wagner density table; this module solves the RK cubic for the
stable root (Spycher et al. 2003, App. B), as the papers do.

Validity (the authors' stated range, enforced): 12-300 C (285.15-
573.15 K), 1-600 bar, "chloride brines ... salinities 0-6 m NaCl"
(2010 abstract); eq. (18) is the multi-ion Duan-Sun form and Fig. 4
compares CaCl2 to 3.9 m; the CaCl2 data they fitted reach 6 m (Table
3: Malinin & Savelyeva 1972, 0.44-6 m).  Sulfate-bearing brines are
declined (STRUCTURAL: outside "chloride brines"; eq. 18 carries only
Duan-Sun's -0.07 mSO4 term).  Enforced here as total chloride-salt
molality mNa + mK + mCa + mMg <= 6 mol/kg (= 6 m NaCl, 6 m CaCl2), a
POLICY guard that ``--stress`` releases.  The
authors add that at 300 C above about 500 bar "the model reliability
should be questioned as full miscibility is approached" (Sec. 2.4).  
"""
from __future__ import annotations

import math

from bench.core.base import BrineGasModel, FreeParam, Unsupported

_R = 83.1447            # bar cm3 / (mol K)
_NW = 55.508            # mol water per kg water (the papers' value)
_T_LOW = 372.15         # 99 C: top of the low-T branch
_T_HIGH = 382.15        # 109 C: bottom of the high-T branch


# ------------------------------------------------------- published values
#: log10 K0 polynomials in t [C]
_LOGK_H2O_LO = (-2.209, 3.097e-2, -1.098e-4, 2.048e-7)
_LOGK_CO2G_LO = (1.189, 1.304e-2, -5.446e-5)
_LOGK_CO2L_LO = (1.169, 1.368e-2, -5.380e-5)      # liquid CO2, T < 31 C
_LOGK_H2O_HI = (-2.1077, 2.8127e-2, -8.4298e-5, 1.4969e-7, -1.1812e-10)
_LOGK_CO2_HI = (1.668, 3.992e-3, -1.156e-5, 1.593e-9)
#: salting out, Spycher & Pruess (2010) Table 1: c1 T + c2/T + c3/T^2
_LAMBDA = (2.217e-4, 1.074, 2648.0)
_XI = (1.3e-5, -20.12, 5259.0)
#: total salt molality ceiling (one chloride formula unit per cation):
#: the authors' 6 m NaCl, and the 6 m CaCl2 of their fitted data
MAX_SALT_MOLALITY = 6.0


def _poly(c, t):
    s = 0.0
    for ck in reversed(c):
        s = s * t + ck
    return s


def _rk_roots(T, P, a, b):
    """Real roots of the RK cubic for V [cm3/mol]:
    V^3 - (RT/P) V^2 - (RT b/P - a/(P sqrt T) + b^2) V - a b/(P sqrt T) = 0."""
    c2 = -_R * T / P
    c1 = -(_R * T * b / P - a / (P * math.sqrt(T)) + b * b)
    c0 = -a * b / (P * math.sqrt(T))
    # depressed cubic (Cardano / trigonometric)
    p = c1 - c2 * c2 / 3.0
    q = 2.0 * c2 ** 3 / 27.0 - c2 * c1 / 3.0 + c0
    disc = (q / 2.0) ** 2 + (p / 3.0) ** 3
    shift = -c2 / 3.0
    if disc > 0.0:
        sq = math.sqrt(disc)
        u = math.copysign(abs(-q / 2.0 + sq) ** (1.0 / 3.0), -q / 2.0 + sq)
        v = math.copysign(abs(-q / 2.0 - sq) ** (1.0 / 3.0), -q / 2.0 - sq)
        roots = [u + v + shift]
    else:
        r = math.sqrt(-p / 3.0)
        arg = max(-1.0, min(1.0, 3.0 * q / (2.0 * p * r)))
        phi = math.acos(arg) / 3.0
        roots = [2.0 * r * math.cos(phi - 2.0 * math.pi * k / 3.0) + shift
                 for k in range(3)]
    return sorted(x for x in roots if x > b)


def _rk_volume(T, P, a, b):
    """Stable RK root.  With three real roots the gas and liquid roots
    are compared by the criterion of Spycher et al. (2003), Appendix:
    w1 = P (Vg - Vl), w2 = RT ln((Vg - b)/(Vl - b))
         + a/(sqrt(T) b) ln((Vg + b) Vl / ((Vl + b) Vg));
    the gas root is taken when w2 - w1 >= 0."""
    roots = _rk_roots(T, P, a, b)
    if not roots:
        raise Unsupported(f"RK cubic has no root above b at T={T}, P={P}")
    if len(roots) == 1:
        return roots[0]
    vl, vg = roots[0], roots[-1]
    w1 = P * (vg - vl)
    w2 = (_R * T * math.log((vg - b) / (vl - b))
          + a / (math.sqrt(T) * b)
          * math.log((vg + b) * vl / ((vl + b) * vg)))
    return vg if w2 - w1 >= 0.0 else vl


class SpycherPruess2010(BrineGasModel):
    """Spycher-Pruess CO2-H2O-NaCl mutual solubilities (ECO2N V2.0)."""

    name = "spycher_pruess_2010"
    engine = "python"
    references = [
        "Spycher, N., Pruess, K., Ennis-King, J. (2003). GCA 67, 3015-3031.",
        "Spycher, N., Pruess, K. (2005). GCA 69, 3309-3320.",
        "Spycher, N., Pruess, K. (2010). Transp. Porous Media 82, 173-196.",
        "Coefficients cross-checked against OPM Brine_CO2.hpp and GEOS "
        "CO2SolubilitySpycherPruess.cpp.",
    ]

    last_stats = None
    stress = False

    _GROUPS = {
        "lam": _LAMBDA, "xi": _XI,
        "kco2lo": _LOGK_CO2G_LO, "kco2llo": _LOGK_CO2L_LO,
        "kh2olo": _LOGK_H2O_LO,
        "kco2hi": _LOGK_CO2_HI, "kh2ohi": _LOGK_H2O_HI,
    }

    def __init__(self):
        self._p = {g: list(v) for g, v in self._GROUPS.items()}

    # ---------------------------------------------------- parameters
    def published_params(self) -> dict:
        return {f"{g}_c{i+1}": v for g, c in self._GROUPS.items()
                for i, v in enumerate(c)}

    def set_params(self, params: dict) -> None:
        for k, v in params.items():
            g, _, idx = k.partition("_c")
            if g not in self._p or not idx.isdigit() \
                    or not 1 <= int(idx) <= len(self._p[g]):
                raise KeyError(f"{self.name}: unknown parameter {k!r}")
            self._p[g][int(idx) - 1] = float(v)

    def free_param_spec(self) -> list:
        # Refittable: the six salting-out coefficients of eq. (19) (the
        # model's brine axis).  The pure-water part -- the RK
        # gas and the 1-bar equilibrium constants -- stays at its
        # published values, as the pure-water anchor mu_l0/RT of the
        # Duan correlation does.  Brackets: published value +/- 2 |published|, as for the Duan entry.
        spec = []
        for g in ("lam", "xi"):
            for i, v in enumerate(self._GROUPS[g]):
                w = 2.0 * abs(v)
                spec.append(FreeParam(f"{g}_c{i+1}", v, v - w, v + w,
                                      note=f"{g} salting-out coefficient"))
        return spec

    # ---------------------------------------------------- guards
    def _check(self, gas, T_K, P_bar, mi):
        if gas != "co2":
            raise Unsupported(f"{self.name} is a CO2-only model")
        if not (285.15 <= T_K <= 573.15):
            raise Unsupported(
                f"{self.name}: T={T_K} K outside 285.15-573.15 K validity")
        if not (0.0 < P_bar <= 600.0):
            raise Unsupported(
                f"{self.name}: P={P_bar} bar outside 0-600 bar validity")
        if any(float(m) < 0.0 for m in mi):
            raise Unsupported(f"{self.name}: negative molality in {list(mi)!r}")
        mi = tuple(float(v) for v in mi)
        if mi[5] > 0.0:
            raise Unsupported(f"{self.name} is a model for chloride brines "
                              f"(Spycher & Pruess 2010, abstract); sulfate declined")
        msalt = mi[0] + mi[2] + mi[3] + mi[4]
        if not self.stress and msalt > MAX_SALT_MOLALITY + 1e-9:
            raise Unsupported(
                f"{self.name}: salt molality {msalt:.3f} mol/kg exceeds the "
                f"{MAX_SALT_MOLALITY} mol/kg stated validity limit (score with "
                f"--stress to evaluate out of domain)")
        return mi

    # ---------------------------------------------------- pieces
    def _gamma_salt(self, T, mi):
        """eq. (18): salting-out coefficient on the mole-fraction scale."""
        na, cl, k, ca, mg, so4 = mi
        tot = sum(mi)
        if tot <= 0.0:
            return 1.0
        lam = sum(c * f for c, f in zip(self._p["lam"], (T, 1 / T, 1 / T**2)))
        xi = sum(c * f for c, f in zip(self._p["xi"], (T, 1 / T, 1 / T**2)))
        return (1.0 + tot / _NW) * math.exp(
            2.0 * lam * (na + k + 2 * ca + 2 * mg)
            + xi * cl * (na + k + ca + mg) - 0.07 * so4)

    def _low(self, T, P):
        """(K0_H2O, K0_CO2, phi_H2O, phi_CO2) of the 2003 branch."""
        t = T - 273.15
        a_co2 = 7.54e7 - 4.13e4 * T
        a_cw, b_co2, b_h2o = 7.89e7, 27.8, 18.18
        V = _rk_volume(T, P, a_co2, b_co2)
        rt15 = _R * T ** 1.5
        L = math.log((V + b_co2) / V)
        z = math.log(P * V / (_R * T))
        lnphi_c = (math.log(V / (V - b_co2)) + b_co2 / (V - b_co2)
                   - 2.0 * a_co2 / (rt15 * b_co2) * L
                   + a_co2 / (rt15 * b_co2) * (L - b_co2 / (V + b_co2)) - z)
        lnphi_w = (math.log(V / (V - b_co2)) + b_h2o / (V - b_co2)
                   - 2.0 * a_cw / (rt15 * b_co2) * L
                   + a_co2 * b_h2o / (rt15 * b_co2 ** 2)
                   * (L - b_co2 / (V + b_co2)) - z)
        liquid = T < 304.15 and V < 94.0     # Spycher et al. (2003), Sec. 4.1
        kc = self._p["kco2llo"] if liquid else self._p["kco2lo"]
        return (10 ** _poly(self._p["kh2olo"], t), 10 ** _poly(kc, t),
                math.exp(lnphi_w), math.exp(lnphi_c))

    def _high(self, T, P, y):
        """(K0_H2O, K0_CO2, phi_H2O, phi_CO2) with the high-T parameters.

        a_mix = y^2 a_w + 2 y (1-y) a_wc + (1-y)^2 a_c,
        a_wc = sqrt(a_w a_c) (1 - k),  k = K_wc y + K_cw (1-y)  (A-3, A-5, A-6)
        ln phi_k = (b_k/b)(PV/RT - 1) - ln(P(V-b)/RT)
                   + (2 sum_i y_i a_ik / a_mix - b_k/b) a_mix/(b R T^1.5) ln(V/(V+b))
        i.e. eq. (A-8) with k_ij = k_ji (A-6 makes k symmetric, so the
        asymmetric terms of A-8 vanish) and k held constant in the
        composition derivative.  This is the form that reproduces the
        authors' computed curves (2010, Figs. 6-7: y_H2O at 300 bar
        150-300 C within 0.6-2 mole %); the exact derivative of the A-3
        to A-6 mixing rule overshoots them by 1-6 mole %."""
        t = T - 273.15
        a_c = 8.008e7 - 4.984e4 * T
        a_w = 1.337e8 - 1.4e4 * T
        b_c, b_w = 28.25, 15.7
        yc = 1.0 - y
        k = (1.427e-2 - 4.037e-4 * T) * y + (0.4228 - 7.422e-4 * T) * yc
        a_wc = math.sqrt(a_c * a_w) * (1.0 - k)
        a_m = y * y * a_w + 2.0 * y * yc * a_wc + yc * yc * a_c
        b_m = y * b_w + yc * b_c
        V = _rk_volume(T, P, a_m, b_m)
        rt15 = _R * T ** 1.5
        Z1 = P * V / (_R * T) - 1.0
        lz = math.log(P * (V - b_m) / (_R * T))
        L = math.log(V / (V + b_m))

        def lnphi(b_k, sum_a):
            return (b_k / b_m * Z1 - lz
                    + (2.0 * sum_a / a_m - b_k / b_m) * a_m / (b_m * rt15) * L)
        lnphi_w = lnphi(b_w, y * a_w + yc * a_wc)
        lnphi_c = lnphi(b_c, y * a_wc + yc * a_c)
        return (10 ** _poly(self._p["kh2ohi"], t),
                10 ** _poly(self._p["kco2hi"], t),
                math.exp(lnphi_w), math.exp(lnphi_c))

    def _AB(self, T, P, x, y):
        """A and B of eqs. (10)-(11) (salt-free), with the parameter set
        chosen by T and the 99-109 C linear blend of phi and K0."""
        if T < _T_LOW:
            kw, kc, pw, pc = self._low(T, P)
        else:
            kw, kc, pw, pc = self._high(T, P, y)
            if T < _T_HIGH:
                wt = (_T_HIGH - T) / 10.0          # 1 at 99 C, 0 at 109 C
                kwl, kcl, pwl, pcl = self._low(T, P)
                kw, kc = kw * (1 - wt) + kwl * wt, kc * (1 - wt) + kcl * wt
                pw, pc = pw * (1 - wt) + pwl * wt, pc * (1 - wt) + pcl * wt
        dT = T - 373.15
        if dT > 0.0:                                # eqs. 6-7, 14-15
            am = dT * (-3.084e-2 + 1.927e-5 * dT)
            pref = _poly((-1.9906e-1, 2.0471e-3, 1.0152e-4, -1.4234e-6,
                          1.4168e-8), T - 273.15)
            vw, vc = 18.1 + 3.137e-2 * dT, 32.6 + 3.413e-2 * dT
        else:
            am, pref, vw, vc = 0.0, 1.0, 18.1, 32.6
        xw = 1.0 - x
        gw = math.exp((am - 2.0 * am * xw) * x * x)        # eq. 12
        gc = math.exp(2.0 * am * x * xw * xw)              # eq. 13
        dP = P - pref
        A = kw * gw / (pw * P) * math.exp(dP * vw / (_R * T))
        B = pc * P / (_NW * gc * kc) * math.exp(-dP * vc / (_R * T))
        return A, B

    def _solve(self, T, P, mi):
        """(m_CO2, y_H2O): eqs. (B-7), (B-2), (B-6); direct below 99 C,
        back-substitution above (Sec. 2.2)."""
        g_salt = self._gamma_salt(T, mi)
        m = 0.5 * sum(mi)          # so that 2 m = total ion molality (nu m_salt)

        def step(x, y):
            A, B = self._AB(T, P, x, y)
            B /= g_salt
            y_new = (1 - B) * _NW / ((1 / A - B) * (2 * m + _NW) + 2 * m * B)
            return y_new, B

        if T < _T_LOW:
            y, B = step(0.0, 0.0)
            x, it = B * (1 - y), 0
        else:
            from bench.models.correlations.duan_sun_co2 import psat_h2o_duan2003
            y = min(psat_h2o_duan2003(T) / P, 0.99)
            x = 0.009
            # Sec. 2.2's back-substitution, under-relaxed after 50 steps
            # (it diverges near 300 C / 500-600 bar, where the authors
            # question the model); a converged point is a fixed point of
            # the unrelaxed map.
            w = 1.0
            for it in range(1, 501):
                if it == 50:
                    w = 0.3
                y_new, B = step(x, y)
                x_new = B * (1 - y)
                if abs(x_new - x) < 1e-10 and abs(y_new - y) < 1e-10:
                    x, y = x_new, y_new
                    break
                x = min(max(x + w * (x_new - x), 1e-8), 0.5)
                y = min(max(y + w * (y_new - y), 1e-8), 0.95)
            else:
                raise RuntimeError(
                    f"{self.name}: fixed point did not converge at "
                    f"T={T} K, P={P} bar, m={m}")
        if not (0.0 < x < 1.0 and 0.0 < y < 1.0):
            raise RuntimeError(
                f"{self.name}: no two-phase solution at T={T} K, P={P} bar "
                f"(x_CO2={x:.3g}, y_H2O={y:.3g})")
        self.last_stats = {"outer_iters": it, "inner_iters": 0,
                           "helmholtz_evals": 0}
        return x * (_NW + 2.0 * m) / (1.0 - x), y

    # ---------------------------------------------------- properties
    def solubility(self, gas, T_K, P_bar, mi):
        m = self._check(gas, T_K, P_bar, mi)
        return self._solve(T_K, P_bar, m)[0]

    def y_h2o(self, gas, T_K, P_bar, mi):
        m = self._check(gas, T_K, P_bar, mi)
        return self._solve(T_K, P_bar, m)[1]
