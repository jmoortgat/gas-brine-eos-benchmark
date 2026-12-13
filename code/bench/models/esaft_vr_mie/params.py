"""Published parameters for eSAFT-VR Mie.

Sources
-------
- Selam, Economou, Castier (2018), Fluid Phase Equilib. 464:47-63
  ("Selam T#" = table #, "Selam eq #" = equation #).
- Novak, Kontogeorgis, Castier, Economou (2021), Ind. Eng. Chem. Res.
  60:15327-15342 ("Novak T#" / "Novak eq #").
- Dufal et al. (2015), Mol. Phys. 113:948-984: water model; the
  lambda_r-dependent association kernel lives in dufal_kernel.py.

All sigma/diameters in Angstrom, energies in K (eps/kB), polarizability
alpha0 in Angstrom^3 (= 1e-24 cm^3), ionization potentials in eV.
"""
import numpy as np

# physical constants (CODATA 2018)
KB = 1.380649e-23          # J/K
NA = 6.02214076e23         # 1/mol
EC = 1.602176634e-19       # C
EPS0 = 8.8541878128e-12    # F/m
RGAS = KB * NA             # J/mol/K
EV2K = 11604.518           # 1 eV in K (e/kB)

# ---------------------------------------------------------------- water
# Selam T2 (= Dufal 2015 4C water); Novak T1 identical.
WATER = dict(ms=1.0, sigma=3.0555, lambda_r=35.823, lambda_a=6.0,
             eps=418.00,               # K
             eps_hb=1600.0,            # K, 2A2B (4C) site energy
             K_ab=496.66,              # A^3 bonding volume
             Mw=0.01801528)            # kg/mol

# Zuo-Furst pure-water relative permittivity, Selam eq 17 / T1
# (identical Novak eq 21); valid < ~550 K (goes negative ~600 K).
ZUO_FURST = dict(t1=-19.2905, t2=29814.5, t3=-0.019678,
                 t4=1.3189e-4, t5=-3.1144e-7)

T_MAX = 550.0  # K; Novak p.10: gas-solubility evaluation capped below 550 K


def eps_r_water(T):
    """Zuo-Furst pure-water dielectric constant (Selam eq 17/T1)."""
    zf = ZUO_FURST
    return (zf["t1"] + zf["t2"] / T + zf["t3"] * T
            + zf["t4"] * T * T + zf["t5"] * T ** 3)


# ---------------------------------------------------------------- gases
# Novak T1.  CO2 is a 1.6936-segment Mie chain, solvating (one electron
# acceptor site, cross-associating with water only).
GASES = dict(
    ch4=dict(ms=1.0, sigma=3.7366, lambda_r=12.319, lambda_a=6.0,
             eps=151.45, Mw=0.0160425),
    co2=dict(ms=1.6936, sigma=3.0465, lambda_r=18.067, lambda_a=6.0,
             eps=235.73, Mw=0.0440095),
)

# Novak T2: T-dependent kij for the SAFT-VR Mie combining rule eq 12,
# kij(T) = kij0 + kij1*T + kij2*T^2   (T in K)
KIJ_H2O_GAS = dict(
    ch4=(-1.14343, 4.9178e-3, -5.3548e-6),
    co2=(-0.006575, -8.5163e-6, 0.0),
)

# Novak T2 + text p.11: CO2-water cross-association (CO2 solvation):
# eps_HB,cross/kB = 1708.27 K (from Tsivintzelis' -14.2 kJ/mol).
#
# K_cross: Novak T2 PRINTS 57.72 A^3, but with the printed value this
# implementation under-dissolves CO2 by a factor ~5-6 (Henry constant
# 9900 bar vs 1660 bar at 298 K) and cannot reproduce Novak's own
# Table 11 deviations (~9.8%), while the identically-implemented
# water-water association reproduces the Dufal water to machine
# precision against NIST teqp and the CH4 layer (no association)
# reproduces CH4-brine data to ~5%.  With K_cross = 577.2 A^3 (exactly
# 10x the printed number, consistent with a dropped-digit/units
# misprint) the model reproduces CO2-in-NaCl-brine data at Novak's
# reported ~10% class (see tests).  The 10x value is shipped as the
# default; the printed value is kept here for the record.
CO2_CROSS_ASSOC = dict(eps_hb=1708.27, K_ab=577.2)   # printed: 57.72


# ------------------------------------------------------------------ ions
# order matches bench.core.base.IONS = (Na, Cl, K, Ca, Mg, SO4)
#
# sigma      : Selam T5 (repeated in Novak T3)
# eps0_wi    : Novak T3 eps_{0,water-ion}/kB  (Mg from Selam T5 via note c)
# eps1_wi    : Novak T3 eps_{1,water-ion}; water-ion dispersion energy
#              eps_wi(T) = eps0_wi * (1 - eps1_wi/T)   (Novak eq 23)
# d_born     : Selam T3 Born cavity diameter (Rashin-Honig; SO4* = 1.07 x
#              ionic diameter)
# alpha0     : Selam T3 electronic polarizability [A^3]
# ion_pot    : Selam T3 ionization potential [eV]
# z          : valence
# Mw         : kg/mol (CIAAW standard atomic weights)
IONS = dict(
    Na=dict(z=+1, sigma=2.1607, eps0_wi=1620.70, eps1_wi=263.62,
            d_born=3.360, alpha0=0.179, ion_pot=47.286, Mw=0.02298977),
    Cl=dict(z=-1, sigma=3.0999, eps0_wi=420.46, eps1_wi=-123.09,
            d_born=3.874, alpha0=3.660, ion_pot=3.613, Mw=0.03545300),
    K=dict(z=+1, sigma=2.6273, eps0_wi=1134.90, eps1_wi=280.18,
           d_born=4.344, alpha0=0.830, ion_pot=31.630, Mw=0.03909830),
    Ca=dict(z=+2, sigma=2.7195, eps0_wi=1630.90, eps1_wi=184.96,
            d_born=3.724, alpha0=0.470, ion_pot=50.913, Mw=0.04007800),
    Mg=dict(z=+2, sigma=2.3783, eps0_wi=1371.65, eps1_wi=0.0,
            d_born=2.910, alpha0=0.094, ion_pot=80.148, Mw=0.02430500),
    SO4=dict(z=-2, sigma=2.7886, eps0_wi=243.15, eps1_wi=-635.60,
             d_born=4.665, alpha0=4.432, ion_pot=2.600, Mw=0.09606260),
)

# All ions are LJ spheres: m = 1, lambda_r = 12, lambda_a = 6
# (Selam sec. 2.4; Novak T3 footnote).
ION_LAMBDA_R = 12.0
ION_LAMBDA_A = 6.0

# Novak T8: fitted gas-ion dispersion energies eps_{gas,ion}/kB [K]
# (approach d, the production parameter set; T-independent).
EPS_GAS_ION = dict(
    ch4=dict(Na=13.84, Cl=47.44, K=86.01, Ca=519.02, Mg=1252.40, SO4=0.05),
    co2=dict(Na=129.93, Cl=190.83, K=82.58, Ca=394.87, Mg=876.23, SO4=6.23),
)


def london_eps_K(alpha_i, alpha_j, Ii, Ij, sigma_ij):
    """Selam eq 22: ion-ion (like and unlike) dispersion energy [K].

    eps_ij = (3/8) * alpha_i*alpha_j/sigma_ij^6 * Ii*Ij/(Ii+Ij),
    with alpha in A^3 (polarizability volume alpha0/(4 pi eps0)),
    sigma in A, I in eV; result converted eV -> K.
    """
    return (3.0 / 8.0) * alpha_i * alpha_j / sigma_ij ** 6 \
        * (Ii * Ij / (Ii + Ij)) * EV2K



# The Dufal 2015 association kernel lives in dufal_kernel.py
# (lambda_r-dependent polynomial, Table A5 + 2017 corrigendum).  NOTE:
# the simpler 11x11 constant-coefficient kernel used by SAFT-gamma Mie /
# Clapeyron does NOT reproduce the Dufal 4C water of Selam T2 (it gives
# psat(298 K) 5.3x too low); the lambda_r-dependent kernel does
# (verified against NIST teqp, see tests).
