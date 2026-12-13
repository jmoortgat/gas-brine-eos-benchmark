"""Published parameter sets for ePC-SAFT revised (Held line).

Every constant cites its printed source. Two ion-parameter variants are
shipped because the literature tables disagree (documented defect):

* ``ION_PARAMS_HELD2014`` -- the Held et al. 2014 revised ion set as
  reprinted in Buelow/Ascani/Held 2021 (FPE 535:112967) Table 2 and
  Schick et al. 2023 (FPE 567:113714) Table 1.  This is the shipped
  default.
* ``ION_PARAMS_HELD2020_TABLE3`` -- the same quantities as printed in
  Pabsch/Held/Sadowski 2020 (JCED 65:5768) Table 3, whose Na+ row
  (2.8449 A, 360 K) equals the Li+ row of Buelow 2021 Table 2 and whose
  K+ dispersion energy (230 K) equals Buelow's Na+ value: the rows look
  shifted by one.  Kept only for the numerical discrimination test.

All kij follow Held 2020 eq 18:  kij(T) = kij_a + kij_T * (T - 298.15).
"""

# ----------------------------------------------------------------- water
# Buelow 2021 Table 1 (ref [24] = Fuchs/Cameretti water, 2B scheme);
# Held 2020 Table 2 prints the same numbers rounded one digit shorter
# (1.2046, 353.94, 2425.6, 0.0450).
WATER = {
    "m": 1.2047,          # Buelow 2021 Table 1
    "sigma0": 2.7927,     # A; constant part of sigma(T), Held 2020 Table 2 fn b
    "u": 353.95,          # K, Buelow 2021 Table 1
    "epsAB": 2425.7,      # K, Buelow 2021 Table 1
    "kappaAB": 0.04509,   # Buelow 2021 Table 1
}
# sigma_w(T) = sigma0 + 10.11 exp(-0.01775 T) - 1.417 exp(-0.01146 T)
# (Held 2020 Table 2 footnote b; Buelow 2021 Table 1 footnote *)
WATER_SIGMA_T = (10.11, -0.01775, -1.417, -0.01146)

# ------------------------------------------------------------------- CO2
# Held 2020 Table 2 (refs 35, 36): induced association (Kleiner-Sadowski),
# 2B sites with eps_AB = 0, kappa_AB = 0.0450 (Schick 2023 Table 1 prints
# kappa_AB = 0.04509 for the same CO2; we adopt 0.04509 to stay consistent
# with the water value it pairs with in the Wolbach-Sandler rule).
CO2 = {
    "m": 2.0729,       # Held 2020 Table 2 / Schick 2023 Table 1
    "sigma": 2.7852,   # A
    "u": 169.21,       # K
    "epsAB": 0.0,      # induced association
    "kappaAB": 0.04509,
}

# ------------------------------------------------------------------ ions
# sigma [A], u/kB [K]; z from formula charge; segment number 1 for all
# ions (Schick 2023 Table 1).
ION_PARAMS_HELD2014 = {
    # Buelow 2021 Table 2 and Schick 2023 Table 1 (both citing Held 2014)
    "Na": {"sigma": 2.8232, "u": 230.00, "z": 1.0},
    "K":  {"sigma": 3.3417, "u": 200.00, "z": 1.0},
    "Ca": {"sigma": 3.2648, "u": 1060.00, "z": 2.0},  # also Held 2020 Table 3
    "Mg": {"sigma": 3.1327, "u": 1500.00, "z": 2.0},  # also Held 2020 Table 3
    "Cl": {"sigma": 2.7560, "u": 170.00, "z": -1.0},  # also Held 2020 Table 3
}

ION_PARAMS_HELD2020_TABLE3 = {
    # Held 2020 Table 3 as printed (suspect Na+/K+ rows)
    "Na": {"sigma": 2.8449, "u": 360.00, "z": 1.0},   # == Li+ of Buelow T2
    "K":  {"sigma": 3.3417, "u": 230.00, "z": 1.0},   # u == Buelow's Na+
    "Ca": {"sigma": 3.2648, "u": 1060.00, "z": 2.0},
    "Mg": {"sigma": 3.1327, "u": 1500.00, "z": 2.0},
    "Cl": {"sigma": 2.7560, "u": 170.00, "z": -1.0},
}

# SO4(2-) exists only in the ePC-SAFT *advanced* parameterization
# (Schick 2023 Table 1: 2.6491 A, 80.00 K); the revised line has no
# water-SO4 / cation-SO4 / CO2-SO4 kij and Schick Sec 4.2.1 states
# revised ePC-SAFT cannot model sulfate brines -> Unsupported.

# ------------------------------------------------- binary kij (eq 18)
# water-ion and ion-ion: Held 2020 Table 4 (from Held 2014, ref 37).
# NOTE a second literature discrepancy: Buelow 2021 Table 2 prints
# k(Na+,water) = 0.0045 at 298.15 K while Held 2020 Table 4 prints
# kij_a = 4.55e-4 -- a factor-10 difference; kept as Held 2020 prints.
KIJ_WATER_ION = {
    "Na": (4.55e-4, -7.981e-3),   # Held 2020 Table 4
    "K":  (1.99e-1, -4.012e-3),   # Held 2020 Table 4
    "Mg": (-0.250, 0.0),          # Held 2020 Table 4
    "Ca": (4.10e-3, 0.0),         # Held 2020 Table 4
    "Cl": (-0.250, 0.0),          # Held 2020 Table 4
}

KIJ_ION_ION = {
    # cation-anion pairs only; like-charge dispersion is zeroed by the
    # engine (Held 2014 convention)
    ("Na", "Cl"): (0.317, 0.0),   # Held 2020 Table 4 / Buelow 2021 Table 3
    ("K", "Cl"):  (0.064, 0.0),   # Held 2020 Table 4 / Buelow 2021 Table 3
    ("Mg", "Cl"): (0.817, 0.0),   # Held 2020 Table 4
    ("Ca", "Cl"): (1.000, 0.0),   # Held 2020 Table 4 (kij=1 -> u_ij = 0)
}

# CO2-water: Held 2020 Table 6 (fitted to Tong/Yan/Liu binary data)
KIJ_CO2_WATER = (1.22e-2, 3.016e-4)

# CO2-ion: Held 2020 Table 9 (the only parameters fitted in that paper)
KIJ_CO2_ION = {
    "Na": (0.178, -5.642e-3),
    "K":  (0.297, 2.210e-3),
    "Mg": (-0.619, 5.691e-3),
    "Ca": (-0.199, 7.503e-3),
    "Cl": (0.699, -6.750e-3),
}

# --------------------------------- dielectric constant of water (revised)
# Held 2020 eqs 10-14 with Table 1 constants (Bradley-Pitzer form,
# p in bar):
#   eps1000 = U1 exp(U2 T + U3 T^2);  C = U4 + U5/(U6 + T);
#   B = U7 + U8/T + U9 T;  eps_r(T,p) = eps1000 + C ln[(B+p)/(B+1000)]
DIELECTRIC_U = (
    3.4279e2,    # U1, Held 2020 Table 1
    -5.0866e-3,  # U2
    9.4690e-7,   # U3
    -2.0525,     # U4
    3.1159e3,    # U5
    -1.8289e2,   # U6
    -8.0325e3,   # U7
    4.21452e6,   # U8
    2.1417,      # U9
)

# ------------------------------------------------------------ molar mass
# kg/mol (CODATA/IUPAC standard atomic weights)
MOLAR_MASS = {
    "h2o": 18.01528e-3,
    "co2": 44.0095e-3,
    "Na": 22.98977e-3,
    "K": 39.0983e-3,
    "Ca": 40.078e-3,
    "Mg": 24.305e-3,
    "Cl": 35.453e-3,
    "SO4": 96.0626e-3,
}
