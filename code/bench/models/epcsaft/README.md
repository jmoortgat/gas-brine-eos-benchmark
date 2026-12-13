# ePC-SAFT revised (Held line)

Wrapper of the `pcsaft` engine (Zach Baird, "zmeri/PC-SAFT", v1.5.0,
C++/Cython) implementing Held et al. 2014 revised ePC-SAFT as applied
to CO2-brine by Pabsch/Held/Sadowski JCED 2020. See `model.py`
docstring for the model definition and `params.py` for every constant
with its table citation.

## Why not FeOs

FeOs 0.10.1 ships ePC-SAFT (`EquationOfState.epcsaft`,
`epcsaft_variant="revised"|"advanced"`), and its conventions match the
Held line (ion diameter 0.88 sigma, kij(T) centered at 298.15 K, water
sigma(T) hardcoded). But its *revised* variant errors out for systems
with more than one uncharged component
(`crates/feos/src/epcsaft/eos/permittivity.rs`: "ePC-SAFT revised
cannot be used for more than 1 solvent."), which rules out the
water+CO2+ions solubility flash. FeOs can be installed alongside
for cross-checks; the zmeri engine natively implements exactly the
revised electrolyte variant (like-ion dispersion zeroed per Held 2014,
user-supplied dielectric constant evaluated here from Held 2020 eqs
10-14 at each state's T,p).

## Engine installation (SAFT interpreter)

The PyPI sdist of `pcsaft` 1.4.1/1.5.0 is broken (missing
`docs/README.rst`; `Cython`/`wheel` not declared as build deps), so
build from the git repo with its eigen submodule, in the interpreter that
runs the SAFT entrants (`requirements-saft.txt` at the repository root):

```
git clone --recurse-submodules https://github.com/zmeri/PC-SAFT.git
git -C PC-SAFT checkout v1.5.0          # commit db1a229, used for Paper V
pip install "numpy<2" Cython wheel setuptools
pip install --no-build-isolation ./PC-SAFT
```

`numpy<2` is required (the Cython layer uses `np.float_`); scipy works
fine against numpy 1.26.

The Paper V scores were computed with this commit (`db1a229` = `v1.5.0`)
under Python 3.11 and 3.12. Builds on the two platforms agreed to
<= 5e-12 relative on every property except `phi_osm` (iterative solve,
up to 1.8e-7 relative); `tests/test_epcsaft.py` passes on both.

## Capabilities

- `solubility("co2", ...)` [mol/kg], `y_h2o`, `rho_brine`, `phi_osm`,
  `psat_brine`; ions Na, K, Ca, Mg, Cl.
- SO4 raises `Unsupported` (revised line has no sulfate
  parameterization; Schick 2023 Sec 4.2.1). Gases other than CO2 raise
  `Unsupported` (no parameters in the Held-line papers).
- `free_param_spec()` exposes Held 2020's own fitted parameters
  (CO2-water Table 6, CO2-ion Table 9 kij_a/kij_T).

## Documented literature defects (resolved numerically; see
tests/test_epcsaft.py)

1. Held 2020 Table 3 Na+/K+ rows are row-shifted relative to the
   Buelow 2021 Table 2 / Schick 2023 Table 1 reprints of the same
   Held 2014 source (Na+ row = Li+ values). Numerically: NaCl osmotic
   coefficients at 298 K give AARD 1.39% (corrected set) vs 4.70%
   (Table 3 as printed); CO2 solubility in 1 m NaCl at 323 K/100 bar
   deviates -1.0% vs -7.7% from Yan 2011. The corrected set reproduces
   Held 2020's own published quality; the shipped default is the
   corrected set.
2. Buelow 2021 Table 2 prints k(Na+,water)=0.0045 where Held 2020
   Table 4 prints kij_a=4.55e-4 (factor 10). Numerically
   indistinguishable at fitting accuracy (phi_osm differs in the 4th
   digit); Held 2020's value is shipped.
