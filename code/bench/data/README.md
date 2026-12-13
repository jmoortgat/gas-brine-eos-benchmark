# Benchmark data (GasBrineBench v1.2.0)

Paper V scored GasBrineBench version v1.2.0 (git tag `v1.2.0`, commit
`a2ed9a7`; Zenodo version DOI 10.5281/zenodo.23243932). The data files are not
stored in this repository. Fetch them once, from the repository root:

```
python3 code/bench/data/fetch_gbb.py            # GitHub, tag v1.2.0
python3 code/bench/data/fetch_gbb.py --zenodo   # or the Zenodo archive
```

The script writes `solubility.csv`, `y_h2o.csv`, `rho.csv`, `phi_osm.csv`,
`psat_ratio.csv`, `dh_sol.csv`, `eps_r.csv` and `ternary.csv` into this folder
and checks each against the md5 in `GBB_VERSION.txt`.

Files stored here, derived from v1.2.0 by `vendor_gbb.py`:

| file | content |
|---|---|
| `GBB_VERSION.txt` | version, commit and md5 of the eight data files |
| `GBB_EXCLUDED_FLAGS.txt` | the flags GasBrineBench v1.2.0 excludes by default |
| `GBB_RELIABLE.csv` | the rows of `load(reliable=True)` of v1.2.0 (family, position in the file); only these rows are scored and fitted |
| `source_groups.csv` | source key -> laboratory group (`make_source_groups.py`) |
| `cv_folds_k10.csv` | laboratory group -> fold of the 10-fold leave-laboratories-out cross-validation (seed 0) |

The column schema and the vocabularies (`quality`, `tag`, `flags`) are those of
GasBrineBench; see its documentation.
