# Results of the final run (Paper V)

All models scored on GasBrineBench v1.2.0 (commit `a2ed9a7`), reliable data points
only. The table and figure scripts read these files; `code/bench/assemble_one.py`
names every path.

| path | content |
|---|---|
| `FINAL_v12/PUB_one/<model>_score.csv` | per data point, published parameters, within the stated validity ranges |
| `FINAL_v12/PUB_one/<model>_stress_score.csv` | the same with the validity limits released (Section 5.7) |
| `FINAL_v12/refit_<model>_G2_<start>.json` | re-fitted parameters on all data (checkpoint: objective, selected data points, start, best vector, cost) |
| `FINAL_v12/refit_<model>_G2_<start>_f<k>.json` | the fit with laboratory fold `k` held out (k = 0-9) |
| `FINAL_v12/G2_rescore/<model>_<start>/` | per-data-point scores of the all-data fit |
| `FINAL_v12/G2_rescore/<model>_f<k>_<start>/` | per-data-point scores of the fold-`k` fit (held-out scores) |
| `FINAL_v12/rho_capability/` | density with the guard released for SW and e-PR-CPA (dagger in the tables) |
| `FINAL_v12/transfer_heldout_*.csv/json` | held-out scores of the refitted transfer-gas kij of ms-eCPA+ |
| `cv_paired_G2.csv` | paired held-out comparisons (`code/bench/cv_paired.py`) |
| `FINAL_v12/MANIFEST` | database version, library checksums, changes after the run |

Model names in the file names: `duan` (Duan-Sun/Duan-Mao), `spycher_pruess`,
`sw_original` (SW-92), `sw_msw` (SW-C19), `sw_liu2022` and `sw_liu2022_ascomputed`
(SW-L22 as published and with the recovered coefficients), `e_pr_cpa_nb` (e-PR-CPA),
`epcsaft` (ePC-SAFT), `esaft_vr_mie_teqp_nb` (eSAFT-VR Mie), `ecpa_paperII_f2`
(ms-eCPA), `ecpa_plus_v2_born_f` (ms-eCPA+), `ecpa_plus_pr_born_f` (ms-eCPA+(PR)).

Score files: one line per data point and property, with the GasBrineBench columns,
`status` (`ok`, or the reason the data point is not scored), `pred` (model value),
`dev` and `dev_kind` (relative deviation in %, or absolute deviation for `phi_osm` and
`psat_ratio`).

The Duan files are those of the re-score after the 2026-10-22 correction of the
Duan-Mao CH4 code; they give the values of the published tables. In the fit
checkpoints, local paths, host names and job numbers of the original runs were
replaced by placeholders; all numbers are unchanged.
