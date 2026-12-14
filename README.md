# gas-brine-eos-benchmark

Code and results of the benchmark of eight thermodynamic models for gas–brine phase
equilibria:

> J. Moortgat. A comprehensive benchmark of eight thermodynamic models for gas–brine
> phase equilibria. *Fuel* **2027**, 433, 142685.
> [doi:10.1016/j.fuel.2026.142685](https://doi.org/10.1016/j.fuel.2026.142685)

The repository contains the implementations of the models, the scoring, re-fitting and
cross-validation code, the per-data-point results of the final run, the scripts that
write the tables and figures of the paper and its Supporting Information (SI), and an
executable notebook with the full text of the paper.

| notebook | content | open |
|---|---|---|
| [`paperV_eight_model_benchmark.ipynb`](notebooks/paperV_eight_model_benchmark.ipynb) | the paper with its SI, executable: every computed figure and table is drawn from the stored results | [![Rendered](https://img.shields.io/badge/Rendered-page-0A7D5C)](https://jmoortgat.github.io/gas-brine-eos-benchmark/notebooks/paperV_eight_model_benchmark.html) [![View on GitHub](https://img.shields.io/badge/View_on-GitHub-181717?logo=github)](https://github.com/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/jmoortgat/gas-brine-eos-benchmark/main?labpath=notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/jmoortgat/gas-brine-eos-benchmark/blob/main/notebooks/paperV_eight_model_benchmark.ipynb) [![Open in Codespaces](https://img.shields.io/badge/Open_in-Codespaces-24292e?logo=github)](https://github.com/codespaces/new?repo=jmoortgat/gas-brine-eos-benchmark&ref=main&devcontainer_path=.devcontainer/devcontainer.json) |

The notebook, with the outputs of its last run, and this page are also on the website [jmoortgat.github.io/gas-brine-eos-benchmark](https://jmoortgat.github.io/gas-brine-eos-benchmark/).

The paper is one of a series on gas–brine phase equilibria; the others, and the ms-eCPA
models scored here, are in [CPA_and_eCPA_flash](https://github.com/jmoortgat/CPA_and_eCPA_flash)
([website](https://jmoortgat.github.io/CPA_and_eCPA_flash/)).

## Contents

| path | content |
|---|---|
| `code/bench/` | models (`models/`), scoring, re-fitting and cross-validation (`core/`), command-line scripts, table generator (`make_paper_tables.py`) |
| `code/bench/data/` | files derived from GasBrineBench v1.2.0 and the script that downloads the database (`fetch_gbb.py`) |
| `code/bench/results/` | the assembled comparison read by the table and figure scripts |
| `code/tests/` | tests (pytest) |
| `final_results/` | scores of every model on every data point with published, re-fitted and held-out parameters, and the fitted parameters (see `final_results/README.md`) |
| `paper/figures/scripts/` | figure scripts; `paper/figures/data/` holds the stored model curves of the water-content figures |
| `analysis/` | SI analyses: re-fitted parameter tables (`refitparams/`) and the reproduction of published values (`reproduction/`) |
| `notebooks/` | executable paper (`paperV_eight_model_benchmark.ipynb`) and its helper module |

## Models

The model keys used in the code and in the result file names:

| model | key |
|---|---|
| Duan–Sun (CO2), Duan–Mao (CH4) | `duan` |
| Spycher–Pruess | `spycher_pruess` |
| SW-92 | `sw_original` |
| SW-C19 | `sw_msw` |
| SW-L22 (published coefficients; recovered coefficients) | `sw_liu2022`, `sw_liu2022_ascomputed` |
| e-PR-CPA | `e_pr_cpa_nb` |
| ePC-SAFT | `epcsaft` |
| eSAFT-VR Mie | `esaft_vr_mie_teqp_nb` |
| ms-eCPA | `ecpa_paperII_f2` |
| ms-eCPA+ | `ecpa_plus_v2_born_f` |
| ms-eCPA+(PR) | `ecpa_plus_pr_born_f` |

## Installation

Two Python interpreters (Python 3.11 or later) are needed, because the SAFT libraries
require package versions that differ from those of the other models.

**Main interpreter**: all models except ePC-SAFT and eSAFT-VR Mie, the scoring and
re-fitting, the tables, the figures and the notebook.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**SAFT interpreter**: ePC-SAFT (`pcsaft`) and eSAFT-VR Mie (`teqp`).

```bash
python3 -m venv .venv-saft
.venv-saft/bin/pip install -r requirements-saft.txt
```

The `pcsaft` package 1.5.0 is built from its git repository; the commands are in
`requirements-saft.txt` and `code/bench/models/epcsaft/README.md`.

**ms-eCPA kernel.** ms-eCPA, ms-eCPA+ and ms-eCPA+(PR) are computed with the
`ms_ecpa` and `ms_ecpa_plus` packages of
[CPA_and_eCPA_flash](https://github.com/jmoortgat/CPA_and_eCPA_flash) at commit
`64453ec4e4ec7001618995a127615fbfac085acf`. Install it into the main interpreter and
build its three Fortran libraries (a Fortran compiler, for example `gfortran`, is
required), one after the other:

```bash
git clone https://github.com/jmoortgat/CPA_and_eCPA_flash.git
git -C CPA_and_eCPA_flash checkout 64453ec4e4ec7001618995a127615fbfac085acf
.venv/bin/pip install -e CPA_and_eCPA_flash
PATH=/usr/bin:$PATH make -C CPA_and_eCPA_flash/multisalt/fortran
bash CPA_and_eCPA_flash/multisalt/ms_ecpa_plus/fortran/build.sh
PLUS=1 bash CPA_and_eCPA_flash/multisalt/ms_ecpa_plus/pr/fortran/build.sh
```

The first library (`multisalt/fortran/build/libecpa.dylib`, or `.so` on Linux) is
used by ms-eCPA, the other two by ms-eCPA+ and ms-eCPA+(PR). On macOS, `/usr/bin` is put
first on the path so that the system linker is used; a linker from another
installation (for example Anaconda's `ld`) can produce libraries that do not load.

The adapters in `code/bench/models/` import the kernel from the installed package and
check that its checkout is at the commit above. The environment variable `MS_ECPA_ROOT`
points them to another `multisalt/` folder; `MS_ECPA_ALLOW_UNPINNED=1` lets them run with
a checkout at a different commit. The parameter files of the kernel are checked against
the MD5 sums stored in the adapters. The compiled libraries differ between platforms
and compilers, so their checksums are recorded but not enforced.

**Data.** The experimental data are
[GasBrineBench](https://github.com/jmoortgat/GasBrineBench) v1.2.0 (commit `a2ed9a7`,
[doi:10.5281/zenodo.23243932](https://doi.org/10.5281/zenodo.23243932)). They are not
part of this repository. Download them into `code/bench/data/`:

```bash
.venv/bin/python code/bench/data/fetch_gbb.py
```

The script downloads the eight data files of tag `v1.2.0` from GitHub and checks each
against the MD5 sum in `code/bench/data/GBB_VERSION.txt`. With `--zenodo` it downloads
the Zenodo archive instead, and with `--local PATH` it copies the files from a local
clone of GasBrineBench.

## Tables and figures

All commands are run from `code/`. By default the tables are written to `paper/tables/`
and the figures next to their scripts; the environment variable `PAPERV_OUT` sets another
output folder (with subfolders `tables/` and `figures/`).

```bash
cd code
PYTHONPATH=. ../.venv/bin/python bench/make_paper_tables.py
PYTHONPATH=. ../.venv/bin/python ../paper/figures/scripts/fig_scorecard.py --published
PYTHONPATH=. ../.venv/bin/python ../paper/figures/scripts/fig_scorecard.py
PYTHONPATH=. ../.venv/bin/python ../paper/figures/scripts/fig_brine.py
```

The other figure scripts in `paper/figures/scripts/` are run in the same way. The SI
tables of the re-fitted parameters and of the reproduction of published values are
written by

```bash
../.venv/bin/python ../analysis/refitparams/make_refit_param_tables.py ../analysis/refitparams/out
../.venv/bin/python ../analysis/reproduction/make_si_table.py ../paper/tables
```

The first writes the parameter values to `analysis/refitparams/out/` and the tables to
`analysis/refitparams/out/tables/`.

The tables and figures are computed from the stored results in `final_results/` and
`code/bench/results/`. The assembled comparison is rebuilt from `final_results/` with

```bash
PYTHONPATH=. ../.venv/bin/python bench/assemble_one.py
PYTHONPATH=. ../.venv/bin/python bench/cv_paired.py
```

## Notebook

[`notebooks/paperV_eight_model_benchmark.ipynb`](notebooks/paperV_eight_model_benchmark.ipynb) contains the text of the paper and
its SI with code cells that draw every computed figure and table from the stored results.
It runs locally, or on Colab, Kaggle, Binder or GitHub Codespaces (buttons above). Where
this repository or the ms-eCPA kernel is missing, the setup cell clones the repository
and fetches the kernel at the commit above, beside it (without compiling it); it also
downloads the data with `fetch_gbb.py` if they are not there yet.
Colab and Kaggle need a Google or Kaggle account (on Kaggle, turn on internet access for
the notebook; this requires a verified phone number). Binder needs no account, but the
first start builds the environment (`binder/environment.yml`) and takes several minutes.
Codespaces needs a GitHub account and uses its free monthly hours
(`.devcontainer/devcontainer.json`). The
environment variable `BENCH_PYTHON` names the interpreter that runs the figure and table
scripts (default: the notebook kernel). To execute it without opening Jupyter:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --output executed.ipynb notebooks/paperV_eight_model_benchmark.ipynb
```

## Scoring and re-fitting

`code/bench/run_score.py` scores one model on the database with its published
parameters and writes one line per data point and property to `code/bench/results/`.
For example:

```bash
cd code
PYTHONPATH=. ../.venv/bin/python bench/run_score.py --model duan
PYTHONPATH=. ../.venv-saft/bin/python bench/run_score.py --model epcsaft
```

`code/bench/run_refit.py` re-fits the parameters of a model, and `code/bench/campaign.py`
holds the settings of the re-fits of the paper (objective, start points and the ten
laboratory folds of the cross-validation). For the paper, the scoring of all models and
the re-fits were run on a computing cluster. Their results are in `final_results/`;
`final_results/FINAL_v12/MANIFEST` records the database version and the checksums of the
libraries used.

## Reproducibility

With the results in this repository, `make_paper_tables.py`, `make_si_table.py` and
`make_refit_param_tables.py` reproduce all 19 computed tables of the paper and the SI
in every number. `assemble_one.py` and `cv_paired.py` reproduce the stored files in
`code/bench/results/` and `final_results/cv_paired_G2.csv` byte for byte. The
Duan–Sun/Mao results in `final_results/` are from the re-score after the correction of
the Duan–Mao code (eq. 5) that the published tables use.

`analysis/reproduction/reproduce_published.py` compares our implementations of the
correlations with values published in the original papers. It reads those values from
the PDF files of the papers, which are not included; the environment variable
`PUBLISHED_PDF_DIR` names the folder that holds them (file names in the script). Its
results are stored in `analysis/reproduction/`.

## Citation

If you use this code or these results, please cite the paper above and GasBrineBench
([doi:10.5281/zenodo.22834145](https://doi.org/10.5281/zenodo.22834145)).
`CITATION.cff` gives the citation in machine-readable form.

## License

MIT; see `LICENSE`. The text of the paper in the notebook is reproduced under the
[Creative Commons Attribution 4.0 license](https://creativecommons.org/licenses/by/4.0/)
of the published article.
