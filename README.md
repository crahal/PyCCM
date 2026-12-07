# PyCCM

[![License: GNU GPL 3.0](https://img.shields.io/badge/License-GNUGPL3.0-green.svg)](#license)
![Python](https://img.shields.io/badge/Python-3.7_|_3.8_|_3.9_|_3.10_|_3.11-blue)
![Tests](https://img.shields.io/badge/Tests-211_passing-brightgreen)
![Quality](https://img.shields.io/badge/Quality-4.7%2F5_stars-yellow)
![OS](https://img.shields.io/badge/OS-Linux_|_Windows_|_macOS-red)

Population projection pipeline with single-year ages ("unabridged") and joint parameter sweeps for fertility & mortality assumptions. Supports parallelized scenario runs and consolidated outputs (life tables, ASFR, Leslie matrices, projections).

> **Repo name:** `PyCCM`  
> **Entry point:** `src/main_compute.py`  
> **Config:** `config.yaml` (root)  
> **Data dir:** `data/` (CSV inputs)  
> **Outputs:** `results/` with the supplied configuration<br>
> **Status:** Production Ready (211/211 tests passing)


---

## Table of contents

- [Features](#features)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Parameter sweeps & parallelism](#parameter-sweeps--parallelism)
- [Inputs & expected files](#inputs--expected-files)
- [Outputs](#outputs)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Testing/Documentation Quick Links](#testingdocumentation-quick-links)
- [Citation](#citation)
- [License](#license)

---

## Features

- **Unabridged** single-year age structure & annual projections
- **Joint sweeps** (Cartesian product) over:
  - Target TFR range
  - Mortality improvement totals
  - Life-table smoothing MA window
- **Parallel execution** across scenarios or across departments within a projection year
- **Consolidated outputs** per artifact type (CSV + Parquet)
- Reproducible seeds per scenario label
- Optional midpoints blending (EEVV vs. Census) for deaths

---

## Installation

### 1) Create a fresh environment (recommended)

Using **conda**:

```bash
conda create -n pyccm python=3.11 -y
conda activate pyccm
```

### 2) Install package and dependencies

From the repo root:

```bash
pip install -e .
```

To run the analysis notebook as well, install the analysis extra in the same environment:

```bash
python -m pip install -e '.[analysis]'
```

---

## Quickstart

1) Put your inputs under `data/` (see [Inputs & expected files](#inputs--expected-files)).

2) Adjust `config.yaml` (ranges, run mode, parallel processes, output paths).

3) Run:

```bash
cd src
python main_compute.py
```

You’ll see logs about detected ranges, tasks, and the global progress bar.  
Final combined outputs land in the directory selected by `paths.results_dir` (`results/` in the supplied configuration).

### Run the DANE-methods analysis

From the project root, run the following in a Python environment with the project dependencies, nbconvert and ipykernel installed.

```bash
python src/run_dane_analysis.py
```

This runs three omission scenarios and three mortality sources, then executes the analysis notebook. Open `results_dane/analysis.ipynb` for the figures and census fertility estimates. CSV and Parquet tables are in `results_dane/tables/` and the eight figure PDFs are in `results_dane/figures/`. To run the projections alone, use `python src/main_compute.py --config config.dane.yaml`. [Study assumptions and validation](docs/DANE_METHODS.md)

## Configuration

All behavior is controlled via `config.yaml`. Key sections:

- `paths`: input/output locations (`data_dir`, `results_dir`, CSV paths)
- `unabridging.enabled`: single-year ages + annual steps when `true`
- `projections`: years, death sources, flows year
- `fertility`:
  - `default_tfr_target`
  - `convergence_years`
  - `default_tfr_target_range` → **sweep** bounds
- `mortality`:
  - `improvement_total` (default, if not in CSV)
  - `improvement_total_range` → **sweep** bounds
  - `ma_window` and `ma_window_range` → **sweep** bounds
- `runs`:
  - `mode`: `"no_draws"` or `"draws"`
  - `no_draws_tasks`: list of omission scenarios
  - `draws`: `num_draws`, distributions, label pattern
- `parallel.processes` sets the maximum number of worker processes for a run.
- `maintenance.clean_run`: clear a dedicated PyCCM results directory before writing new outputs

Omitted settings inherit their defaults. PyCCM checks the effective configuration before
dispatching projection jobs. Errors identify the file and setting, such as
`projections.step_years` or `runs.no_draws_tasks[0].sample_type`. Use YAML booleans
(`true`, `false`) and numbers without quotes. Use `null` to disable an optional CSV
or parameter sweep.

The projection step and period default to one year with unabridging enabled, and
to the age-band width in abridged mode. Explicit values must match that width.
Set `projections.survival_method` to `person_years` to project age groups using
sex-specific life-table person-years. In single-year runs, set
`unabridging.preserve_band_totals` to `true` to make the smoothed counts add back
to each reported age band. The defaults are `survivorship` and `false`.
The methods guide explains both settings, how departmental migration is allocated,
and how to project a cohort when origin–destination counts are available.
[DANE workshop methods and validation](docs/DANE_METHODS.md)

The input must contain census population, births, and the selected death sources for
the starting year. For stochastic runs, `{dist}` and `{i}` distinguish distributions
and draws in output labels. The command-line `draws` argument selects this mode even
when the YAML specifies `no_draws`.

With `maintenance.clean_run: true`, choose a results directory containing only
PyCCM outputs. The program checks for conflicts with inputs and unrelated files
before running and checks the location again before cleanup.

---

## Parameter sweeps & parallelism

PyCCM builds a **Cartesian grid** over the configured ranges:

- `fertility.default_tfr_target_range`
- `mortality.improvement_total_range`
- `mortality.ma_window_range`

Each grid point runs every configured task. Larger sweeps and draw ensembles can run whole scenarios in parallel. For a single scenario or a small sweep with many departments, workers project departments in parallel within each year. The national calculation then finishes before the next year starts.

- Total scenarios = `#grid_points × #tasks`
- The progress bar counts department and national steps across all scenarios, death sources and years.
- CSV and Parquet rows follow the configured scenario order regardless of which worker finishes first. Draws retain their label-based seeds.

Set worker count in `config.yaml`:

```yaml
parallel:
  processes: 4
```

> Tip: On heavy runs, start with smaller ranges to validate I/O and shapes.

---

## Inputs & expected files

Place these (optional but recommended) under `data/` or point via `paths`:

- **Mortality improvements** (per DPTO; optional):  
  `mortality_improvements.csv` with columns like:
  - `DPTO_NOMBRE`
  - `improvement_total` (fraction or %)
  - `convergence_years`, `kind` (`exp`/`logistic`), `converge_frac`, `mid_frac`, `steepness`
- **Target TFRs** (per DPTO; optional):  
  `target_tfrs.csv` (see `fertility.default_tfr_target` for global fallback)
- **Midpoint weights** (optional):  
  `midpoints.csv` with `DPTO_NOMBRE` → EEVV weight in `[0,1]`

Raw population/migration/defunction data are loaded via `data_loaders.load_all_data` from `paths.data_dir`.

---

## Outputs

All consolidated results are written to `results_dir`:

- `all_lifetables.{csv,parquet}`
- `all_asfr.{csv,parquet}`
- `all_leslie_matrices.{csv,parquet}`
- `all_projections.{csv,parquet}`

During the run, scenarios may write to `_scenarios/<name>/` and are aggregated at the end.

---

## Troubleshooting

- **“Life tables not initialized before projection.”**  
  Ensure deaths exist for the relevant `death_choice` **and** year used to build life tables:
  - `EEVV`: requires deaths up to `projections.last_observed_year_by_death.EEVV`
  - `censo_2018` & `midpoint`: require deaths at `projections.start_year`
- **0 scenarios detected**  
  Check that ranges produce at least one value each (inclusive step logic) and `runs.no_draws_tasks` isn’t empty.
- **Slow runs**  
  Reduce range sizes, restrict `DEATH_CHOICES`, or increase `parallel.processes`.
- **Missing input CSVs**  
  You’ll see warnings; the pipeline falls back to YAML defaults.
 
---

## Testing/Documentation Quick Links

**Documentations:**
- [docs/README.md](docs/README.md) - Complete documentation index
- [TESTING_SUMMARY_QUICK.md](docs/tests/TESTING_SUMMARY_QUICK.md) - 1-page executive summary
- [DOCUMENTATION_INDEX.md](docs/DOCUMENTATION_INDEX.md) - Central navigation hub

**For Developers/QA:**
- [COMPREHENSIVE_TESTING_REPORT.md](docs/tests/COMPREHENSIVE_TESTING_REPORT.md) - Full test analysis (25K words)
- [docs/tests/README.md](docs/tests/README.md) - Test suite navigation
- Run tests: `pytest tests/ -v`

**For Demographers:**
- Module assessments in `docs/modules/[module]/DEMOGRAPHIC_ASSESSMENT_*.md`


**Quality Assurance:**
- **211 tests** (100% passing)
- **Python 3.7-3.11** compatibility verified

---
## Citation

If this work supports your research, please cite the repo:

```
@software{PyCCM,
  title = {PyCCM: Population projection pipeline with joint parameter sweeps},
  author = {Rahal, C., Jaramillo, J. and Yan, J.},
  year = {2025},
  url = {https://github.com/crahal/PyCCM}
}
```

---

## License

This project is licensed under the **GNU GENERAL PUBLIC LICENSE**. See [LICENSE](LICENSE).

---

### Notes on badges

- Replace `your-org` with your actual GitHub org/user.
- Ensure `actions/workflows/ci.yml` exists for the CI badge.
- Configure Codecov (or remove the coverage badge) if not in use.
