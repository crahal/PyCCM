# ------------------------------------------------------------------------------
# Population projection pipeline (UNABRIDGED default) with JOINT parameter sweeps.
# - Joint sweep (Cartesian product) over:
#     * fertility.default_tfr_target_range  (start/stop/step)
#     * mortality.improvement_total_range   (start/stop/step)
#     * mortality.ma_window_range           (start/stop/step)
# - Concatenates outputs into ONE file per type in results_dir:
#     * all_lifetables.{csv,parquet}
#     * all_asfr.{csv,parquet}
#     * all_leslie_matrices.{csv,parquet}
#     * all_projections.{csv,parquet}
# - Single global TQDM progress bar; no nested bars.
# - Publish all outputs after every job succeeds, honoring maintenance.clean_run.
# - Intermediate per-scenario file I/O is suppressed during the sweep;
#   only the final concatenated outputs are written.
# ------------------------------------------------------------------------------


from __future__ import annotations
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from functools import cache, partial
from itertools import product
from typing import Callable, NamedTuple
import argparse
import os
import sys
import zlib
import numpy as np
import pandas as pd
from tqdm import tqdm

from config_paths import validate_config_paths
from config_validation import ConfigError
from projection_config import validate_projection_inputs
from scenario_config import sweep_values
from mortality import make_lifetable
from fertility import compute_asfr, get_target_params
from projections import make_projections
from migration import allocate_net_migration
from projection_output import ProjectionOutput
from data_loaders import (
    load_all_data,
    correct_valor_for_omission,
    allocate_and_drop_missing_age,
    _load_config,
)
from helpers import (
    _single_year_bins, _widths_from_index,
    get_midpoint_weights, _tfr_from_asfr_df, _normalize_weights_to,
    _smooth_tfr, fill_missing_age_bins, _ridx, _collapse_defunciones_01_24_to_04,
)
from abridger import (
    unabridge_all,
    harmonize_abridged_inputs, harmonize_migration_to_90plus, harmonize_conteos_to_90plus,
)

# ------------------------------- Config loading -------------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIG_PATH = os.path.join(ROOT_DIR, "config.yaml")
cli_run_mode = None
if __name__ in ("__main__", "__mp_main__"):
    parser = argparse.ArgumentParser(description="Run the PyCCM population projections.")
    parser.add_argument("run_mode", nargs="?", choices=["draws"], help="override the configured run mode")
    parser.add_argument("--config", metavar="FILE", help="use this YAML configuration file")
    args = parser.parse_args()
    cli_run_mode = args.run_mode
    if args.config is not None:
        CONFIG_PATH = os.path.abspath(args.config)
        if not os.path.isfile(CONFIG_PATH):
            parser.error(f"configuration file does not exist: {CONFIG_PATH}")
try:
    CFG, PATHS = _load_config(ROOT_DIR, CONFIG_PATH, run_mode=cli_run_mode)
except ConfigError as exc:
    if __name__ == "__main__":
        raise SystemExit(str(exc)) from None
    raise
# Main process PID for logging guard
_MAIN_PID = os.getpid() if __name__ == "__main__" else None

# Diagnostics
PRINT_TARGET_CSV = bool(CFG.get("diagnostics", {}).get("print_target_csv", True))
DEBUG_MORT = bool(CFG.get("diagnostics", {}).get("mortality_improvements_debug", False))

# Projections config
PROJ = CFG["projections"]
SURVIVAL_METHOD = PROJ["survival_method"]
START_YEAR = int(PROJ["start_year"])
END_YEAR = int(PROJ["end_year"])
DEATH_CHOICES = list(PROJ["death_choices"])
LAST_OBS_YEAR = dict(PROJ["last_observed_year_by_death"])
FLOWS_LATEST_YEAR = int(PROJ["flows_latest_year"])

# Fertility config
FERT = CFG["fertility"]
DEFAULT_TFR_TARGET = float(FERT["default_tfr_target"])
CONV_YEARS = int(FERT["convergence_years"])
SMOOTHER = FERT["smoother"]
SMOOTH_KIND = SMOOTHER.get("kind", "exp")
SMOOTH_KW = (
    {"converge_frac": float(SMOOTHER.get("converge_frac", 0.99))}
    if SMOOTH_KIND == "exp"
    else {
        "mid_frac": float(SMOOTHER["logistic"].get("mid_frac", 0.5)),
        "steepness": (SMOOTHER["logistic"].get("steepness", None)),
    }
)

# Mortality base config (YAML defaults)
MORT_YAML = CFG.get("mortality", {})
MORT_USE_MA_DEFAULT = bool(MORT_YAML.get("use_ma", True))
MORT_MA_WINDOW_DEFAULT = int(MORT_YAML.get("ma_window", 5))
MORT_IMPROV_TOTAL_DEFAULT = float(MORT_YAML.get("improvement_total", 0.10))  # 10% long-run reduction
MORT_CONV_YEARS_DEFAULT = int(MORT_YAML.get("convergence_years", 50))
MORT_SMOOTHER_DEFAULT = MORT_YAML.get("smoother", {"kind": "exp", "converge_frac": 0.99})

# Midpoint weight default
DEFAULT_MIDPOINT = float(CFG.get("midpoints", {}).get("default_eevv_weight", 0.5))

# Filenames
FILENAMES = CFG.get("filenames", {})
LT_NAME_M = FILENAMES.get("lt_M", "lt_M_t.csv")
LT_NAME_F = FILENAMES.get("lt_F", "lt_F_t.csv")
LT_NAME_T = FILENAMES.get("lt_T", "lt_T_t.csv")

# ------------------------------ Age scaffolding ------------------------------
UNABR = CFG["unabridging"]["enabled"]
STEP_YEARS = PROJ["step_years"]
PERIOD_YEARS = PROJ["period_years"]
if UNABR:
    EXPECTED_BINS = _single_year_bins()
    EDAD_ORDER = EXPECTED_BINS[:]
    if os.getpid() == _MAIN_PID:
        print("[pipeline] UNABRIDGED mode: single-year ages & annual projections.")
else:
    EXPECTED_BINS = CFG["age_bins"]["expected_bins"]
    EDAD_ORDER = CFG["age_bins"]["order"]
    if os.getpid() == _MAIN_PID:
        print(f"[pipeline] ABRIDGED mode: {STEP_YEARS}-year ages & projections every {STEP_YEARS} years.")

# ---------------- Mortality improvements: CSV reader & parameter merge ----------------
def _coerce_percent_any(x):
    if x is None:
        return None
    try:
        s = str(x).strip()
        if s == "" or s.lower() == "nan":
            return None
        if s.endswith("%"):
            v = float(s.strip("%").strip()) / 100.0
        else:
            v = float(s)
            if v > 1.0:
                v = v / 100.0
        if v < 0:
            return None
        return float(min(v, 0.999999))
    except Exception:
        return None

def _coerce_float(x):
    try:
        if x is None:
            return None
        s = str(x).strip()
        if s == "" or s.lower() == "nan":
            return None
        return float(s)
    except Exception:
        return None

def _coerce_int_pos(x):
    try:
        v = int(float(x))
        return v if v > 0 else None
    except Exception:
        return None

def _read_mortality_improvements_csv(path_csv: str | None) -> dict[str, dict]:
    """
    Read per-DPTO mortality improvement parameters from CSV.
    SILENT: does not print. Presence/absence is reported by _load_supplementaries().
    """
    params_by_dpto: dict[str, dict] = {}
    csv_path = path_csv or PATHS.get("mortality_improvements_csv")
    if not csv_path or not os.path.exists(csv_path):
        return params_by_dpto

    df = pd.read_csv(csv_path)
    if df.empty:
        return params_by_dpto

    l2o = {c.lower(): c for c in df.columns}
    if "dpto_nombre" not in l2o:
        raise ValueError(f"[mortality] CSV must include DPTO_NOMBRE column: {csv_path}")
    dpto_col = l2o["dpto_nombre"]

    imp_candidates = ["improvement_total", "improvement", "percent", "pct"]
    imp_col = None
    for c in imp_candidates:
        if c in l2o:
            imp_col = l2o[c]
            break
    if imp_col is None:
        for col in df.columns:
            if col == dpto_col:
                continue
            samp = df[col].head(8).tolist()
            if any(_coerce_percent_any(v) is not None for v in samp):
                imp_col = col
                break

    conv_col   = l2o.get("convergence_years")
    kind_col   = l2o.get("kind")
    cfrac_col  = l2o.get("converge_frac")
    mid_col    = l2o.get("mid_frac")
    steep_col  = l2o.get("steepness")

    for _, row in df.iterrows():
        dpto = str(row[dpto_col]).strip()
        if not dpto:
            continue
        rec: dict = {}
        if imp_col is not None and imp_col in row:
            imp = _coerce_percent_any(row.get(imp_col))
            if imp is not None:
                rec["improvement_total"] = imp
        if conv_col is not None and conv_col in row:
            cy = _coerce_int_pos(row.get(conv_col))
            if cy is not None:
                rec["convergence_years"] = cy
        if kind_col is not None and conv_col in row or kind_col in row:
            k = row.get(kind_col)
            if isinstance(k, str) and k.strip():
                rec["kind"] = k.strip().lower()
        if cfrac_col is not None and cfrac_col in row:
            cf = _coerce_float(row.get(cfrac_col))
            if cf is not None:
                rec["converge_frac"] = float(np.clip(cf, 1e-6, 0.999999))
        if mid_col is not None and mid_col in row:
            mf = _coerce_float(row.get(mid_col))
            if mf is not None:
                rec["mid_frac"] = mf
        if steep_col is not None and steep_col in row:
            st = _coerce_float(row.get(steep_col))
            if st is not None:
                rec["steepness"] = st
        if rec:
            params_by_dpto[dpto] = rec
    return params_by_dpto

# Load CSV once at module import (silent)
MORT_PARAMS_BY_DPTO = _read_mortality_improvements_csv(PATHS.get("mortality_improvements_csv"))

def _params_for_dpto(dpto_name: str) -> dict:
    p = MORT_PARAMS_BY_DPTO.get(dpto_name, {})
    return {
        "improvement_total": p.get("improvement_total", MORT_IMPROV_TOTAL_DEFAULT),
        "convergence_years": p.get("convergence_years", MORT_CONV_YEARS_DEFAULT),
        "kind": p.get("kind", (MORT_SMOOTHER_DEFAULT or {}).get("kind", "exp")),
        "converge_frac": p.get("converge_frac", (MORT_SMOOTHER_DEFAULT or {}).get("converge_frac", 0.99)),
        "mid_frac": p.get("mid_frac", ((MORT_SMOOTHER_DEFAULT or {}).get("logistic", {}) or {}).get("mid_frac", 0.5)),
        "steepness": p.get("steepness", ((MORT_SMOOTHER_DEFAULT or {}).get("logistic", {}) or {}).get("steepness", None)),
        "use_ma": p.get("use_ma", MORT_USE_MA_DEFAULT),
        "ma_window": p.get("ma_window", MORT_MA_WINDOW_DEFAULT),
    }

def _mortality_factor_for_year(year: int, dpto_name: str) -> float:
    par = _params_for_dpto(dpto_name)
    t = max(0, int(year) - int(START_YEAR))
    if t <= 0:
        return 1.0
    total = float(np.clip(par["improvement_total"], 0.0, 0.999999))
    if total <= 0.0:
        return 1.0
    G = -np.log(1.0 - total)
    conv = max(int(par["convergence_years"]), 1)
    kind = str(par["kind"]).lower() if par.get("kind") else "exp"
    if kind == "exp":
        converge_frac = float(np.clip(par.get("converge_frac", 0.99), 1e-6, 0.999999))
        kappa = -np.log(1.0 - converge_frac) / conv
        S_t = 1.0 - np.exp(-kappa * t)
    elif kind == "logistic":
        mid_frac = float(par.get("mid_frac", 0.5))
        steep = par.get("steepness", None)
        if steep is None:
            target = 0.99
            denom = max(conv * (1.0 - mid_frac), 1e-6)
            steep = -np.log(1.0/target - 1.0) / denom
        s = float(steep)
        x = (t / conv) - mid_frac
        S_t = 1.0 / (1.0 + np.exp(-s * x))
    else:
        S_t = 0.0
    S_t = float(np.clip(S_t, 0.0, 1.0))
    effective = G * S_t
    return float(np.exp(-effective))


# ---------------------- Supplementary inputs (loaded once) ---------------------
def _load_supplementaries(paths: dict, *, default_midpoint: float) -> dict:
    out = {"targets": None, "target_conv_years": None, "midpoint_weights": {}}

    mort_path = paths.get("mortality_improvements_csv")
    if mort_path and os.path.exists(mort_path) and os.path.getsize(mort_path) > 0 and len(MORT_PARAMS_BY_DPTO) > 0:
        if os.getpid() == _MAIN_PID:
            sys.stdout.write(f"[mortality] mortality_improvements.csv present at {mort_path}: {len(MORT_PARAMS_BY_DPTO)} DPTO rows loaded.\n")
    elif mort_path and os.getpid() == _MAIN_PID:
        sys.stdout.write(f"[mortality] No mortality_improvements CSV found (expected at {mort_path}). Using YAML defaults only.\n")

    tfr_path = paths.get("target_tfr_csv")
    if tfr_path and os.path.exists(tfr_path) and os.path.getsize(tfr_path) > 0:
        targets, conv_years = get_target_params(tfr_path)
        out["targets"] = targets
        out["target_conv_years"] = conv_years if conv_years else {}
        n_conv = len(conv_years) if conv_years else 0
        if os.getpid() == _MAIN_PID:
            sys.stdout.write(f"[fertility] target_tfr_csv present at {tfr_path}: {len(targets)} targets; custom convergence years for {n_conv} DPTO(s).\n")
    elif tfr_path and os.getpid() == _MAIN_PID:
        sys.stdout.write(f"[fertility] No target_tfr_csv found (expected at {tfr_path}). Defaulting to global target & YAML convergence years.\n")

    mid_path = paths.get("midpoints_csv")
    if mid_path and os.path.exists(mid_path) and os.path.getsize(mid_path) > 0:
        try:
            out["midpoint_weights"] = get_midpoint_weights(mid_path)
            if os.getpid() == _MAIN_PID:
                print(f"[midpoint] midpoints_csv present at {mid_path}: {len(out['midpoint_weights'])} DPTO weights loaded; "
                      f"default {default_midpoint} used for others.")
        except Exception as e:
            if os.getpid() == _MAIN_PID:
                print(f"[midpoint] Warning: failed to read midpoints_csv ({e}); default {default_midpoint} will be used for all DPTOs.")
            out["midpoint_weights"] = {}
    elif mid_path and os.getpid() == _MAIN_PID:
        sys.stdout.write(f"[midpoint] No midpoints_csv found (expected at {mid_path}); using default EEVV weight = {default_midpoint} for all DPTOs.\n")
    return out

SUPP = _load_supplementaries(PATHS, default_midpoint=DEFAULT_MIDPOINT)

# Inputs to a department step contain only the age profiles needed for this year.
class BySex(NamedTuple):
    male: pd.Series
    female: pd.Series


class Observations(NamedTuple):
    births: BySex
    deaths: BySex


class FertilityBaseline(NamedTuple):
    year: int
    tfr: float
    weights: pd.Series


@dataclass
class UnitStep:
    department: str
    year: int
    death_choice: str
    observations: Observations
    population: BySex
    interval_migration: BySex
    life_tables: tuple | None
    fertility: FertilityBaseline | None
    national_fertility: FertilityBaseline | None
    target: float | Callable
    convergence_years: int
    mortality_factor: float
    use_ma: bool
    ma_window: int


class UnitResult(NamedTuple):
    male: pd.DataFrame
    female: pd.DataFrame
    total: pd.DataFrame
    life_tables: tuple
    fertility: FertilityBaseline
    lifetable_output: pd.DataFrame | None
    asfr_output: pd.DataFrame
    leslie_output: pd.DataFrame | None


def _by_sex(frame):
    return BySex(*(frame.loc[frame["SEXO"] == sex].groupby("EDAD")["VALOR_corrected"].sum()
                   for sex in (1, 2)))


def _project_unit(task: UnitStep) -> UnitResult:
    """Project one unit from the preceding year's state. There is no worker-local history."""
    DPTO, year, death_choice = task.department, task.year, task.death_choice
    edad_order = EDAD_ORDER
    conteos_all_M_n_t, conteos_all_F_n_t = task.observations.births
    conteos_all_M_d_t, conteos_all_F_d_t = task.observations.deaths

    net_M, net_F = task.interval_migration
    # Observed mortality must distinguish an empty cohort from positive exposure.
    population_floor = 0.0 if SURVIVAL_METHOD == "person_years" else 1e-9
    conteos_all_M_p_t = (task.population.male + (net_M / 2.0)).clip(lower=population_floor)
    conteos_all_F_p_t = (task.population.female + (net_F / 2.0)).clip(lower=population_floor)
    life_tables = task.life_tables
    lifetable_output = None
    leslie_output = None
    deaths_sum = float(conteos_all_M_d_t.sum() + conteos_all_F_d_t.sum())
    rebuild_lt_this_year = (
        (death_choice == "EEVV" and (year <= LAST_OBS_YEAR["EEVV"]) and deaths_sum > 0.0)
        or (death_choice in ("censo_2018", "midpoint") and year == START_YEAR and deaths_sum > 0.0)
    )

    if rebuild_lt_this_year:
        exp_M = fill_missing_age_bins(conteos_all_M_p_t, edad_order)
        exp_F = fill_missing_age_bins(conteos_all_F_p_t, edad_order)
        deaths_M = fill_missing_age_bins(conteos_all_M_d_t, edad_order)
        deaths_F = fill_missing_age_bins(conteos_all_F_d_t, edad_order)
        open_method = "observed" if SURVIVAL_METHOD == "person_years" else "legacy"
        lt_M_t = make_lifetable(
            deaths_M.index,
            exp_M,
            deaths_M,
            use_ma=task.use_ma,
            ma_window=task.ma_window,
            open_interval_method=open_method,
        )
        lt_F_t = make_lifetable(
            deaths_F.index,
            exp_F,
            deaths_F,
            use_ma=task.use_ma,
            ma_window=task.ma_window,
            open_interval_method=open_method,
        )
        if open_method == "observed":
            # make_lifetable checks paired deaths and exposure before summing
            # repeated ages. Keep each sex's pair intact until then.
            total_ages = deaths_M.index.append(deaths_F.index)
            total_exposure = np.concatenate((exp_M, exp_F))
            total_deaths = np.concatenate((deaths_M, deaths_F))
        else:
            total_ages, total_exposure, total_deaths = deaths_M.index, exp_M + exp_F, deaths_M + deaths_F
        lt_T_t = make_lifetable(
            total_ages,
            total_exposure,
            total_deaths,
            use_ma=task.use_ma,
            ma_window=task.ma_window,
            open_interval_method=open_method,
        )
        if lt_M_t is not None and lt_F_t is not None and lt_T_t is not None:
            life_tables = (lt_F_t, lt_M_t)
            # Store lifetables for every year we rebuild them (not just start year)
            lt_M_df = lt_M_t.reset_index(); lt_M_df["Sex"] = "M"
            lt_F_df = lt_F_t.reset_index(); lt_F_df["Sex"] = "F"
            lt_T_df = lt_T_t.reset_index(); lt_T_df["Sex"] = "T"
            lt_df_all = pd.concat([lt_M_df, lt_F_df, lt_T_df], ignore_index=True)
            lt_df_all["DPTO_NOMBRE"] = DPTO
            lt_df_all["death_choice"] = death_choice
            lt_df_all["year"] = year
            lifetable_output = lt_df_all

    cutoff = LAST_OBS_YEAR.get(death_choice, START_YEAR)
    key = (DPTO, death_choice)

    # A birth recorded for one sex still contributes if the other sex has
    # no row for that maternal age.
    births_by_age = conteos_all_F_n_t.add(conteos_all_M_n_t, fill_value=0)
    asfr_df = compute_asfr(births_by_age.index, conteos_all_F_p_t, births_by_age).astype(float)

    if year <= cutoff:
        TFR0 = _tfr_from_asfr_df(asfr_df)
        if not np.isfinite(TFR0) or TFR0 <= 0.0:
            prior = task.fertility or task.national_fertility
            if prior is None:
                raise ValueError(f"No usable ASFR for {key} in year {year} and no prior weights available.")
            w_norm = _normalize_weights_to(asfr_df.index, prior.weights)
            asfr_df["asfr"] = (w_norm * prior.tfr).astype(float)
            TFR0 = _tfr_from_asfr_df(asfr_df)

        w = asfr_df["asfr"] / TFR0
        fertility = FertilityBaseline(year, TFR0, w)
        asfr = asfr_df
    else:
        fertility = task.fertility
        if fertility is None:
            raise KeyError(f"No baseline ASFR weights stored for {key}; did you process year {cutoff} first?")
        w = fertility.weights
        target = task.target(asfr_df.index) if callable(task.target) else task.target
        TFR_t = _smooth_tfr(
            fertility.tfr, target, task.convergence_years, year - fertility.year, kind=SMOOTH_KIND, **SMOOTH_KW,
        )

        proj_df = asfr_df.copy()
        proj_df["population"] = np.nan
        proj_df["births"] = np.nan
        w_norm = _normalize_weights_to(proj_df.index, w)
        proj_df["asfr"] = (w_norm * TFR_t).astype(float)

        widths = _widths_from_index(proj_df.index)
        chk = float(np.sum(proj_df["asfr"].values * widths))
        if not np.isfinite(chk) or abs(chk - TFR_t) > 1e-6:
            raise AssertionError(f"Normalization failed for {key} year {year}: {chk} vs {TFR_t}")
        asfr = proj_df

    asfr_out = asfr.reset_index().rename(columns={"index": "EDAD"})
    asfr_out["DPTO_NOMBRE"] = DPTO
    asfr_out["Sex"] = "F"
    asfr_out["death_choice"] = death_choice
    asfr_out["year"] = year

    if life_tables is None:
        raise RuntimeError(f"No observed life table for {DPTO} ({death_choice}) by {year}.")
    lt_F_t, lt_M_t = life_tables

    mort_factor = task.mortality_factor
    mort_improv_scalar = float(np.clip(1.0 - mort_factor, 0.0, 0.999999))

    L_MM, L_MF, L_FF, age_structures_df_M, age_structures_df_F, age_structures_df_T = make_projections(
        net_F, net_M, len(lt_F_t) - 1, 1, 2,
        _ridx(conteos_all_M_n_t, edad_order), _ridx(conteos_all_F_n_t, edad_order),
        lt_F_t, lt_M_t,
        _ridx(conteos_all_F_p_t, edad_order), _ridx(conteos_all_M_p_t, edad_order),
        asfr, 100000, year, DPTO, death_choice=death_choice,
        mort_improv_F=mort_improv_scalar, mort_improv_M=mort_improv_scalar,
        survival_method=SURVIVAL_METHOD,
    )

    if year + STEP_YEARS > END_YEAR and DPTO == "total_nacional":
        k = L_FF.shape[0]
        ages = EDAD_ORDER
        df_L_FF = pd.DataFrame({
            "row_EDAD": np.repeat(ages, k),
            "col_EDAD": np.tile(ages, k),
            "value": L_FF.flatten()
        }); df_L_FF["matrix_type"] = "L_FF"
        df_L_MF = pd.DataFrame({
            "row_EDAD": np.repeat(ages, k),
            "col_EDAD": np.tile(ages, k),
            "value": L_MF.flatten()
        }); df_L_MF["matrix_type"] = "L_MF"
        df_L_MM = pd.DataFrame({
            "row_EDAD": np.repeat(ages, k),
            "col_EDAD": np.tile(ages, k),
            "value": L_MM.flatten()
        }); df_L_MM["matrix_type"] = "L_MM"
        df_L = pd.concat([df_L_FF, df_L_MF, df_L_MM], ignore_index=True)
        df_L["DPTO_NOMBRE"] = DPTO
        df_L["death_choice"] = death_choice
        df_L["year"] = year
        leslie_output = df_L

    return UnitResult(age_structures_df_M, age_structures_df_F, age_structures_df_T,
                      life_tables, fertility, lifetable_output, asfr_out, leslie_output)


def _project_scenario(conteos, emi, imi, sample_type, distribution=None, draw=None,
                      supp=None, *, department_pool=None, workers=1, progress=None):
    """Finish departments, then the national projection, before advancing a year."""
    supp = supp or {}
    targets = supp.get("targets")
    if targets is not None:
        parsed = {unit: _coerce_float(value) for unit, value in targets.items()}
        targets = {unit: value for unit, value in parsed.items() if value is not None and np.isfinite(value)}
    convergence = {}
    for unit, value in (supp.get("target_conv_years") or {}).items():
        try:
            years = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if years > 0:
            convergence[unit] = years
    midpoints = {unit: _coerce_float(value) for unit, value in (supp.get("midpoint_weights") or {}).items()}
    scenario = str(draw if distribution is not None and draw else sample_type).removesuffix("_omissions")
    national = "total_nacional"
    units = list(conteos["DPTO_NOMBRE"].unique()) + [national]
    departments = [unit for unit in units if unit != national]
    # Some inputs include an explicit national series. The model processes
    # the national calculation at its input position and again at the end.
    batches = []
    batch = []
    for unit in units:
        if unit == national:
            batches.append(batch)
            batch = []
        else:
            batch.append(unit)
    counts = {unit: rows for unit, rows in conteos.groupby("DPTO_NOMBRE", sort=False, observed=True)}
    counts[national] = conteos.loc[conteos["DPTO_NOMBRE"] != national]
    census = counts[national].loc[(counts[national]["VARIABLE"] == "poblacion_total")
                                  & (counts[national]["FUENTE"] == "censo_2018")
                                  & (counts[national]["ANO"] == START_YEAR)]
    initial = {unit: _by_sex(rows) for unit, rows in census.groupby("DPTO_NOMBRE", sort=False, observed=True)}
    initial[national] = _by_sex(census)
    empty_population = _by_sex(census.iloc[:0])

    @cache
    def observations(unit, choice, observed_year):
        rows = counts[unit]
        rows = rows.loc[rows["ANO"] == observed_year]
        births = rows.loc[(rows["VARIABLE"] == "nacimientos") & (rows["FUENTE"] == "EEVV")]
        deaths = rows.loc[rows["VARIABLE"] == "defunciones"]
        if choice == "midpoint":
            keys = ["DPTO_NOMBRE", "SEXO", "EDAD", "ANO", "VARIABLE"]
            deaths = pd.merge(deaths.loc[deaths["FUENTE"] == "EEVV"], deaths.loc[deaths["FUENTE"] == "censo_2018"],
                              on=keys, suffixes=("_EEVV", "_censo"))
            weight = deaths["DPTO_NOMBRE"].map(midpoints).astype(float).clip(0.0, 1.0).fillna(DEFAULT_MIDPOINT)
            deaths["VALOR_corrected"] = (weight * deaths["VALOR_corrected_EEVV"]
                                         + (1.0 - weight) * deaths["VALOR_corrected_censo"])
        else:
            deaths = deaths.loc[deaths["FUENTE"] == choice]
        return Observations(_by_sex(births), _by_sex(deaths))

    @cache
    def annual_migration(flows_year):
        def by_age(frame, sex):
            rows = frame.loc[(frame["ANO"] == flows_year) & (frame["SEXO"] == sex)]
            return rows.groupby("EDAD")["VALOR"].sum().reindex(EDAD_ORDER, fill_value=0)
        return BySex(*(by_age(imi, sex) - by_age(emi, sex) for sex in (1, 2)))

    def weighted_target(exposures, ages):
        by_department = exposures.loc[exposures["EDAD"].isin(pd.Index(ages).astype(str))]
        weights = by_department.groupby("DPTO_NOMBRE")["VALOR_corrected"].sum().fillna(0.0)
        total = float(weights.sum())
        if not np.isfinite(total) or total <= 0:
            return float(np.mean([unit_targets[unit] for unit in departments]))
        # Preserve the model's department order and scalar accumulation.
        result = 0.0
        for unit in departments:
            result += (float(weights.get(unit, 0.0)) / total) * unit_targets[unit]
        return result

    unit_targets = {unit: (targets or {}).get(unit, DEFAULT_TFR_TARGET) for unit in units}
    mort_params = {unit: _params_for_dpto(unit) for unit in units}
    output = {kind: [] for kind in ("lifetables", "asfr", "projections", "leslie")}
    for choice in DEATH_CHOICES:
        previous = {}
        projection_frames = {sex: [] for sex in ("F", "M", "T")}
        for year in range(START_YEAR, END_YEAR + 1, STEP_YEARS):
            observed_year = min(year, LAST_OBS_YEAR["EEVV"]) if choice == "EEVV" else START_YEAR
            latest_national = previous.get(national)
            flow = annual_migration(min(year, FLOWS_LATEST_YEAR))
            if SURVIVAL_METHOD == "person_years":
                for next_year in range(year + 1, year + PERIOD_YEARS):
                    annual = annual_migration(min(next_year, FLOWS_LATEST_YEAR))
                    flow = BySex(flow.male + annual.male, flow.female + annual.female)

            populations = {}
            for unit in departments + [national]:
                prior = previous.get(unit)
                population = (initial.get(unit, empty_population) if prior is None else
                              BySex(*(frame.groupby("EDAD")["VALOR_corrected"].sum()
                                      for frame in (prior.male, prior.female))))
                populations[unit] = BySex(*(_ridx(values, EDAD_ORDER) for values in population))
            # Allocate each national flow across the actual departmental cohorts.
            # National and summed departmental population can evolve differently.
            department_flows = []
            for sex_index, profile in enumerate(flow):
                exposures = pd.DataFrame({d: populations[d][sex_index] for d in departments}, index=EDAD_ORDER)
                department_flows.append(allocate_net_migration(profile, exposures))

            def step(unit):
                prior = latest_national if unit == national else previous.get(unit)
                target = unit_targets[unit]
                if (unit == national and targets is not None and national not in targets
                        and year > LAST_OBS_YEAR.get(choice, START_YEAR)):
                    exposures = (census.loc[census["SEXO"] == 2] if choice != "EEVV" else
                                 pd.concat([previous[d].female for d in departments], ignore_index=True))
                    target = partial(weighted_target, exposures)
                assigned_flow = flow if unit == national else BySex(*(df[unit] for df in department_flows))
                if SURVIVAL_METHOD == "survivorship" and PERIOD_YEARS > 1:
                    # Historically each department repeats its assigned first-year flow.
                    assigned_flow = BySex(*(profile * PERIOD_YEARS for profile in assigned_flow))
                return UnitStep(
                    department=unit, year=year, death_choice=choice,
                    observations=observations(unit, choice, observed_year),
                    population=populations[unit],
                    interval_migration=assigned_flow,
                    life_tables=prior.life_tables if prior else None,
                    fertility=prior.fertility if prior else None,
                    national_fertility=latest_national.fertility if latest_national else None,
                    target=target, convergence_years=convergence.get(unit, CONV_YEARS),
                    mortality_factor=_mortality_factor_for_year(year, unit),
                    use_ma=mort_params[unit]["use_ma"], ma_window=mort_params[unit]["ma_window"],
                )

            results = []
            national_results = []
            for batch in batches:
                tasks = [step(unit) for unit in batch]
                if department_pool is None:
                    results.extend(map(_project_unit, tasks))
                else:
                    chunksize = max(1, len(tasks) // (2 * workers))
                    results.extend(department_pool.map(_project_unit, tasks, chunksize=chunksize))
                latest_national = _project_unit(step(national))
                results.append(latest_national)
                national_results.append(latest_national)
            previous = dict(zip(units, results))
            if len(national_results) > 1:
                # Next year's national exposure uses every national row
                # emitted at the preceding step.
                previous[national] = latest_national._replace(
                    male=pd.concat([r.male for r in national_results], ignore_index=True),
                    female=pd.concat([r.female for r in national_results], ignore_index=True),
                )
            for result in results:
                if result.lifetable_output is not None:
                    output["lifetables"].append(result.lifetable_output)
                output["asfr"].append(result.asfr_output)
                if result.leslie_output is not None:
                    output["leslie"].append(result.leslie_output)
                projection_frames["F"].append(result.female)
                projection_frames["M"].append(result.male)
                projection_frames["T"].append(result.total)
            if progress is not None:
                progress.update(len(units))

        for sex, frames in projection_frames.items():
            frame = pd.concat(frames, ignore_index=True)
            frame["Sex"] = sex
            output["projections"].append(frame)

    result = {}
    for kind, frames in output.items():
        if frames:
            frame = pd.concat(frames, ignore_index=True)
            frame["scenario"] = scenario
            frame["default_tfr_target"] = float(DEFAULT_TFR_TARGET)
            frame["improvement_total"] = float(MORT_IMPROV_TOTAL_DEFAULT)
            frame["ma_window"] = int(MORT_MA_WINDOW_DEFAULT)
            result[kind] = frame
    return result


# Retain the notebook-facing accumulators; the CLI streams each scenario directly.
lifetable_records = []
asfr_records = []
projection_records = []
leslie_records = []


def main_wrapper(conteos, emi, imi, projection_range, sample_type, distribution=None, draw=None, supp=None):
    """Append one configured projection to the four in-memory record lists."""
    frames = _project_scenario(conteos, emi, imi, sample_type, distribution, draw, supp)
    for kind, records in (("lifetables", lifetable_records), ("asfr", asfr_records),
                          ("projections", projection_records), ("leslie", leslie_records)):
        if kind in frames:
            records.append(frames[kind])


def _prepare_inputs(conteos):
    """Allocate missing ages once for all scenarios, before drawing any random numbers."""
    subsets = []
    for variable in ("defunciones", "nacimientos", "poblacion_total"):
        rows = conteos.loc[conteos["VARIABLE"] == variable].copy()
        rows["VALOR_withmissing"] = rows["VALOR"]
        rows["VALOR_corrected"] = np.nan
        if not UNABR and STEP_YEARS >= 5 and variable == "defunciones":
            rows = _collapse_defunciones_01_24_to_04(rows)
        subsets.append(allocate_and_drop_missing_age(rows))
    return (subsets, conteos.loc[conteos["VARIABLE"] == "flujo_emigracion"].copy(),
            conteos.loc[conteos["VARIABLE"] == "flujo_inmigracion"].copy())


def _init_scenario_worker(inputs):
    global _SCENARIO_INPUTS
    _SCENARIO_INPUTS = inputs


def _run_scenario(job):
    return _execute_task(job, _SCENARIO_INPUTS)


def _execute_task(args, inputs, *, department_pool=None, workers=1, progress=None):
    sample_type, dist, label, tfr_target, mort_impr, ma_win = args
    global DEFAULT_TFR_TARGET, MORT_IMPROV_TOTAL_DEFAULT, MORT_MA_WINDOW_DEFAULT
    DEFAULT_TFR_TARGET = float(tfr_target)
    MORT_IMPROV_TOTAL_DEFAULT = float(mort_impr)
    MORT_MA_WINDOW_DEFAULT = int(ma_win)
    np.random.seed(zlib.adler32(label.encode("utf8")) & 0xFFFFFFFF)

    subsets, emi, imi = inputs
    processed_subsets = []
    for rows in subsets:
        df_var = rows.copy()
        df_var.loc[:, "VALOR_corrected"] = correct_valor_for_omission(
            df_var, sample_type, distribution=dist, valor_col="VALOR_withmissing"
        )
        processed_subsets.append(df_var)
    df = pd.concat(processed_subsets, ignore_index=True)
    SERIES_KEYS = ["DPTO_NOMBRE", "DPTO_CODIGO", "ANO", "SEXO", "VARIABLE", "FUENTE", "OMISION"]

    if UNABR:
        df = harmonize_conteos_to_90plus(df, SERIES_KEYS, value_col="VALOR_corrected")
        pop_ref = df[df["VARIABLE"] == "poblacion_total"].copy()
        emi_90 = harmonize_migration_to_90plus(
            emi, pop_ref, SERIES_KEYS, value_col="VALOR", pop_value_col="VALOR_corrected"
        )
        imi_90 = harmonize_migration_to_90plus(
            imi, pop_ref, SERIES_KEYS, value_col="VALOR", pop_value_col="VALOR_corrected"
        )
        unabridged = unabridge_all(
            df=df, emi=emi_90, imi=imi_90, series_keys=SERIES_KEYS, conteos_value_col="VALOR_corrected", ridge=1e-6,
            preserve_band_totals=CFG["unabridging"]["preserve_band_totals"],
        )
        conteos_in, emi_in, imi_in = unabridged["conteos"], unabridged["emi"], unabridged["imi"]
    else:
        conteos_in, emi_in, imi_in = harmonize_abridged_inputs(df, emi, imi, EDAD_ORDER, START_YEAR)

    return _project_scenario(conteos_in, emi_in, imi_in, label, dist, label, supp=SUPP,
                             department_pool=department_pool, workers=workers, progress=progress)


def _ordered_scenarios(pool, jobs, workers):
    """Bound completed results in memory even if an early scenario runs slowly."""
    jobs = iter(jobs)
    pending = deque()
    for _ in range(workers):
        pending.append(pool.submit(_run_scenario, next(jobs)))
    while pending:
        result = pending.popleft().result()
        job = next(jobs, None)
        if job is not None:
            pending.append(pool.submit(_run_scenario, job))
        yield result


if __name__ == "__main__":
    try:
        conteos = load_all_data(PATHS["data_dir"])["conteos"]
        validate_projection_inputs(CFG, conteos)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(f"{CONFIG_PATH}: {exc}") from None

    inputs = _prepare_inputs(conteos)

    tasks = []
    mode = CFG.get("runs", {}).get("mode", "no_draws")

    if mode == "draws":
        print("We'll be running this with draws")
        DRAWS = CFG["runs"]["draws"]
        num_draws = int(DRAWS.get("num_draws", 1000))
        dist_types = list(DRAWS.get("dist_types", ["uniform", "pert", "beta", "normal"]))
        label_pattern = str(DRAWS.get("label_pattern", "{dist}_draw_{i}"))
        for dist in dist_types:
            for i in range(num_draws):
                label = label_pattern.format(dist=dist, i=i)
                tasks.append(("draw", dist, label))
    else:
        print("We'll be running this without draws")
        NO_DRAWS_TASKS = CFG["runs"]["no_draws_tasks"]
        for t in NO_DRAWS_TASKS:
            tasks.append((t["sample_type"], t.get("distribution"), t["label"]))

    t_values = sweep_values(CFG["fertility"], "default_tfr_target", 0.02)
    m_values = sweep_values(CFG["mortality"], "improvement_total", 0.05)
    w_values = sweep_values(CFG["mortality"], "ma_window", 1)

    param_combos = list(product(t_values, m_values, w_values))

    Ndchoices = len(DEATH_CHOICES)
    Nyears = len(range(START_YEAR, END_YEAR + 1, STEP_YEARS))
    input_units = {unit for rows in inputs[0] for unit in rows["DPTO_NOMBRE"].unique()}
    Ndptos = len(input_units) + 1
    # Build job list: one job per (task, parameter combo)
    jobs = []
    for (tfr_target, mort_impr, ma_win) in param_combos:
        for task in tasks:
            jobs.append((task[0], task[1], task[2], float(tfr_target), float(mort_impr), int(ma_win)))

    # Progress counts inner iterations (death choices × years × DPTO) per job.
    steps_per_job = Ndchoices * Nyears * Ndptos
    total_steps = len(jobs) * steps_per_job

    PROCS = max(1, int(CFG.get("parallel", {}).get("processes", 1)))
    if sys.platform == "win32":
        PROCS = min(PROCS, 61)  # ProcessPoolExecutor's Windows wait-handle limit
    _GLOBAL_PBAR = tqdm(total=total_steps, desc="Projection jobs", unit="step", dynamic_ncols=True)

    clean = CFG.get("maintenance", {}).get("clean_run", False)
    try:
        with ProjectionOutput(PATHS["results_dir"], clean=clean) as output:
            scenario_workers = min(PROCS, len(jobs))
            department_workers = min(PROCS, len(input_units - {"total_nacional"}))
            # Prefer independent scenarios when they can occupy most of the pool
            # or when the geography offers fewer independent departments.
            if scenario_workers > 1 and (2 * scenario_workers > PROCS or scenario_workers > department_workers):
                with ProcessPoolExecutor(scenario_workers, initializer=_init_scenario_worker, initargs=(inputs,)) as pool:
                    for result in _ordered_scenarios(pool, jobs, scenario_workers):
                        output.append(result)
                        _GLOBAL_PBAR.update(steps_per_job)
            else:
                executor = ProcessPoolExecutor(department_workers) if department_workers > 1 else nullcontext(None)
                with executor as pool:
                    for job in jobs:
                        output.append(_execute_task(job, inputs, department_pool=pool, workers=department_workers,
                                                    progress=_GLOBAL_PBAR))
            try:
                output.publish(lambda: validate_config_paths(ROOT_DIR, CFG, PATHS, config_path=CONFIG_PATH))
            except (OSError, ValueError) as exc:
                raise SystemExit(f"{CONFIG_PATH}: {exc}") from None
    finally:
        _GLOBAL_PBAR.close()

    print(f"[output] Combined results saved in {PATHS['results_dir']}")
