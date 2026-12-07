# src/projections.py
from typing import List
import os
import re
import numpy as np
import pandas as pd


def save_projections(
    proj_F, proj_M, proj_T,
    sample_type, distribution, suffix, death_choice, year,
    results_dir  # <- REQUIRED: pass PATHS["results_dir"]
):
    """
    Save the three age-structure DataFrames to <results_dir>/projections/...
    """
    base_proj_path = os.path.join(results_dir, "projections")
    for df_struct, key in [
        (proj_F, "age_structures_df_F"),
        (proj_M, "age_structures_df_M"),
        (proj_T, "age_structures_df_T"),
    ]:
        out_path = os.path.join(base_proj_path, key, sample_type)
        if distribution:
            out_path = os.path.join(out_path, distribution)
        os.makedirs(out_path, exist_ok=True)
        df_struct.to_csv(os.path.join(out_path, f"{key}{suffix}{death_choice}.csv"), index=False)








def save_LL(
    L_MM, L_MF, L_FF,
    death_choice, DPTO, sample_type, distribution, suffix, year,
    results_dir  # <- REQUIRED: pass PATHS["results_dir"]
):
    """
    Save the Leslie submatrices to <results_dir>/projections/<death_choice>/<DPTO>/...
    """
    base_proj_path = os.path.join(results_dir, "projections", death_choice, DPTO)
    for label, mat in [("L_MM", L_MM), ("L_MF", L_MF), ("L_FF", L_FF)]:
        out_path = os.path.join(base_proj_path, sample_type)
        if distribution:
            out_path = os.path.join(out_path, distribution)
        os.makedirs(out_path, exist_ok=True)
        pd.DataFrame(mat).to_csv(os.path.join(out_path, f"{label}{suffix}{year}.csv"), index=False)








def _s_open_from_ex(step: float, e: float) -> float:
    if not np.isfinite(e) or e <= 0:
        return 0.0
    return float(np.clip(np.exp(-step / e), 0.0, 1.0))








def _hazard_from_survival(s: float, step: float) -> float:
    s = float(np.clip(s, 1e-12, 1.0))
    return -np.log(s) / step







def _person_year_survival(table, ages, step):
    """Return newborn, closed-age and pooled open-age survival for a grouped stock."""
    table_ages = table.get("age", table.index).to_numpy(dtype=float)
    if not np.array_equal(table_ages, ages):
        raise ValueError("Male and female life tables must have the same age grid")
    if "n" in table and not np.all(table["n"].iloc[:-1].to_numpy(dtype=float) == step):
        raise ValueError("Closed life-table widths must match the spacing of the age grid")
    if "Lx" not in table or "lx" not in table:
        raise ValueError("person_years survival requires Lx and lx in both life tables")
    lived = table["Lx"].to_numpy(dtype=float)
    radix = float(table["lx"].iloc[0])
    if not np.all(np.isfinite(lived)) or (lived < 0).any() or not np.isfinite(radix) or radix <= 0:
        raise ValueError("person_years survival requires finite nonnegative Lx and a positive birth radix")

    # The oldest stock combines the last closed group and the existing open group.
    # Its stationary denominator is T[open - step] = L[open - step] + L[open].
    denominator = np.r_[step * radix, lived[:-2], lived[-2] + lived[-1]]
    ratios = np.divide(lived, denominator, out=np.zeros_like(lived), where=denominator > 0)
    if ((denominator == 0) & (lived > 0)).any() or (ratios > 1 + 1e-12).any():
        raise ValueError("The supplied life table implies a person-years survival ratio above one")
    return np.minimum(ratios, 1.0)


def _survivorship_hazards(table, step, k):
    lx = table["lx"].to_numpy(dtype=float)
    if len(lx) != k:
        raise ValueError(f"'lx' length must equal n+1 = {k} for both sexes.")
    ratios = np.ones(k)
    ratios[1:] = np.divide(lx[1:], lx[:-1], out=np.zeros(k - 1), where=lx[:-1] > 0)
    ratios[-1] = _s_open_from_ex(step, float(table["ex"].iloc[-1]))
    return np.array([_hazard_from_survival(s, step) for s in ratios])


def _format_age_labels_from_lifetable_index(ages: np.ndarray, step: int) -> List[str]:
    ages = np.asarray(ages, int)
    if ages.size == 0:
        return []
    if step == 1:
        labels = [str(a) for a in ages]
        labels[-1] = f"{ages[-1]}+"
        return labels
    labels = []
    for i, a in enumerate(ages):
        if i < len(ages) - 1:
            labels.append(f"{a}-{a + step - 1}")
        else:
            labels.append(f"{a}+")
    return labels








def make_projections(
    net_F, net_M,
    n, X, fert_start_idx,
    conteos_all_2018_M_n_t,
    conteos_all_2018_F_n_t,
    lt_2018_F_t,
    lt_2018_M_t,
    conteos_all_2018_F_p_t,
    conteos_all_2018_M_p_t,
    asfr_2018,
    l0,
    year,
    DPTO,
    death_choice,
    *,
    mort_improv_F: float = 0.015,
    mort_improv_M: float = 0.015,
    survival_method: str = "survivorship",
):
    """
    Construct Leslie submatrices (FF, MF, MM) and project one step forward, returning:
      - L_MM, L_MF, L_FF
      - age_structures_df_M, age_structures_df_F, age_structures_df_T




    Notes:
      - Age-specific fertility rates apply to the matching female age groups.
        For rates with an unnamed default RangeIndex, fert_start_idx gives the
        first matrix column in the historical positional input format.
      - "survivorship" uses the historical lx ratios and terminal life expectancy.
        "person_years" uses Lx ratios for grouped stocks and sex-specific newborn survival.
        It applies annual fertility rates to mean maternal age-group populations
        over the interval, including cohorts ageing into the reproductive ages.
        Mortality improvement applies to the survival schedule of the selected method.
    """
    k = n + 1
    columns = [f"t+{i}" for i in range(X + 1)]




    L_FF = np.zeros((k, k))
    L_MF = np.zeros((k, k))
    L_MM = np.zeros((k, k))




    ages = lt_2018_F_t.get("age", lt_2018_F_t.index)
    if "lx" not in lt_2018_F_t.columns or "lx" not in lt_2018_M_t.columns:
        raise ValueError("Life tables must include an 'lx' column.")
    if survival_method == "person_years":
        base_ages = ages.to_numpy(dtype=float)
        if len(base_ages) != k:
            raise ValueError(f"Life-table length must equal n+1 = {k}.")
        if len(base_ages) < 2 or base_ages[0] != 0 or not np.isfinite(base_ages).all():
            raise ValueError("person_years survival requires finite ages from birth to an open group")
        step = float(base_ages[1])
        if not step.is_integer() or step <= 0 or not np.all(np.diff(base_ages) == step):
            raise ValueError("person_years survival requires equal whole-year widths between ages")
        survival_F = _person_year_survival(lt_2018_F_t, base_ages, step)
        survival_M = _person_year_survival(lt_2018_M_t, base_ages, step)

        totals = []
        for births in (conteos_all_2018_F_n_t, conteos_all_2018_M_n_t):
            counts = np.asarray(births, dtype=float)
            if np.isinf(counts).any() or (counts < 0).any():
                raise ValueError("Observed birth counts must be finite and nonnegative")
            totals.append(float(np.nansum(counts)))
        total_births = sum(totals)
        p_f = totals[0] / total_births if total_births > 0 else 0.5
    elif survival_method == "survivorship":
        base_ages = ages.to_numpy(dtype=int)
        if "n" in lt_2018_F_t.columns:
            step = float(lt_2018_F_t["n"].iloc[0])
        else:
            step = float(base_ages[1] - base_ages[0])
        mF_base = _survivorship_hazards(lt_2018_F_t, step, k)
        mM_base = _survivorship_hazards(lt_2018_M_t, step, k)
        srb = float(np.nansum(conteos_all_2018_M_n_t) / np.nansum(conteos_all_2018_F_n_t))
        p_f = 1.0 / (1.0 + srb) if np.isfinite(srb) and srb > 0 else 0.5
    else:
        raise ValueError("survival_method must be 'survivorship' or 'person_years'")
    p_m = 1.0 - p_f
    step_int = int(round(step))

    if hasattr(asfr_2018, "columns"):
        asfr_series = asfr_2018["asfr"]
        asfr_index = asfr_2018.get("EDAD", asfr_2018.index)
    else:
        asfr_series = asfr_2018
        asfr_index = asfr_2018.index




    def lower_age(lbl):
        m = re.search(r"\d+", str(lbl))
        if not m:
            raise ValueError(f"Cannot parse age label: {lbl!r}")
        return int(m.group(0))




    if (isinstance(asfr_index, pd.RangeIndex) and asfr_index.name is None
            and asfr_index.start == 0 and asfr_index.step == 1):
        fert_cols = np.arange(fert_start_idx, fert_start_idx + len(asfr_series))
        if fert_start_idx < 0 or fert_start_idx + len(asfr_series) > k:
            raise ValueError("Fertility columns exceed matrix dimension.")
    else:
        fert_ages = pd.Index([lower_age(label) for label in asfr_index])
        if not fert_ages.is_unique:
            raise ValueError("Fertility ages must be unique.")
        fert_cols = pd.Index(base_ages).get_indexer(fert_ages)
        if (fert_cols < 0).any():
            raise ValueError(f"Fertility ages absent from life table: {fert_ages[fert_cols < 0].tolist()}")
    interval_fertility = np.zeros(k)
    interval_fertility[fert_cols] = step * asfr_series.to_numpy(dtype=float)




    n0_F = np.asarray(conteos_all_2018_F_p_t, dtype=float).copy()
    n0_M = np.asarray(conteos_all_2018_M_p_t, dtype=float).copy()
    if survival_method == "person_years" and any(
        np.shape(values) != (k,) for values in (n0_F, n0_M, net_F, net_M)
    ):
        raise ValueError(f"Population and net migration must be one-dimensional vectors of length {k}")
    if n0_F.shape[0] != k or n0_M.shape[0] != k:
        raise ValueError(f"Initial population vectors must have length n+1 = {k}.")
    n0_F = np.nan_to_num(n0_F, nan=0.0, posinf=0.0, neginf=0.0)
    n0_M = np.nan_to_num(n0_M, nan=0.0, posinf=0.0, neginf=0.0)




    net_F = np.nan_to_num(np.asarray(net_F, float), nan=0.0, posinf=0.0, neginf=0.0)
    net_M = np.nan_to_num(np.asarray(net_M, float), nan=0.0, posinf=0.0, neginf=0.0)




    n_proj_F = [n0_F]
    n_proj_M = [n0_M]




    for t in range(1, X + 1):
        factor_F = (1.0 - float(mort_improv_F)) ** t
        factor_M = (1.0 - float(mort_improv_M)) ** t
        if survival_method == "person_years":
            # Scaling cumulative hazard by f gives S**f and preserves zero survival.
            sF_t = survival_F ** factor_F
            sM_t = survival_M ** factor_M
            newborn_F, newborn_M = sF_t[0], sM_t[0]
        else:
            sF_t = np.exp(-(mF_base * factor_F) * step)
            sM_t = np.exp(-(mM_base * factor_M) * step)
            newborn_F = newborn_M = sF_t[1] if k > 1 else 1.0

        L_FF.fill(0.0); L_MF.fill(0.0); L_MM.fill(0.0)




        for i in range(1, k):
            L_FF[i, i - 1] = sF_t[i]
            L_MM[i, i - 1] = sM_t[i]




        L_FF[-1, -1] = sF_t[-1]
        L_MM[-1, -1] = sM_t[-1]




        births_per_woman = interval_fertility
        if survival_method == "person_years":
            # L_FF still contains only female survival. Its columns identify
            # where surviving members of each starting cohort end the interval.
            births_per_woman = (interval_fertility + interval_fertility @ L_FF) / 2
        L_FF[0] = p_f * newborn_F * births_per_woman
        L_MF[0] = p_m * newborn_M * births_per_woman




        n_next_F = (L_FF @ n_proj_F[-1]) + (net_F / 2.0)
        n_next_M = (L_MM @ n_proj_M[-1]) + (net_M / 2.0) + (L_MF @ n_proj_F[-1])
        n_proj_F.append(n_next_F)
        n_proj_M.append(n_next_M)




    edad_labels = _format_age_labels_from_lifetable_index(base_ages, step_int)




    age_structure_matrix_F = np.column_stack(n_proj_F)
    age_structures_df_F = pd.DataFrame(age_structure_matrix_F, index=edad_labels, columns=columns)




    age_structure_matrix_M = np.column_stack(n_proj_M)
    age_structures_df_M = pd.DataFrame(age_structure_matrix_M, index=edad_labels, columns=columns)




    age_structures_df_T = age_structures_df_F.fillna(0.0) + age_structures_df_M.fillna(0.0)




    def _finalize(df, sex: str):
        df = df.reset_index().rename(columns={"index": "EDAD"})
        df["year"] = year + step_int
        if "t+1" not in df.columns:
            raise KeyError(f"Column 't+1' not found in {sex} projection matrix.")
        df = df.rename(columns={"t+1": "VALOR_corrected"})
        df["DPTO_NOMBRE"] = DPTO
        df["death_choice"] = death_choice
        return df[["EDAD", "DPTO_NOMBRE", "year", "VALOR_corrected", "death_choice"]]




    age_structures_df_F = _finalize(age_structures_df_F, "female")
    age_structures_df_M = _finalize(age_structures_df_M, "male")




    age_structures_df_T = age_structures_df_T.reset_index().rename(columns={"index": "EDAD"})
    age_structures_df_T["year"] = year + step_int
    if "t+1" not in age_structures_df_T.columns:
        raise KeyError("Column 't+1' not found in total projection matrix.")
    age_structures_df_T = age_structures_df_T.rename(columns={"t+1": "VALOR_corrected"})
    age_structures_df_T["DPTO_NOMBRE"] = DPTO
    age_structures_df_T["death_choice"] = death_choice
    age_structures_df_T = age_structures_df_T[["EDAD", "DPTO_NOMBRE", "year", "VALOR_corrected", "death_choice"]]


    return L_MM, L_MF, L_FF, age_structures_df_M, age_structures_df_F, age_structures_df_T
