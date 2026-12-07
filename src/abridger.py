# src/abridger.py


from __future__ import annotations
from typing import Optional, Tuple, List, Dict, Iterable
import re
import os
import numpy as np
import pandas as pd


SERIES_KEYS_DEFAULT = [
    "DPTO_NOMBRE", "DPTO_CODIGO", "ANO", "SEXO", "VARIABLE", "FUENTE", "OMISION"
]


# ----------------------------- Parsing -----------------------------

_age_pat    = re.compile(r"^\s*(\d+)\s*-\s*(\d+)\s*$")   # e.g., 0-4
_open_pat   = re.compile(r"^\s*(\d+)\s*\+\s*$")          # e.g., 80+
_single_pat = re.compile(r"^\s*(\d+)\s*$")               # e.g., 0


def parse_edad(label: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Return (lo, hi) inclusive; (lo, None) for open-ended; (None, None) if unparsable.
    """
    if label is None or (isinstance(label, float) and np.isnan(label)):
        return (None, None)
    t = str(label).strip()
    m = _age_pat.match(t)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if hi < lo:
            lo, hi = hi, lo
        return (lo, hi)
    m = _open_pat.match(t)
    if m:
        return (int(m.group(1)), None)
    m = _single_pat.match(t)
    if m:
        a = int(m.group(1))
        return (a, a)
    return (None, None)


def collapse_convention2(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convention 2: label 'a-(a+1)' denotes the one-year bin [a, a+1), i.e., age a only.
    Collapse any (lo, hi) with hi == lo+1 to (lo, lo).
    """
    out = df.copy()
    mask = (
        out["EDAD_MIN"].notna() &
        out["EDAD_MAX"].notna() &
        (out["EDAD_MAX"] == out["EDAD_MIN"] + 1)
    )
    out.loc[mask, "EDAD_MAX"] = out["EDAD_MIN"]
    return out


# ----------------------------- Life table weights for 0-4 -----------------------------

def default_survivorship_0_to_5() -> Dict[int, float]:
    """
    Illustrative survivorship at ages 0–5 for series without usable mortality data.
    """
    l0 = 1.00
    l1 = 0.96                 # ~4% infant mortality
    annual_q = 0.001          # low mortality ages 1-5
    l2 = l1 * (1 - annual_q)
    l3 = l2 * (1 - annual_q)
    l4 = l3 * (1 - annual_q)
    l5 = l4 * (1 - annual_q)
    return {0:l0, 1:l1, 2:l2, 3:l3, 4:l4, 5:l5}


def nLx_1year(lx: Dict[int, float], a0: float = 0.10) -> Dict[int, float]:
    """
    nLx for ages 0-4 from survivorship l_x and infant a0.
    """
    L = {0: lx[1] + a0 * (lx[0] - lx[1])}
    for x in range(1, 5):
        L[x] = 0.5 * (lx[x] + lx[x+1])
    return L


def weights_from_nLx(L: Dict[int, float], ages: List[int]) -> np.ndarray:
    """
    Normalize nLx values for given ages to sum to 1.0; fallback to
    uniform weights if L is missing or non-positive.
    """
    w = np.array([max(L.get(a, 0.0), 0.0) for a in ages], dtype=float)
    s = w.sum()
    if not np.isfinite(s) or s <= 0:
        w = np.ones(len(ages), dtype=float); s = w.sum()
    return w / s


# ----------------------------- Smoothing solver -----------------------------


def _second_diff_matrix(n: int) -> np.ndarray:
    """
    Return (n-2) x n second-difference matrix D for n variables.
    If n < 3, return empty (0 x n) matrix.
    """
    if n < 3:
        return np.zeros((0, n))
    D = np.zeros((n-2, n), dtype=float)
    for i in range(n-2):
        D[i, i]     =  1.0
        D[i, i+1]   = -2.0
        D[i, i+2]   =  1.0
    return D


def _solve_smooth(A: np.ndarray, b: np.ndarray, n: int, ridge: float = 1e-6) -> np.ndarray:
    """
    Minimize ||D x||^2 + ridge ||x||^2 subject to A x = b.
    KKT system solved by least squares; clip negatives to 0 for numerical robustness.
    """
    D = _second_diff_matrix(n)
    Q = D.T @ D + ridge * np.eye(n)
    K = np.block([[2*Q, A.T], [A, np.zeros((A.shape[0], A.shape[0]))]])
    rhs = np.concatenate([np.zeros(n), b])
    sol, *_ = np.linalg.lstsq(K, rhs, rcond=None)
    x = sol[:n]
    return np.clip(x, 0.0, None)


# ----------------------------- Core unabridging -----------------------------


def _allocate_nested_bands(constraints, age_weights):
    """Allocate nested totals from the narrowest reported band outwards."""
    totals = {}
    for lo, hi, count in constraints:
        totals[lo, hi] = totals.get((lo, hi), 0.0) + count

    points = {}
    for (lo, hi), total in sorted(totals.items(), key=lambda item: item[0][1] - item[0][0]):
        ages = range(lo, hi + 1)
        unreported = [age for age in ages if age not in points]
        allocated = sum(points.get(age, 0.0) for age in ages)
        remainder = total - allocated
        if (remainder < 0 or not unreported) and np.isclose(total, allocated, rtol=1e-12, atol=1e-12):
            remainder = 0.0
        if remainder < 0 or (not unreported and remainder != 0):
            raise ValueError(f"Inconsistent reported totals for ages {lo}–{hi}")
        if unreported:
            weights = weights_from_nLx(age_weights, unreported)
            points.update(zip(unreported, remainder * weights))
    return points


def _period_person_years(population, death_bands):
    """Estimate annual Lx at ages under five using observed deaths / exposure.

    Within each reported death band, assume a constant force of mortality.
    At single age x this gives Lx = lx * (1 - exp(-mx)) / mx, with Lx = lx
    when mx is zero. The radix cancels when normalizing within a population bin.
    """
    ages = sorted(population)
    rates = {}
    for lo, hi, deaths in death_bands:
        group = range(lo, hi + 1)
        if hi < ages[0] or lo > ages[-1]:
            continue
        if any(age not in population or age in rates for age in group):
            return None
        exposure = sum(population[age] for age in group)
        if not np.isfinite(exposure) or exposure <= 0 or not np.isfinite(deaths) or deaths < 0:
            return None
        rates.update(dict.fromkeys(group, deaths / exposure))
    if rates.keys() != population.keys():
        return None

    mx = np.array([rates[age] for age in ages])
    cumulative_hazard = np.concatenate(([0.0], np.cumsum(mx[:-1])))
    lx = np.exp(-cumulative_hazard)
    lived = np.divide(-np.expm1(-mx), mx, out=np.ones_like(mx), where=mx > 0)
    return dict(zip(ages, lx * lived))


def _apply_infant_adjustment(constraints: List[Tuple[int,int,float]],
                             variable: str,
                             lx: Optional[Dict[int, float]] = None,
                             a0: float = 0.10,
                             *, person_years=None, death_bands=()) -> List[Tuple[int,int,float]]:
    """Split 0–4 or 1–4 population totals, preserving any finer observations."""
    if variable != "poblacion_total" or not any(
        (lo, hi) in ((0, 4), (1, 4)) for lo, hi, _ in constraints
    ):
        return constraints

    early = [(lo, hi, v) for lo, hi, v in constraints if hi is not None and hi <= 4]
    if person_years is None and death_bands:
        # The census gives grouped exposures. Respect all observed totals and
        # start with equal exposure only within the ages still unresolved.
        provisional = _allocate_nested_bands(early, dict.fromkeys(range(5), 1.0))
        # When age zero is known (directly or by difference), survival to age
        # one cancels from the relative weights for ages 1–4.
        if (any((lo, hi) in ((0, 0), (1, 4)) for lo, hi, _ in early)
                and all(lo > 0 for lo, _, _ in death_bands)):
            provisional.pop(0, None)
        person_years = _period_person_years(provisional, death_bands)
    if person_years is None:
        if lx is None:
            lx = default_survivorship_0_to_5()
        person_years = nLx_1year(lx, a0=a0)

    points = _allocate_nested_bands(early, person_years)
    older = [(lo, hi, v) for lo, hi, v in constraints if hi is None or hi > 4]
    return older + [(age, age, count) for age, count in points.items()]


def _table_person_years(life_table: pd.DataFrame) -> dict:
    """Read one single-year life table, preferring its own exposure convention."""
    table = life_table.copy()
    if "age" in table:
        table = table.set_index("age")
    elif "EDAD" in table:
        table = table.set_index("EDAD")
    table.index = pd.to_numeric(table.index, errors="coerce")
    early = table.loc[table.index.isin(range(6))]
    if early.index.has_duplicates:
        raise ValueError("Supply a single life table with one row per age")
    if "n" in early and not early["n"].reindex(range(5)).eq(1).all():
        raise ValueError("Life table ages 0–4 must be one-year intervals")
    if "Lx" in early:
        values = early["Lx"].reindex(range(5)).to_numpy(dtype=float)
        if np.isfinite(values).all() and (values >= 0).all() and values.sum() > 0:
            return dict(enumerate(values))
        raise ValueError("Life table requires finite nonnegative Lx for ages 0–4 and positive total Lx")
    if "lx" in early:
        values = early["lx"].reindex(range(6)).to_numpy(dtype=float)
        if (not np.isfinite(values).all() or values[0] <= 0
                or (values < 0).any() or (np.diff(values) > 0).any()):
            raise ValueError("Life table requires non-increasing, nonnegative lx at ages 0–5 and positive l0")
        a0 = float(early.at[0, "ax"]) if "ax" in early else 0.10
        if not 0 <= a0 <= 1:
            raise ValueError("Life table infant ax must be in [0, 1]")
        return nLx_1year(dict(enumerate(values)), a0=a0)
    raise ValueError("Life table must contain Lx or lx")


def _series_key(row, keys):
    return tuple(None if pd.isna(row[key]) else row[key] for key in keys)


def _early_death_bands(work, keys, value_col):
    """Index reported death bands without pooling sources, years or sexes."""
    deaths = work.loc[work["VARIABLE"].eq("defunciones") & work["EDAD_MAX"].le(4)]
    result = {}
    if deaths.empty:
        return result
    groups = deaths.groupby(keys, dropna=False, observed=True) if keys else [((), deaths)]
    for _, group in groups:
        bands = {}
        raw = [parse_edad(label) for label in group["EDAD"]]
        # In conteos the paired labels 0-1 and 2-4 partition the under-five
        # deaths. Keep that first total over both ages when estimating rates.
        paired = set(raw) == {(0, 1), (2, 4)}
        for original, lo, hi, count in zip(raw, group["EDAD_MIN"], group["EDAD_MAX"], group[value_col]):
            band = original if paired else (int(lo), int(hi))
            bands[band] = bands.get(band, 0.0) + float(count)
        result[_series_key(group.iloc[0], keys)] = [(lo, hi, count) for (lo, hi), count in bands.items()]
    return result


def _nested_constraints(constraints):
    """Combine duplicate reports and check that each band is disjoint or nested."""
    totals = {}
    for lo, hi, total in constraints:
        totals[lo, hi] = totals.get((lo, hi), 0.0) + total
    active = []
    for lo, hi in sorted(totals, key=lambda band: (band[0], -band[1])):
        while active and lo > active[-1][1]:
            active.pop()
        if active and hi > active[-1][1]:
            left, right = active[-1]
            raise ValueError(f"Age bands {left}–{right} and {lo}–{hi} partially overlap")
        active.append((lo, hi))
    return [(lo, hi, value) for (lo, hi), value in totals.items()]


def _unabridge_one_group(g: pd.DataFrame,
                         series_keys: List[str],
                         variable: str,
                         value_col: str,
                         ridge: float = 1e-6, *, person_years=None, death_bands=(),
                         first_row=None, preserve_band_totals=False) -> pd.DataFrame:
    """
    Return single-year rows for one (series_keys) group.
    
    Parameters
    ----------
    g : Input DataFrame for one group (series_keys).
    series_keys : List of columns defining the group.
    variable : VARIABLE string from the data; used for infant adjustment.
    value_col : Column name for counts.
    ridge : Ridge regularization for smoothing.
    
    Notes
    -----
    - Rows with open-ended or unparsable EDAD are skipped (handled upstream).
    - Infant adjustment applied only for VARIABLE == 'poblacion_total'.
    """
    # Read only the three columns used by the fit. Census groups contain
    # many metadata columns, and the fit never needs a copy of those rows.
    if value_col not in g:
        if g["EDAD_MAX"].isna().all():
            return pd.DataFrame(columns=[*series_keys, "EDAD", value_col])
        raise AttributeError(f"Missing value column {value_col!r} for finite age bands")
    cons = [
        (int(lo), int(hi), float(total))
        for lo, hi, total in zip(g["EDAD_MIN"], g["EDAD_MAX"], g[value_col])
        if pd.notna(hi)
    ]
    if preserve_band_totals:
        open_starts = g.loc[g["EDAD_MAX"].isna(), "EDAD_MIN"].dropna().unique()
        if len(open_starts) > 1 or (len(open_starts) and any(hi >= open_starts[0] for _, hi, _ in cons)):
            raise ValueError("An open-ended age band overlaps another reported band")
    if not cons:
        return pd.DataFrame(columns=[*series_keys, "EDAD", value_col])


    if variable == "defunciones" and death_bands:
        cons = [row for row in cons if row[1] > 4] + death_bands
    if preserve_band_totals:
        cons = _nested_constraints(cons)
    if variable == "poblacion_total":
        cons = _apply_infant_adjustment(
            cons, variable=variable, person_years=person_years, death_bands=death_bands
        )


    # Age support from constraints
    lo_support = min(lo for (lo, hi, _) in cons if hi is not None)
    hi_support = max(hi for (lo, hi, _) in cons if hi is not None)
    ages = list(range(lo_support, hi_support + 1))


    # Build A,b for constraints
    # Each inclusive age interval occupies a contiguous slice of the row.
    finite_bands = [(lo, hi, total) for lo, hi, total in cons if hi is not None and lo <= hi]
    if not finite_bands:
        return pd.DataFrame(columns=[*series_keys, "EDAD", value_col])
    A = np.zeros((len(finite_bands), len(ages)), dtype=float)
    b = np.empty(len(finite_bands), dtype=float)
    for i, (lo, hi, total) in enumerate(finite_bands):
        A[i, lo - lo_support : hi - lo_support + 1] = 1.0
        b[i] = total
    x = _solve_smooth(A, b, n=len(ages), ridge=ridge)

    if preserve_band_totals:
        fitted = dict(zip(ages, x))
        counts = _allocate_nested_bands(finite_bands, fitted)
        x = np.array([counts.get(age, 0.0) for age in ages])
    elif variable == "defunciones" and death_bands:
        # Clipping a negative spline estimate can inflate a whole band's deaths.
        # Keep the fitted shape within each reported total used by the life table.
        fitted = {age: x[age - lo_support] for age in ages if age <= 4}
        for age, count in _allocate_nested_bands(death_bands, fitted).items():
            x[age - lo_support] = count
    
    if first_row is None:
        first_row = g.iloc[0]
    out = pd.DataFrame({
        **{col: first_row.get(col, np.nan) for col in series_keys},
        "EDAD": [str(a) for a in ages],
        value_col: x
    })
    return out


def unabridge_df(df: pd.DataFrame,
                 series_keys: Iterable[str] = SERIES_KEYS_DEFAULT,
                 value_col: str = "VALOR_corrected",
                 ridge: float = 1e-6,
                 life_table: Optional[pd.DataFrame] = None, *,
                 preserve_band_totals: bool = False) -> pd.DataFrame:
    """
    Unabridge a conteos-like DataFrame using 'value_col' for counts.
    Returns a DataFrame with the same series keys and EDAD as single-year strings.
    
    Parameters
    ----------
    df : Input DataFrame with at least series_keys + EDAD + value_col.
    series_keys : List of columns defining series (default SERIES_KEYS_DEFAULT).
    value_col : Column name for counts (default 'VALOR_corrected').
    ridge : Ridge regularization for smoothing (default 1e-6).
    life_table : Optional single-year table for one population series. Supply Lx at
        ages 0–4, or lx at ages 0–5 (with optional infant ax), indexed by age or
        with an age column. Otherwise, when matching deaths are present, estimate
        person-years from the reported death bands and provisional census exposures.
        Series without complete under-five mortality data use the illustrative table.
    preserve_band_totals : Rescale the clipped fit within disjoint or nested
        reported bands, assigning zero to gaps in the reported age support.
    
    Notes
    -----
    - Rows with open-ended or unparsable EDAD are passed through unchanged.
    - Infant adjustment applied only for VARIABLE == 'poblacion_total'.
    """
    
    series_keys = list(series_keys)
    work = df.copy()


    # Parse ages and apply Convention 2 collapsing
    parsed = work["EDAD"].apply(parse_edad)
    work["EDAD_MIN"] = parsed.apply(lambda t: t[0])
    work["EDAD_MAX"] = parsed.apply(lambda t: t[1])
    work = collapse_convention2(work)
    if preserve_band_totals:
        values = work.loc[work["EDAD_MIN"].notna(), value_col].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Preserving age-band totals requires finite nonnegative reported counts")


    match_keys = [key for key in series_keys if key != "VARIABLE"]
    death_bands = {}
    person_years = None
    if "VARIABLE" in work:
        death_bands = _early_death_bands(work, match_keys, value_col)
        population = work.loc[work["VARIABLE"].eq("poblacion_total")]
        if life_table is not None and not population.empty:
            if len(population[series_keys].drop_duplicates()) != 1:
                raise ValueError("Supply a separate life table for each population series")
            person_years = _table_person_years(life_table)

    outputs = []
    keep_cols = [*series_keys, "EDAD", value_col]
    groups = work.groupby(series_keys, dropna=False)
    # Open ages pass through after the fitted rows, in group order and then
    # original row order. Gather them once instead of copying each subgroup.
    open_mask = work["EDAD_MAX"].isna()
    if open_mask.any():
        order = groups.ngroup()[open_mask].to_numpy().argsort(kind="stable")
        openp = work.loc[open_mask].iloc[order].reindex(columns=keep_cols)
    else:
        openp = pd.DataFrame(columns=keep_cols)

    for _, g in groups:
        if "VARIABLE" not in series_keys and "VARIABLE" in g and g["VARIABLE"].nunique() > 1:
            raise ValueError("Include VARIABLE in series_keys when a group contains multiple variables")
        first = g.iloc[0]
        var = first.get("VARIABLE", "")
        bands = death_bands.get(_series_key(first, match_keys), ()) if death_bands else ()
        out = _unabridge_one_group(g, series_keys, variable=str(var), value_col=value_col,
                                   ridge=ridge, person_years=person_years, death_bands=bands,
                                   first_row=first, preserve_band_totals=preserve_band_totals)
        if not out.empty:
            outputs.append(out)


    single = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=keep_cols)
    result = pd.concat([single, openp], ignore_index=True)
    return result


# ----------------------------- Tail harmonization to 90+ -----------------------------


BANDS_70_TO_90 = ["70-74", "75-79", "80-84", "85-89", "90+"]
BANDS_80_TO_90 = ["80-84", "85-89", "90+"]


def _weights_from_pop_or_geometric(
    pop_g: pd.DataFrame,
    bins: List[str],
    pop_value_col: str = "VALOR_corrected",
    r: float = 0.60
) -> np.ndarray:
    """
    Compute weights over 'bins' using population shares if available; otherwise
    use a geometric pattern w_j ∝ r^{j} with j increasing with age (older → smaller).
    
    Parameters
    ----------
    pop_g : Population DataFrame for the same group as migration.
    bins : List of age bin labels to compute weights for.
    pop_value_col : Column name for population counts (default 'VALOR_corrected').
    r : Geometric ratio for fallback weights (default 0.60).
    """
    
    v = np.array([float(pop_g.loc[pop_g["EDAD"].astype(str).str.strip().eq(b), pop_value_col].sum())
                  for b in bins], dtype=float)  # population values
    S = float(np.nansum(v)) # total population in these bins
    
    if np.isfinite(S) and S > 0:
        w = np.nan_to_num(v / S, nan=0.0, posinf=0.0, neginf=0.0)
        s = w.sum()
        if s > 0:
            return w / s
    j = np.arange(len(bins), dtype=float)  # fallback geometric (youngest bin highest)
    w = (r ** j)
    return w / w.sum()


def harmonize_migration_to_90plus(
    mig: pd.DataFrame,
    pop: pd.DataFrame,
    series_keys: List[str],
    value_col: str = "VALOR",                # migration uses VALOR
    pop_value_col: str = "VALOR_corrected"   # population default
) -> pd.DataFrame:
    """
    For each (series_keys) group in 'mig', replace any '70+' with
    70-74,75-79,80-84,85-89,90+ and any '80+' with 80-84,85-89,90+.
    Use population shares at the *same* (series_keys) to allocate totals.
    If population shares are unavailable, use a geometric fallback.

    Parameters
    ----------
    mig : Migration DataFrame with EDAD and value_col.
    pop : Population DataFrame with EDAD and pop_value_col.
    series_keys : List of keys to group by (e.g., ["GEO", "YEAR"]).
    value_col : Column name for migration values (default "VALOR").
    pop_value_col : Column name for population values (default "VALOR_corrected").

    
    Returns a new DataFrame with the same schema (series_keys + EDAD + value_col),
    and no raw '70+'/'80+' tails.
    """
    
    # Early exit if neither 70+ nor 80+ present
    if not "70+" in mig["EDAD"].values and not "80+" in mig["EDAD"].values:
        return mig.copy()
    
    req_mig = set(series_keys + ["EDAD", value_col])
    missing_mig = req_mig - set(mig.columns)
    if missing_mig:
        raise KeyError(f"[harmonize_migration_to_90plus] migration frame missing columns: {missing_mig}")


    if pop_value_col not in pop.columns:
        if "VALOR" in pop.columns:
            pop = pop.copy()
            pop[pop_value_col] = pop["VALOR"]
        else:
            raise KeyError(f"[harmonize_migration_to_90plus] population frame lacks '{pop_value_col}' and 'VALOR'.")


    out_rows: List[Dict] = []


    for keys, g in mig.groupby(series_keys, dropna=False):
        g = g.copy()


        # matching population subset
        pop_g = pop.copy()
        if not isinstance(keys, tuple):
            keys = (keys,)
        for c, v in zip(series_keys, keys):
            pop_g = pop_g[pop_g[c].eq(v)]


        # split 70+
        mask_70p = g["EDAD"].astype(str).str.strip().eq("70+")
        if mask_70p.any():
            total_70p = float(g.loc[mask_70p, value_col].sum())
            g = g.loc[~mask_70p].copy()
            w_70 = _weights_from_pop_or_geometric(pop_g, BANDS_70_TO_90, pop_value_col=pop_value_col)
            for band, w in zip(BANDS_70_TO_90, w_70):
                row = {**{c: v for c, v in zip(series_keys, keys)}}
                row["EDAD"] = band
                row[value_col] = float(total_70p * w)
                out_rows.append(row)


        # split 80+
        mask_80p = g["EDAD"].astype(str).str.strip().eq("80+")
        if mask_80p.any():
            total_80p = float(g.loc[mask_80p, value_col].sum())
            g = g.loc[~mask_80p].copy()
            w_80 = _weights_from_pop_or_geometric(pop_g, BANDS_80_TO_90, pop_value_col=pop_value_col)
            for band, w in zip(BANDS_80_TO_90, w_80):
                row = {**{c: v for c, v in zip(series_keys, keys)}}
                row["EDAD"] = band
                row[value_col] = float(total_80p * w)
                out_rows.append(row)


        # keep remaining rows
        out_rows.extend(g[series_keys + ["EDAD", value_col]].to_dict("records"))


    out = pd.DataFrame(out_rows)
    # collapse duplicates per (series_keys, EDAD)
    out = (
        out.groupby(series_keys + ["EDAD"], dropna=False, as_index=False)[value_col]
           .sum()
    )
    return out


# --- Tail harmonization for conteos (poblacion_total & defunciones) to 90+ ---


_CONTEOS_70_TO_90 = ["70-74", "75-79", "80-84", "85-89", "90+"]
_CONTEOS_80_TO_90 = ["80-84", "85-89", "90+"]


def _geom_weights(bands: list[str], r: float) -> np.ndarray:
    """
    Geometric weights for given bands, with ratio r.
    
    Parameters
    ----------
    bands : List of age band labels (ordered youngest to oldest)
    r : Geometric ratio controlling weight distribution
        - r < 1: Weights DECREASE with age (younger bands get more weight)
        - r > 1: Weights INCREASE with age (older bands get more weight)
        - r = 1: All bands get equal weight
    
    Returns
    -------
    np.ndarray : Normalized weights that sum to 1.0
    
    Notes
    -----
    Weights are computed using the geometric sequence w_j ∝ r^j where j=0,1,2,...
    indexes bands from youngest to oldest. The natural behavior of this formula is:
    
    - **r < 1** (e.g., 0.7): Sequence [1.0, 0.7, 0.49, ...] → younger bands larger
      Use for population tails where younger ages have more people.
      
    - **r > 1** (e.g., 1.4): Sequence [1.0, 1.4, 1.96, ...] → older bands larger
      Use for death tails where mortality increases with age.
      
    - **r = 1**: Sequence [1.0, 1.0, 1.0, ...] → uniform weights
    
    The r value directly controls the pattern. Users must choose the appropriate
    r value for their demographic context.
    
    Examples
    --------
    Population tail (r=0.7, decreasing weights):
        bands = ["70-74", "75-79", "80-84"]
        Sequence: [0.7^0, 0.7^1, 0.7^2] = [1.0, 0.7, 0.49]
        Normalized: [0.457, 0.320, 0.224]
        Result: 70-74 > 75-79 > 80-84 (younger gets more) ✓
    
    Deaths tail (r=1.4, increasing weights):
        bands = ["80-84", "85-89", "90+"]
        Sequence: [1.4^0, 1.4^1, 1.4^2] = [1.0, 1.4, 1.96]
        Normalized: [0.229, 0.321, 0.450]
        Result: 80-84 < 85-89 < 90+ (older gets more) ✓
    
    Uniform weights (r=1.0):
        bands = ["80-84", "85-89", "90+"]
        Sequence: [1.0, 1.0, 1.0]
        Normalized: [0.333, 0.333, 0.333]
        Result: All equal ✓
    """
    # bands ordered youngest -> oldest, j = 0, 1, 2, ...
    j = np.arange(len(bands), dtype=float)
    
    # Geometric sequence: r^j
    # - r < 1: decreasing weights (younger → older)
    # - r > 1: increasing weights (younger → older)
    base = r ** j
    
    # Normalize to sum to 1.0
    w = base / base.sum()
    return w.astype(float)


def harmonize_conteos_to_90plus(
    df: pd.DataFrame,
    series_keys: list[str],
    value_col: str = "VALOR_corrected",
    r_pop: float = 0.70,     # population tail: younger>older
    r_deaths: float = 1.45   # deaths tail:    older>younger
) -> pd.DataFrame:
    
    """
    Replace 70+ / 80+ in poblacion_total and defunciones with
    70-74,75-79,80-84,85-89,90+ (or 80-84,85-89,90+) using geometric weights.
    Totals per (series_keys, VARIABLE) preserved. Other variables pass through.
    
    Parameters
    ----------
    df : Input DataFrame with at least series_keys + VARIABLE + EDAD + value_col
    series_keys : List of columns defining series (e.g., ["GEO", "YEAR"]).
    value_col : Column name for counts (default 'VALOR_corrected').
    r_pop : Geometric ratio for population tail weights (default 0.70).
    r_deaths : Geometric ratio for deaths tail weights (default 1.45).
    """
    
    need = set(series_keys + ["VARIABLE", "EDAD", value_col])
    missing = need - set(df.columns)
    if missing:
        raise KeyError(f"[harmonize_conteos_to_90plus] df missing columns: {missing}")


    # Deduplicate grouping columns to avoid Pandas insertion errors.
    group_top = list(dict.fromkeys(series_keys + ["VARIABLE"]))
    group_final = list(dict.fromkeys(group_top + ["EDAD"]))
    if not df.empty and not df["EDAD"].astype(str).str.strip().isin(["70+", "80+"]).any():
        # Already harmonized counts only need duplicate aggregation. Keep the
        # same inferred column types as the records produced by the split path.
        out = pd.DataFrame(df[group_final + [value_col]].to_dict("list"))
        return out.groupby(group_final, dropna=False, as_index=False)[value_col].sum()
    out_rows: List[Dict] = []


    for keys, g in df.groupby(group_top, dropna=False):
        g = g.copy()


        # Recover actual group labels as a dict {col: value}
        if not isinstance(keys, tuple):
            keys = (keys,)
        keyvals = {col: val for col, val in zip(group_top, keys)}
        var_val = str(keyvals["VARIABLE"]).strip()
        var_cmp = var_val.lower()


        if var_cmp not in {"poblacion_total", "defunciones"}:
            out_rows.extend(g.to_dict("records"))
            continue


        # 1) split 70+
        m70 = g["EDAD"].astype(str).str.strip().eq("70+")
        if m70.any():
            tot = float(g.loc[m70, value_col].sum())
            g = g.loc[~m70].copy()
            if var_cmp == "poblacion_total":
                w = _geom_weights(_CONTEOS_70_TO_90, r_pop)
            else:  # defunciones
                w = _geom_weights(_CONTEOS_70_TO_90, r_deaths)
            for band, wi in zip(_CONTEOS_70_TO_90, w):
                row = {**keyvals}
                row["VARIABLE"] = var_val
                row["EDAD"] = band
                row[value_col] = float(tot * wi)
                out_rows.append(row)


        # 2) split 80+
        m80 = g["EDAD"].astype(str).str.strip().eq("80+")
        if m80.any():
            tot = float(g.loc[m80, value_col].sum())
            g = g.loc[~m80].copy()
            if var_cmp == "poblacion_total":
                w = _geom_weights(_CONTEOS_80_TO_90, r_pop)
            else:
                w = _geom_weights(_CONTEOS_80_TO_90, r_deaths)
            for band, wi in zip(_CONTEOS_80_TO_90, w):
                row = {**keyvals}
                row["VARIABLE"] = var_val
                row["EDAD"] = band
                row[value_col] = float(tot * wi)
                out_rows.append(row)


        # 3) keep remaining rows (no 70+/80+)
        out_rows.extend(g.to_dict("records"))


    out = pd.DataFrame(out_rows)
    # Final aggregation with deduplicated groupers.
    out = (
        out.groupby(group_final, dropna=False, as_index=False)[value_col]
           .sum()
    )
    return out


# ----------------------------- Public API -----------------------------


def _age_interval(label):
    """Half-open age interval, using infinity for the final open age band."""
    lo, hi = parse_edad(label)
    if lo is None:
        raise ValueError(f"Unrecognized age label {label!r} in abridged counts")
    return lo, np.inf if hi is None else hi + 1


def _age_profile(series):
    """Collapse duplicate counts, retaining disjoint, ordered age intervals."""
    counts = {}
    for label, value in series.items():
        bounds = _age_interval(label)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Expected finite nonnegative counts for ages {label}")
        counts[bounds] = counts.get(bounds, 0.0) + value
    profile = sorted((lo, hi, amount) for (lo, hi), amount in counts.items())
    if any(b[0] < a[1] for a, b in zip(profile, profile[1:])):
        raise ValueError("Overlapping reported age bands within the same series have ambiguous totals")
    return profile


def _interval_fraction(lo, hi, left, right):
    """Share of one band's count inside an intersecting half-open interval."""
    if np.isinf(hi):
        # Extend the existing migration-tail assumption of 0.60 per five years
        # to any grid width. The last open target receives the entire residual.
        return 0.60 ** ((left - lo) / 5) - 0.60 ** ((right - lo) / 5)
    return (right - left) / (hi - lo)


def _reference_shares(parts, profiles):
    """Use the first positive reference that covers and subdivides the source."""
    start, end = parts[0][0], parts[-1][1]
    for profile in profiles:
        donors = [(lo, hi, value) for lo, hi, value in profile if lo < end and hi > start]
        if (len(donors) < 2 or donors[0][0] > start or donors[-1][1] < end
                or any(a[1] != b[0] for a, b in zip(donors, donors[1:]))):
            continue
        amounts = np.zeros(len(parts))
        for i, (left, right) in enumerate(parts):
            for lo, hi, value in donors:
                a, b = max(lo, left), min(hi, right)
                if a < b:
                    amounts[i] += value * _interval_fraction(lo, hi, a, b)
        if amounts.sum() > 0:
            return amounts / amounts.sum()
    return np.array([_interval_fraction(start, end, left, right) for left, right in parts])


def harmonize_abridged_inputs(conteos, emi, imi, age_order, census_year):
    """Put corrected stocks, deaths, births and gross migration on the projection grid.

    Aggregate finer reported counts exactly. When a source band must be split,
    first use a more detailed earlier schedule from that migration series, then
    the starting census age distribution. Births use women's census exposures.
    Retain only the maternal ages covered by each reported birth schedule.
    """
    bins = [_age_interval(label) for label in age_order]
    if (not bins or bins[0][0] != 0 or not np.isinf(bins[-1][1])
            or any(a[1] != b[0] for a, b in zip(bins, bins[1:]))):
        raise ValueError("The target age grid must cover every age from birth through a final open interval")
    census = conteos.loc[(conteos["VARIABLE"] == "poblacion_total") &
                         (conteos["FUENTE"] == "censo_2018") & (conteos["ANO"] == census_year)]
    population = {}
    for (unit, sex), rows in census.groupby(["DPTO_NOMBRE", "SEXO"], observed=True):
        population[unit, sex] = _age_profile(rows.set_index("EDAD")["VALOR_corrected"])
    # Add departmental exposures on their union of age boundaries. This also
    # supplies a national reference when departments report different bands.
    for sex, rows in census.loc[census["DPTO_NOMBRE"] != "total_nacional"].groupby("SEXO", observed=True):
        profiles = [population[unit, sex] for unit in rows["DPTO_NOMBRE"].unique()]
        edges = sorted({x for profile in profiles for lo, hi, _ in profile for x in (lo, hi)})
        national = []
        for a, b in zip(edges, edges[1:]):
            amounts = [v * _interval_fraction(lo, hi, a, b) for p in profiles for lo, hi, v in p
                       if lo <= a and b <= hi]
            if amounts:
                national.append((a, b, sum(amounts)))
        population["total_nacional", sex] = national

    def regroup(frame, value_col, migration):
        keys = ["DPTO_NOMBRE", "SEXO", "VARIABLE", "FUENTE", "ANO"]
        if frame.empty or frame["EDAD"].isin(age_order).all():
            return frame.copy()
        history = {}
        output = []
        # Earlier observed migration supplies age detail only when available
        # for the same geography, sex, direction and reporting source.
        ordered = frame.sort_values("ANO", kind="stable") if migration else frame
        for key, rows in ordered.groupby(keys, sort=False, dropna=False, observed=True):
            unit, sex, variable, _, year = key
            profile = _age_profile(rows.set_index("EDAD")[value_col])
            past = history.setdefault(key[:-1], []) if migration else []
            reference_sex = 2 if variable == "nacimientos" else sex
            census_profile = population.get((unit, reference_sex), ())
            references = [*reversed(past), census_profile] if year >= census_year else list(reversed(past))
            counts = {}
            for lo, hi, amount in profile:
                indices = [i for i, (left, right) in enumerate(bins) if left < hi and right > lo]
                if len(indices) == 1:
                    idx = indices[0]
                    counts[idx] = counts.get(idx, 0.0) + amount
                else:
                    parts = [(max(lo, bins[i][0]), min(hi, bins[i][1])) for i in indices]
                    for i, w in zip(indices, _reference_shares(parts, references)):
                        counts[i] = counts.get(i, 0.0) + amount * w
            if migration:
                past.append(profile)
            output.extend((*key, age_order[i], v) for i, v in counts.items())
        return pd.DataFrame.from_records(output, columns=[*keys, "EDAD", value_col])

    return regroup(conteos, "VALOR_corrected", False), regroup(emi, "VALOR", True), regroup(imi, "VALOR", True)


def unabridge_all(*,
                  df: pd.DataFrame,
                  emi: pd.DataFrame,
                  imi: pd.DataFrame,
                  series_keys: Iterable[str] = SERIES_KEYS_DEFAULT,
                  conteos_value_col: str = "VALOR_corrected",
                  ridge: float = 1e-6,
                  life_table: Optional[pd.DataFrame] = None,
                  preserve_band_totals: bool = False) -> Dict[str, pd.DataFrame]:
    """
    Unabridge DataFrames for analysis. 
    
    Parameters
    ----------
    df : DataFrame of df[conteos_value_col], typically VALOR_corrected
    emi : DataFrame with emigracion data (uses VALOR).
    imi : DataFrame with inmigracion data (uses VALOR).
    series_keys : List of columns defining series (default SERIES_KEYS_DEFAULT).
    conteos_value_col : Column name for counts in 'df' (default 'VALOR_corrected').
    ridge : Ridge regularization for smoothing (default 1e-6).
    life_table : Optional single-year life table for the population series in df.
    preserve_band_totals : Preserve closed-band totals for counts and both migration flows.

    Returns
    -------
    Dict with keys 'conteos', 'emi', 'imi' and unabridged DataFrames as values.
    """
    series_keys = list(series_keys)


    # -------- conteos: use VALOR_corrected if present, else VALOR --------
    if conteos_value_col not in df.columns:
        if "VALOR" in df.columns:
            conteos_value_col = "VALOR"
        else:
            raise KeyError(f"Expected {conteos_value_col!r} (or 'VALOR') in conteos df.")


    conteos_un = unabridge_df(
        df,
        series_keys=series_keys,
        value_col=conteos_value_col,
        ridge=ridge,
        life_table=life_table,
        preserve_band_totals=preserve_band_totals,
    )


    # -------- migration: use VALOR exactly as provided --------
    def _prep_mig(m: pd.DataFrame, varname: str) -> pd.DataFrame:
        m = m.copy()
        for c in series_keys:
            if c not in m.columns:
                m[c] = np.nan
        m["VARIABLE"] = varname
        if "VALOR" not in m.columns:
            raise KeyError(f"Expected 'VALOR' in migration frame for {varname}.")
        return m[[*series_keys, "EDAD", "VALOR"]]


    emi_p = _prep_mig(emi, "flujo_emigracion")
    imi_p = _prep_mig(imi, "flujo_inmigracion")


    emi_un = unabridge_df(emi_p, series_keys=series_keys, value_col="VALOR", ridge=ridge,
                          preserve_band_totals=preserve_band_totals)
    imi_un = unabridge_df(imi_p, series_keys=series_keys, value_col="VALOR", ridge=ridge,
                          preserve_band_totals=preserve_band_totals)


    return {"conteos": conteos_un, "emi": emi_un, "imi": imi_un}


def save_unabridged(objs: Dict[str, pd.DataFrame], out_dir: str) -> None:
    """
    Persist unabridged outputs to CSV.
    """
    os.makedirs(out_dir, exist_ok=True)
    for key, frame in objs.items():
        path = os.path.join(out_dir, f"{key}_unabridged_single_year.csv")
        frame.to_csv(path, index=False)


__all__ = [
    "SERIES_KEYS_DEFAULT",
    "parse_edad",
    "collapse_convention2",
    "unabridge_df",
    "unabridge_all",
    "save_unabridged",
    "harmonize_migration_to_90plus",
    "harmonize_conteos_to_90plus",
    "harmonize_abridged_inputs",
]
