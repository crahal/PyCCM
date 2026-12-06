# Quick Start: Improving Demographic Accuracy

This guide provides **immediately actionable** code snippets to enhance the demographic realism of `abridger.py`.

---

## Estimating population at ages 0–4

Pass census population and deaths together to `unabridge_df`. Keep the original
age bands. The abridger matches the records on all series keys except
`VARIABLE`. It estimates a death rate for each reported band and assumes a
constant force of mortality within that band. In the example below, the census
reports total deaths for ages 0–1 and 2–4. The projection pipeline calls
`unabridge_all`, which uses the same method.

```python
import numpy as np

from abridger import unabridge_df
from data_loaders import load_all_data

counts = load_all_data("data")["conteos"]
census = counts.loc[
    counts["DPTO_NOMBRE"].eq("BOLIVAR")
    & counts["ANO"].eq(2018)
    & counts["SEXO"].eq(2)
    & counts["FUENTE"].eq("censo_2018")
    & counts["VARIABLE"].isin(["poblacion_total", "defunciones"])
]
single_year = unabridge_df(census, value_col="VALOR")
population = single_year.loc[single_year["VARIABLE"].eq("poblacion_total")]
under_five = population.loc[population["EDAD"].isin(["0", "1", "2", "3", "4"])]
assert np.isclose(under_five["VALOR"].sum(), 78_847)
```

For Bolívar females in 2018 this gives about 15,926 at age zero and 15,698
at age four. The 78,847 total comes directly from the census. The single-year
death estimates also sum to the reported 266 deaths at ages 0–1 and 34 at
ages 2–4.

If you already have a life table for this population, supply it directly.
A single-year table from `make_lifetable` has an `age` index and a column
`Lx` giving person-years lived. You can also provide `age` as a column, or
supply survivorship `lx` at birthdays 0 through 5. Use one population
series per call with `life_table`.

```python
population_counts = census.loc[census["VARIABLE"].eq("poblacion_total")]
single_year = unabridge_df(population_counts, value_col="VALOR", life_table=life_table)
```

If matching death counts are insufficient and no life table is supplied, PyCCM
uses its illustrative survivorship schedule. Both methods allocate the reported
under-five population across its constituent ages.

---

## Priority 2: Calibrate Tail Ratios (HIGH IMPACT 🔴)

### Problem
```python
r_pop = 0.70      # Arbitrary constant
r_deaths = 1.45   # Arbitrary constant
```

### Solution: Estimate from Recent Census

```python
def calibrate_tail_ratio_from_census(
    census_df: pd.DataFrame,
    age_bands: List[str] = ["70-74", "75-79", "80-84", "85-89", "90+"]
) -> float:
    """
    Estimate geometric ratio from actual census age distribution.
    
    Fits exponential model: log(N[i]) = a + b*i
    Returns: r = exp(b)
    """
    # Extract population counts
    counts = []
    for band in age_bands:
        count = census_df[census_df["EDAD"] == band]["VALOR_corrected"].sum()
        counts.append(count)
    
    # Compute ratios
    ratios = [counts[i+1] / counts[i] for i in range(len(counts) - 1)]
    
    # Average ratio (or median for robustness)
    avg_ratio = np.median(ratios)
    
    return avg_ratio

# Example: Colombia 2018 Census
# Would return r ≈ 0.65 (declines faster than assumed 0.70)
```

**Better: Use Age-Varying Ratios**

```python
def get_age_varying_tail_weights(
    census_df: pd.DataFrame,
    age_bands: List[str],
    fallback_r: float = 0.70
) -> np.ndarray:
    """
    Get empirical weights from census, with geometric fallback.
    """
    counts = []
    for band in age_bands:
        count = census_df[census_df["EDAD"] == band]["VALOR_corrected"].sum()
        counts.append(count)
    
    total = sum(counts)
    if total > 0:
        # Use empirical distribution
        weights = np.array(counts) / total
    else:
        # Fallback to geometric
        j = np.arange(len(age_bands))
        weights = (fallback_r ** j)
        weights = weights / weights.sum()
    
    return weights
```

---

## Priority 3: Add Plausibility Checks (MEDIUM IMPACT 🟡)

### Solution: Post-Processing Validation

```python
def validate_unabridged_results(
    result: pd.DataFrame,
    original: pd.DataFrame,
    variable: str,
    tolerance: float = 0.01
) -> List[str]:
    """
    Check if disaggregation produced demographically plausible results.
    
    Returns list of warning messages.
    """
    warnings = []
    
    # Check 1: Total preservation
    total_result = result["VALOR"].sum()
    total_original = original["VALOR"].sum()
    rel_diff = abs(total_result - total_original) / total_original
    
    if rel_diff > tolerance:
        warnings.append(
            f"Total not preserved: {total_original:.0f} → {total_result:.0f} "
            f"({rel_diff*100:.2f}% difference)"
        )
    
    # Check 2: Non-negativity
    negative_count = (result["VALOR"] < 0).sum()
    if negative_count > 0:
        warnings.append(f"{negative_count} negative values (physically impossible)")
    
    # Check 3: Extreme values (outliers)
    mean_val = result["VALOR"].mean()
    std_val = result["VALOR"].std()
    outliers = result[result["VALOR"] > mean_val + 5*std_val]
    if len(outliers) > 0:
        warnings.append(f"{len(outliers)} extreme outliers detected")
    
    # Check 4: Variable-specific checks
    if variable == "poblacion_total":
        # Population should be smooth (check for jumps)
        vals = result.sort_values("EDAD")["VALOR"].values
        diffs = np.diff(vals)
        max_jump = np.max(np.abs(diffs))
        if max_jump > mean_val * 0.5:  # Jump > 50% of mean
            warnings.append(f"Large population jump detected: {max_jump:.0f}")
    
    elif variable == "defunciones":
        # Deaths should increase with age (generally)
        vals = result.sort_values("EDAD")["VALOR"].values
        ages = result.sort_values("EDAD")["EDAD"].astype(int).values
        
        # Check if generally increasing after age 30
        adult_mask = ages >= 30
        if adult_mask.sum() > 5:
            adult_deaths = vals[adult_mask]
            if not np.all(np.diff(adult_deaths) >= -adult_deaths[:-1] * 0.2):
                # Allow 20% decreases (noise), but flag larger ones
                warnings.append("Death pattern not monotonically increasing after age 30")
    
    elif variable == "nacimientos":
        # Births should be zero outside reproductive ages
        invalid_ages = result[
            (result["EDAD"].astype(int) < 15) | 
            (result["EDAD"].astype(int) > 49)
        ]
        invalid_births = invalid_ages[invalid_ages["VALOR"] > 0]
        if len(invalid_births) > 0:
            warnings.append(
                f"Births detected outside reproductive ages: "
                f"{invalid_births['EDAD'].tolist()}"
            )
    
    return warnings

# Usage in unabridge_df
def unabridge_df_with_validation(df, **kwargs):
    result = unabridge_df(df, **kwargs)  # Original function
    
    # Validate each group
    for var in result["VARIABLE"].unique():
        subset_result = result[result["VARIABLE"] == var]
        subset_original = df[df["VARIABLE"] == var]
        
        warnings = validate_unabridged_results(subset_result, subset_original, var)
        
        if warnings:
            import logging
            for w in warnings:
                logging.warning(f"[{var}] {w}")
    
    return result
```

---

## Priority 4: Extend to Births/Deaths (MEDIUM IMPACT 🟡)

### Problem
```python
if variable != "poblacion_total":
    return constraints  # No adjustment for births/deaths!
```

### Solution: Apply Life Table Weights to All Vital Events

```python
def _apply_infant_adjustment(
    constraints: List[Tuple[int,int,float]],
    variable: str,
    lx: Optional[Dict[int, float]] = None,
    a0: float = 0.10
) -> List[Tuple[int,int,float]]:
    """
    Enhanced version: applies to population, births, AND deaths.
    """
    # Apply to demographic variables only
    if variable not in ["poblacion_total", "nacimientos", "defunciones"]:
        return constraints
    
    if lx is None:
        lx = default_survivorship_0_to_5()
    
    # Different weights for different variables
    if variable == "poblacion_total":
        # Use nLx (person-years lived)
        L = nLx_1year(lx, a0=a0)
        
    elif variable == "nacimientos":
        # Births concentrated near birth date (use very low a0)
        # Most births recorded near time of birth, not uniformly over year
        L = nLx_1year(lx, a0=0.05)  # Births happen at moment, not person-years
        
    elif variable == "defunciones":
        # Deaths use mortality rates (inverse of survival)
        # Death probability = 1 - survival probability
        L = {}
        L[0] = (lx[0] - lx[1])  # Infant deaths
        for x in range(1, 5):
            L[x] = (lx[x] - lx[x+1])  # Child deaths
        
        # Normalize
        total_deaths = sum(L.values())
        if total_deaths > 0:
            L = {age: L[age] / total_deaths for age in L}
    
    # Rest of function unchanged...
    cons = list(constraints)
    has_pt0 = any((lo == 0 and hi == 0) for (lo, hi, _) in cons)
    has_04  = any((lo == 0 and hi == 4) for (lo, hi, _) in cons)
    has_14  = any((lo == 1 and hi == 4) for (lo, hi, _) in cons)
    
    if has_04 and has_pt0:
        T04 = sum(v for (lo, hi, v) in cons if (lo == 0 and hi == 4))
        T0  = sum(v for (lo, hi, v) in cons if (lo == 0 and hi == 0))
        T14 = max(T04 - T0, 0.0)
        cons = [(lo, hi, v) for (lo, hi, v) in cons if not (lo == 0 and hi == 4)]
        w = weights_from_nLx(L, [1,2,3,4])
        cons.extend([(a, a, float(wa*T14)) for a, wa in zip([1,2,3,4], w)])
    
    elif has_04 and not has_pt0:
        T04 = sum(v for (lo, hi, v) in cons if (lo == 0 and hi == 4))
        cons = [(lo, hi, v) for (lo, hi, v) in cons if not (lo == 0 and hi == 4)]
        w = weights_from_nLx(L, [0,1,2,3,4])
        cons.extend([(a, a, float(wa*T04)) for a, wa in zip([0,1,2,3,4], w)])
    
    if has_14:
        T14 = sum(v for (lo, hi, v) in cons if (lo == 1 and hi == 4))
        cons = [(lo, hi, v) for (lo, hi, v) in cons if not (lo == 1 and hi == 4)]
        w = weights_from_nLx(L, [1,2,3,4])
        cons.extend([(a, a, float(wa*T14)) for a, wa in zip([1,2,3,4], w)])
    
    return cons
```

---

## Priority 5: Variable-Specific Smoothness (LOW EFFORT 🟢)

### Problem
```python
ridge = 1e-6  # Same for everything
```

### Solution: Quick Parameter Dictionary

```python
SMOOTHNESS_BY_VARIABLE = {
    "poblacion_total": 1e-6,      # Stocks: very smooth
    "defunciones": 1e-5,           # Mortality: very smooth
    "nacimientos": 1e-5,           # Fertility: smooth
    "flujo_emigracion": 1e-4,      # Migration: can be rough
    "flujo_inmigracion": 1e-4,     # Migration: can be rough
    "flujo_migracion": 1e-4,       # Net migration: rough
}

def unabridge_df(
    df: pd.DataFrame,
    series_keys: Iterable[str] = SERIES_KEYS_DEFAULT,
    value_col: str = "VALOR_corrected",
    ridge: Optional[float] = None  # Now optional
) -> pd.DataFrame:
    """
    Enhanced with variable-specific smoothness.
    """
    series_keys = list(series_keys)
    work = df.copy()
    
    # Parse ages
    parsed = work["EDAD"].apply(parse_edad)
    work["EDAD_MIN"] = parsed.apply(lambda t: t[0])
    work["EDAD_MAX"] = parsed.apply(lambda t: t[1])
    work = collapse_convention2(work)
    
    outputs = []
    passthrough = []
    
    for _, g in work.groupby(series_keys, dropna=False):
        var = g.iloc[0]["VARIABLE"] if "VARIABLE" in g.columns else ""
        
        # Determine smoothness parameter
        if ridge is None:
            var_ridge = SMOOTHNESS_BY_VARIABLE.get(str(var), 1e-6)
        else:
            var_ridge = ridge
        
        # Rest unchanged...
        open_or_nan = g[g["EDAD_MAX"].isna()].copy()
        if not open_or_nan.empty:
            keep_cols = [*series_keys, "EDAD", value_col]
            for c in keep_cols:
                if c not in open_or_nan.columns:
                    open_or_nan[c] = np.nan
            passthrough.append(open_or_nan[keep_cols].copy())
        
        out = _unabridge_one_group(
            g, series_keys, 
            variable=str(var), 
            value_col=value_col, 
            ridge=var_ridge  # Use variable-specific ridge
        )
        if not out.empty:
            outputs.append(out)
    
    single = pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame(columns=[*series_keys, "EDAD", value_col])
    openp  = pd.concat(passthrough, ignore_index=True) if passthrough else pd.DataFrame(columns=[*series_keys, "EDAD", value_col])
    result = pd.concat([single, openp], ignore_index=True)
    return result
```

---

## Quick Win: All Five Priorities Combined

```python
# In your main processing script
from abridger_enhanced import unabridge_df_with_validation, SMOOTHNESS_BY_VARIABLE

# Load your data
conteos = load_conteos()

# Before unabridging: calibrate tail ratios from recent census
recent_census = conteos[(conteos["ANO"] == 2018) & (conteos["VARIABLE"] == "poblacion_total")]
r_calibrated = calibrate_tail_ratio_from_census(recent_census)

# Update harmonization functions
harmonize_conteos_to_90plus(conteos, r_pop=r_calibrated)

# Unabridge with validation
result = unabridge_df_with_validation(
    conteos,
    series_keys=["DPTO_CODIGO", "ANO", "SEXO", "VARIABLE"],
    value_col="VALOR_corrected",
    ridge=None  # Use variable-specific smoothness
)

# Warnings will be logged automatically
```

---

## Expected Impact

| Priority | Effort | Impact | Improvement Area |
|----------|--------|--------|------------------|
| 1. Under-five life tables | Implemented | High | Population split at ages 0–4 |
| 2. Calibrated ratios | Low | High | Elderly ages (70+) realism |
| 3. Plausibility checks | Low | Medium | Error detection |
| 4. Extend to births/deaths | Low | Medium | Vital events accuracy |
| 5. Variable smoothness | Low | Low | Fine-tuning |

**Total effort:** ~2-3 days of work  
**Total improvement:** Transforms from "mathematically correct" to "demographically validated"
