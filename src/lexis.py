"""Lexis diagrams for age-specific counts in PyCCM's consolidated projection output."""

import numpy as np
import pandas as pd

from abridger import parse_edad


SERIES_COLUMNS = [
    "DPTO_NOMBRE", "Sex", "scenario", "death_choice",
    "default_tfr_target", "improvement_total", "ma_window",
]


def cohort_population_change(projections: pd.DataFrame) -> pd.DataFrame:
    """Pair closed age groups exactly one projection interval apart in age and time.

    Supply one complete series selection from all_projections. The result has the
    start and end years, lower ages and counts, plus the percentage change relative
    to the starting count. Missing age/year pairs are absent. Missing counts or a
    zero starting count give an undefined percentage.
    """
    required = [*SERIES_COLUMNS, "year", "EDAD", "population"]
    missing = sorted(set(required).difference(projections.columns))
    if missing:
        raise ValueError(f"Missing projection columns: {', '.join(missing)}")
    series = projections[SERIES_COLUMNS].drop_duplicates()
    if len(series) != 1 or series.isna().any().any():
        raise ValueError("Select one geography, sex, scenario and set of projection assumptions")

    bounds = {label: parse_edad(label) for label in projections["EDAD"].unique()}
    if any(lo is None for lo, _ in bounds.values()):
        raise ValueError("Every projection age must be a single age, age range or open interval")
    widths = {hi - lo + 1 for lo, hi in bounds.values() if hi is not None}
    if len(widths) != 1:
        raise ValueError("Expected closed age groups of uniform width in whole years")
    step = widths.pop()
    closed = {label: lo for label, (lo, hi) in bounds.items() if hi is not None}
    open_ages = {lo for lo, hi in bounds.values() if hi is None}
    if open_ages and (len(open_ages) > 1 or min(open_ages) < max(closed.values()) + step):
        raise ValueError("The open interval must follow all closed age groups")
    if any(age % step != 0 for age in closed.values()):
        raise ValueError("Projection ages must align to the age grid starting at zero")

    years = pd.to_numeric(projections["year"], errors="raise")
    if years.isna().any() or not np.isfinite(years).all() or (years % 1 != 0).any():
        raise ValueError("Projection years must be finite integers")
    if ((years - years.min()) % step != 0).any():
        raise ValueError(f"Projection years must align to a {step}-year grid")
    counts = projections[["EDAD", "population"]].assign(year=years.astype(int))
    counts = counts.loc[counts["EDAD"].isin(closed)].copy()
    counts["age"] = counts.pop("EDAD").map(closed).astype(int)
    counts["population"] = pd.to_numeric(counts["population"], errors="raise").astype(float)
    observed = counts["population"].dropna()
    if not np.isfinite(observed).all() or (observed < 0).any():
        raise ValueError("Population counts must be finite and nonnegative when observed")
    if counts.duplicated(["year", "age"]).any():
        raise ValueError("Multiple population counts for the same projection year and age")

    starts = counts.rename(columns={"population": "population_start"})
    starts["end_year"] = starts["year"] + step
    starts["end_age"] = starts["age"] + step
    ends = counts.rename(columns={
        "year": "end_year", "age": "end_age", "population": "population_end",
    })
    pairs = starts.merge(ends, on=["end_year", "end_age"], validate="one_to_one")
    exposure = pairs["population_start"].where(pairs["population_start"] > 0)
    pairs["percent_change"] = 100 * (pairs["population_end"] - exposure) / exposure
    columns = ["year", "age", "end_year", "end_age", "population_start", "population_end",
               "percent_change"]
    return pairs[columns].sort_values(["year", "age"], ignore_index=True)


def plot_lexis_cohort_change(projections: pd.DataFrame, *, ax=None):
    """Plot net percentage change for a single projection series on age and period axes."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    pairs = cohort_population_change(projections)
    if pairs["percent_change"].dropna().empty:
        raise ValueError("No cohort pairs with observed counts and a positive starting population")
    step = int(pairs.iloc[0]["end_year"] - pairs.iloc[0]["year"])
    closed = [lo for lo, hi in map(parse_edad, projections["EDAD"].unique()) if hi is not None]
    years = pd.to_numeric(projections["year"])
    year_edges = np.arange(int(years.min()), int(years.max()) + 1, step)
    age_edges = np.arange(min(closed), max(closed) + 1, step)
    grid = pairs.pivot(index="age", columns="year", values="percent_change")
    grid = grid.reindex(index=age_edges[:-1], columns=year_edges[:-1])
    limit = np.nanmax(np.abs(grid.to_numpy())) or 1.0

    if ax is None:
        _, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    palette = plt.get_cmap("RdBu_r").copy()
    palette.set_bad("#dddcd7")
    mesh = ax.pcolormesh(year_edges, age_edges, grid, cmap=palette, vmin=-limit, vmax=limit)
    period = "one year" if step == 1 else f"{step} years"
    ax.figure.colorbar(mesh, ax=ax, label=f"Net population change over {period} (%)")
    first_year, last_year = year_edges[[0, -1]]
    first_age, last_age = age_edges[[0, -1]]
    # A line of constant year minus age locates the same birth cohort as time passes.
    earliest, latest = first_year - last_age, last_year - first_age
    cohorts = range(10 * (earliest // 10 + 1), latest, 10)
    for cohort in cohorts or [(earliest + latest) // 2]:
        left = max(first_year, cohort + first_age)
        right = min(last_year, cohort + last_age)
        if left < right:
            ax.plot([left, right], [left - cohort, right - cohort],
                    color="0.25", linestyle=":", linewidth=0.8)
            ax.annotate(str(cohort), (left, left - cohort), xytext=(2, 2),
                        textcoords="offset points", fontsize=7, color="0.2")
    selection = projections.iloc[0]
    sex = {"T": "Both sexes", "F": "Female", "M": "Male"}.get(selection["Sex"], selection["Sex"])
    ax.set_title(f"{selection['DPTO_NOMBRE']} · {sex} · {selection['scenario']} scenario\n"
                 f"{selection['death_choice']} mortality · "
                 f"default TFR {selection['default_tfr_target']} · "
                 f"mortality improvement {selection['improvement_total']:.1%} · "
                 f"MA window {selection['ma_window']} age groups", loc="left", fontsize=11)
    ax.set(xlabel="Projection year (diagonals mark approximate years of birth)",
           ylabel="Age in years (lower edge of each starting age group)",
           xlim=(first_year, last_year), ylim=(first_age, last_age))
    if step > 1:
        ax.set_xticks(year_edges[::max(1, int(np.ceil((len(year_edges) - 1) / 10)))])
    else:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    return ax
