"""Project a cohort across regions using DANE's midpoint exposure equations."""

import numpy as np
import pandas as pd


def project_regional_cohort(population, internal_rates, *, mortality_rates=None,
                            emigration_rates=None, immigrants=None, births=None,
                            interval_years=1.0):
    """Return regional stocks, person-years and events for one sex and birth cohort.

    population is a Series of starting counts indexed by region. internal_rates
    is a square DataFrame with destinations in rows and origins in columns. Its
    off-diagonal entries are moves per person-year and each column sums to zero
    (see migration.internal_migration_rates). Optional inputs are Series with
    the same regions. Mortality and external emigration are rates per person-year.
    External immigrants and births are counts over the entire interval.

    For a newborn cohort, start with zeros and supply births by region. For an
    open age group, combine both contributing starting cohorts before this step.
    """
    if not isinstance(population, pd.Series) or population.empty:
        raise ValueError("population must be a nonempty Series indexed by region")
    regions = population.index
    if regions.nlevels != 1 or not regions.is_unique or regions.hasnans:
        raise ValueError("population region labels must be unique and nonmissing")
    if not isinstance(internal_rates, pd.DataFrame):
        raise ValueError("internal_rates must be a labeled destination-by-origin DataFrame")

    def check_regions(index, name):
        if (index.nlevels != 1 or not index.is_unique or len(index) != len(regions)
                or not regions.isin(index).all()):
            raise ValueError(f"{name} must contain each population region exactly once")

    def region_values(series, name):
        if series is None:
            return np.zeros(len(regions))
        if not isinstance(series, pd.Series):
            raise ValueError(f"{name} must be a Series indexed by region")
        check_regions(series.index, name)
        values = series.reindex(regions).to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} must contain finite nonnegative values")
        return values

    check_regions(internal_rates.index, "internal_rates rows")
    check_regions(internal_rates.columns, "internal_rates columns")
    rates = internal_rates.loc[regions, regions].to_numpy(dtype=float, copy=True)
    diagonal = np.diag(rates).copy()
    np.fill_diagonal(rates, 0)
    if not np.isfinite(rates).all() or (rates < 0).any():
        raise ValueError("Off-diagonal internal migration rates must be finite and nonnegative")
    exits = rates.sum(axis=0)
    if not np.isfinite(diagonal).all() or not np.allclose(-diagonal, exits, atol=1e-12, rtol=1e-10):
        raise ValueError("Each internal migration diagonal must equal minus its origin's total exit rate")
    h = float(interval_years)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("interval_years must be finite and positive")

    start = region_values(population, "population")
    mortality = region_values(mortality_rates, "mortality_rates")
    emigration = region_values(emigration_rates, "emigration_rates")
    arrivals = region_values(immigrants, "immigrants")
    born = region_values(births, "births")
    generator = rates.copy()
    np.fill_diagonal(generator, -(exits + mortality + emigration))

    # End - start = G @ person_years + births + immigrants, with exposure
    # h * (start + end) / 2. Solve once for all the connected regions.
    half_change = (h / 2) * generator
    identity = np.eye(len(regions))
    rhs = (identity + half_change) @ start + born + arrivals
    end = np.linalg.solve(identity - half_change, rhs)
    if not np.isfinite(end).all():
        raise ValueError("Midpoint projection produced an invalid population; check rates and interval length")
    if (end < 0).any():
        # An origin can lose its entire cohort. A solve at that boundary can
        # leave a tiny negative remainder after subtracting its departures.
        scale = start + born + arrivals + np.abs(half_change) @ (start + np.abs(end))
        tolerance = len(regions) * np.finfo(float).eps * scale
        if (end < -tolerance).any():
            raise ValueError("Midpoint projection produced a negative population; check rates and interval length")
        end = np.maximum(end, 0.0)
    years = (h / 2) * (start + end)
    return pd.DataFrame({
        "population_start": start, "population_end": end, "person_years": years,
        "births": born, "deaths": mortality * years, "immigrants": arrivals,
        "emigrants": emigration * years, "internal_in": rates @ years,
        "internal_out": exits * years,
    }, index=regions)
