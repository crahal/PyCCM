# src/migration.py


import numpy as np
import pandas as pd
from typing import Optional

EDAD_ORDER = [
    '0-4','5-9','10-14','15-19','20-24','25-29',
    '30-34','35-39','40-44','45-49','50-54','55-59',
    '60-64','65-69','70-74','75-79','80+'
]


def allocate_net_migration(national_flow: pd.Series, populations: pd.DataFrame) -> pd.DataFrame:
    """Distribute one sex's signed age-specific migrant counts across department columns."""
    if (not populations.index.is_unique or not populations.columns.is_unique
            or not national_flow.index.is_unique
            or not populations.index.difference(national_flow.index).empty
            or not national_flow.index.difference(populations.index).empty):
        raise ValueError("Expected unique departments and matching, unique migration and population ages.")
    flow = national_flow.reindex(populations.index).to_numpy(dtype=float)
    population = populations.to_numpy(dtype=float)
    if not np.isfinite(flow).all() or not np.isfinite(population).all():
        raise ValueError("Migration flows and department populations must be finite.")
    if (population < 0).any():
        raise ValueError("Department populations used to allocate migration must be nonnegative.")

    totals = population.sum(axis=1, keepdims=True)
    weights = np.divide(population, totals, out=np.zeros_like(population), where=totals > 0)
    empty = totals[:, 0] == 0
    if (empty & (flow < 0)).any():
        ages = populations.index[empty & (flow < 0)].tolist()
        raise ValueError(f"Cannot allocate net emigration from empty age cohorts {ages}.")
    # People can arrive in a previously empty cohort. Use the distribution
    # across departments for this sex over all ages in that case.
    arrivals = empty & (flow > 0)
    if arrivals.any():
        by_department = population.sum(axis=0)
        if by_department.sum() == 0:
            raise ValueError("Cannot allocate net immigration without departmental exposure for this sex.")
        weights[arrivals] = by_department / by_department.sum()
    return pd.DataFrame(weights * flow[:, None], index=populations.index, columns=populations.columns)


def internal_migration_rates(transition_counts: pd.DataFrame, interval_years: float = 1.0) -> pd.DataFrame:
    """Estimate midpoint transition rates from a closed origin–destination count matrix.

    Columns identify regions of origin, rows identify destinations, and the
    diagonal counts residents who stayed. Supply a complete matrix for one sex,
    age and observation interval. The returned columns sum to zero. Rates are
    measured per person-year.
    """
    if not np.isfinite(interval_years) or interval_years <= 0:
        raise ValueError("interval_years must be finite and positive.")
    origins, destinations = transition_counts.columns, transition_counts.index
    if (transition_counts.empty or origins.nlevels != 1 or destinations.nlevels != 1
            or not origins.is_unique or not destinations.is_unique
            or origins.hasnans or destinations.hasnans or len(origins) != len(destinations)
            or not origins.difference(destinations).empty):
        raise ValueError("Origins and destinations must be the same nonempty set of unique region labels.")
    counts = transition_counts.reindex(index=origins).to_numpy(dtype=float)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("Transition counts must be finite and nonnegative, including stayers.")
    totals = counts.sum(axis=0)
    if (totals == 0).any():
        raise ValueError("Each origin must have positive observed exposure.")
    probability = counts / totals
    identity = np.eye(len(origins))
    # Solve R h (P + I) = 2 (P - I) without forming the inverse.
    try:
        rates = 2 * np.linalg.solve((probability + identity).T, (probability - identity).T).T
    except np.linalg.LinAlgError as exc:
        raise ValueError("P + I is singular; the midpoint migration rates are unidentified.") from exc
    np.fill_diagonal(rates, 0.0)
    if (rates < -1e-12).any():
        raise ValueError("These transition counts imply negative off-diagonal midpoint rates.")
    np.maximum(rates, 0.0, out=rates)
    np.fill_diagonal(rates, -rates.sum(axis=0))
    return pd.DataFrame(rates / interval_years, index=origins.rename(destinations.name), columns=origins)


def create_migration_frame(conteos: pd.DataFrame, year: Optional[int] = 2018) -> pd.DataFrame:
    """
    Build a national (ANO, EDAD, SEXO) panel with:
      inmigracion_F, emigracion_F, net_migration, poblacion_total, net_mig_rate.

    Inputs consumed from `conteos`:
      - VARIABLE in {"poblacion_total", "flujo_inmigracion", "flujo_emigracion"}
      - ANO, EDAD, SEXO, VALOR

    If `year` is not None, the returned panel is filtered to that ANO; otherwise all years are returned.
    """

    IN = "flujo_inmigracion"
    OUT = "flujo_emigracion"

    df = conteos.copy()

    # Coerce numerics & normalize labels
    df["VALOR"] = pd.to_numeric(df["VALOR"], errors="coerce").fillna(0.0)
    df["ANO"] = pd.to_numeric(df["ANO"], errors="coerce").astype("Int64")
    df["SEXO"] = pd.to_numeric(df["SEXO"], errors="coerce").astype("Int64")
    df["EDAD"] = df["EDAD"].astype(str).str.strip()

    # Population by (ANO, EDAD, SEXO) -- national totals (sum over DPTO)
    pop_nat = (
        df.loc[df["VARIABLE"] == "poblacion_total", ["ANO", "EDAD", "SEXO", "VALOR"]]
          .groupby(["ANO","EDAD","SEXO"], as_index=False)["VALOR"].sum()
          .rename(columns={"VALOR": "poblacion_total"})
    )

    # Migration movements (entries/exits), national totals
    mig = df.loc[df["VARIABLE"].isin([IN, OUT]), ["ANO","EDAD","SEXO","VARIABLE","VALOR"]]

    # Pivot to wide with zeros for missing categories
    mig_nat = (
        pd.pivot_table(
            mig,
            index=["ANO","EDAD","SEXO"],
            columns="VARIABLE",
            values="VALOR",
            aggfunc="sum",
            fill_value=0.0,
        )
        .reset_index()
        .rename(columns={IN: "inmigracion_F", OUT: "emigracion_F"})
    )

    # Ensure both migration columns exist (in case one is entirely absent)
    for col in ["inmigracion_F", "emigracion_F"]:
        if col not in mig_nat.columns:
            mig_nat[col] = 0.0

    # Merge population and movements; keep population grid
    nat_age_sex = pop_nat.merge(mig_nat, on=["ANO","EDAD","SEXO"], how="left")
    nat_age_sex[["inmigracion_F","emigracion_F"]] = nat_age_sex[["inmigracion_F","emigracion_F"]].fillna(0.0)

    # Derived quantities
    nat_age_sex["net_migration"] = nat_age_sex["inmigracion_F"] - nat_age_sex["emigracion_F"]
    denom = pd.to_numeric(nat_age_sex["poblacion_total"], errors="coerce")
    nat_age_sex["net_mig_rate"] = np.where(denom > 0, nat_age_sex["net_migration"] / denom, np.nan)

    # Ordered ages, numeric SEXO
    nat_age_sex["EDAD"] = pd.Categorical(nat_age_sex["EDAD"], categories=EDAD_ORDER, ordered=True)
    nat_age_sex["SEXO"] = pd.to_numeric(nat_age_sex["SEXO"], errors="coerce")

    out_cols = [
        "ANO","EDAD","SEXO","inmigracion_F","emigracion_F",
        "net_migration","poblacion_total","net_mig_rate"
    ]
    out_cols = [c for c in out_cols if c in nat_age_sex.columns]

    panel = (
        nat_age_sex[out_cols]
        .sort_values(["ANO","EDAD","SEXO"], kind="mergesort")
        .reset_index(drop=True)
    )

    if year is not None:
        panel = panel[panel["ANO"] == year].reset_index(drop=True)

    return panel
