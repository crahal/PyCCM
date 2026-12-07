"""Validate the time and age grids used by the cohort projection."""

import re
import warnings

from helpers import _coerce_list, _single_year_bins


def default_abridged_age_bins():
    return [f"{age}-{age + 4}" for age in range(0, 80, 5)] + ["80+"]


def _age_labels(value, key):
    labels = _coerce_list(value)
    if not labels:
        raise ValueError(f"age_bins.{key} must contain age bands from age zero to an open-ended final band")
    # _coerce_list also supports legacy delimited strings and nested YAML lists.
    labels = [str(label).strip() for label in labels]
    if len(set(labels)) != len(labels):
        raise ValueError(f"age_bins.{key} contains duplicate age bands")
    if any(re.fullmatch(r"[0-9]+(?:-[0-9]+|\+)?", label) is None for label in labels):
        raise ValueError(f"age_bins.{key} requires labels such as '0-4', '5-9', and '10+'")
    return labels


def _validate_age_bins(cfg, supplied):
    overrides = {
        key: _age_labels(value, key)
        for key, value in supplied.get("age_bins", {}).items()
        if value is not None
    }
    if "order" in overrides:
        order = overrides["order"]
    elif "expected_bins" in overrides:
        order = sorted(overrides["expected_bins"], key=lambda label: int(re.match(r"[0-9]+", label)[0]))
    else:
        order = default_abridged_age_bins()

    key = "order" if "order" in overrides else "expected_bins"
    if len(order) < 2 or (order[0] != "0" and not re.fullmatch(r"0-[0-9]+", order[0])):
        raise ValueError(f"age_bins.{key} must start at age zero and end with an open-ended band")
    width = 1 if order[0] == "0" else int(order[0].split("-")[1]) + 1
    for i, label in enumerate(order):
        lo = i * width
        if i == len(order) - 1:
            expected = f"{lo}+"
        elif width == 1:
            expected = str(lo)
        else:
            expected = f"{lo}-{lo + width - 1}"
        if label != expected:
            raise ValueError(
                f"age_bins.{key}[{i}] should be {expected!r}, got {label!r}. "
                "Use contiguous, equal-width age bands and an open-ended final band."
            )
    if "expected_bins" in overrides and set(overrides["expected_bins"]) != set(order):
        raise ValueError("age_bins.expected_bins and age_bins.order must contain the same age bands")
    cfg["age_bins"] = {"expected_bins": list(order), "order": order}

    if cfg["unabridging"]["enabled"] and overrides and order != _single_year_bins():
        warnings.warn(
            "age_bins applies only to abridged projections. With unabridging.enabled: true, "
            "the model uses single ages 0 through 89 and 90+.",
            stacklevel=2,
        )
    return width


def validate_projection_config(cfg, supplied):
    """Resolve mode-dependent defaults and reject inconsistent projection options."""
    projections = cfg["projections"]
    given = supplied.get("projections", {})
    width = _validate_age_bins(cfg, supplied)
    annual = cfg["unabridging"]["enabled"]
    if projections["survival_method"] not in ("survivorship", "person_years"):
        raise ValueError("projections.survival_method must be 'survivorship' or 'person_years'")
    if not annual and cfg["unabridging"]["preserve_band_totals"]:
        raise ValueError("unabridging.preserve_band_totals requires unabridging.enabled")
    step = 1 if annual else width
    for key in ("step_years", "period_years"):
        if key in given and projections[key] != step:
            reason = "single-year projections" if annual else "the width of the configured age bands"
            raise ValueError(f"projections.{key} must be {step} to match {reason}")
        projections[key] = step

    for key in ("start_year", "end_year", "flows_latest_year"):
        if projections[key] < 1:
            raise ValueError(f"projections.{key} must be a positive calendar year")
    start = projections["start_year"]
    if projections["end_year"] < start:
        raise ValueError("projections.end_year must be at or after projections.start_year")

    choices = projections["death_choices"]
    supported = ("EEVV", "censo_2018", "midpoint")
    if not choices or any(source not in supported for source in choices):
        raise ValueError(f"projections.death_choices must select one or more of {', '.join(supported)}")
    if len(choices) != len(set(choices)):
        raise ValueError("projections.death_choices must contain each selected source only once")

    cutoffs = projections["last_observed_year_by_death"]
    given_cutoffs = given.get("last_observed_year_by_death", {})
    for source in ("censo_2018", "midpoint"):
        if source not in given_cutoffs:
            cutoffs[source] = start
    for source, year in cutoffs.items():
        path = f"projections.last_observed_year_by_death.{source}"
        if year < 1:
            raise ValueError(f"{path} must be a positive calendar year")
        if source in choices:
            if source == "EEVV" and year < start:
                raise ValueError(f"{path} must be at or after projections.start_year for the observed baseline")
            if source != "EEVV" and year != start:
                raise ValueError(f"{path} must equal projections.start_year because {source} uses the census baseline")


def validate_projection_inputs(cfg, conteos):
    """Check that the configured source and year combinations exist in the input."""
    columns = ["ANO", "FUENTE", "VARIABLE"]
    missing = set(columns).difference(conteos.columns)
    if missing:
        raise ValueError(f"paths.data_dir/conteos.rds is missing input columns: {', '.join(sorted(missing))}")
    available = set(conteos[columns].drop_duplicates().itertuples(index=False, name=None))
    projections = cfg["projections"]
    start = projections["start_year"]
    choices = projections["death_choices"]
    baseline = [("censo_2018", "poblacion_total"), ("EEVV", "nacimientos")]
    if "censo_2018" in choices or "midpoint" in choices:
        baseline.append(("censo_2018", "defunciones"))
    if "EEVV" in choices or "midpoint" in choices:
        baseline.append(("EEVV", "defunciones"))
    for source, variable in baseline:
        if (start, source, variable) not in available:
            raise ValueError(
                f"projections.start_year={start} with projections.death_choices={choices} "
                f"requires {source} {variable} records for {start} in conteos.rds"
            )

    # EEVV can carry the last usable mortality table across sparse death years.
    # Its births still supply the maternal age labels and sex ratio each step.
    if "EEVV" in choices:
        cutoff = projections["last_observed_year_by_death"]["EEVV"]
        step = projections["step_years"]
        for year in range(start + step, projections["end_year"] + 1, step):
            observed = min(year, cutoff)
            if (observed, "EEVV", "nacimientos") not in available:
                raise ValueError(
                    f"projections.last_observed_year_by_death.EEVV={cutoff} requires "
                    f"EEVV nacimientos records for {observed} in conteos.rds for the {year} step"
                )
            if observed == cutoff:
                break
