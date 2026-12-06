"""Validation and inclusive parameter grids for projection scenarios."""

import math
import re
import sys
import warnings
from fractions import Fraction
from string import Formatter


_DISTRIBUTIONS = {"beta", "normal", "pert", "uniform"}


def _grid_size(bounds, step):
    # YAML decimal values such as 0.1 should give an exact endpoint. Computing
    # the length before iterating also avoids an unbounded floating-point loop.
    distance = abs(Fraction(str(bounds["stop"])) - Fraction(str(bounds["start"])))
    return math.ceil(distance / abs(Fraction(str(step)))) + 1


def sweep_values(section, field, default_step):
    """Build a validated inclusive grid in either direction, or use the scalar."""
    bounds = section.get(f"{field}_range")
    if bounds is None:
        return [section[field]]
    start, stop = bounds["start"], bounds["stop"]
    if start == stop:
        return [start]
    step = abs(bounds.get("step", default_step))
    size = _grid_size(bounds, step)
    increment = Fraction(str(step)) if stop > start else -Fraction(str(step))
    first = Fraction(str(start))
    cast = int if field == "ma_window" else float
    values = [start]
    for i in range(1, size - 1):
        value = cast(first + i * increment)
        # A fractional final step can round onto its endpoint.
        if value != stop:
            values.append(value)
    values.append(stop)
    return values


def _validate_sweeps(cfg):
    for section, field, default_step in (
        ("fertility", "default_tfr_target", 0.02),
        ("mortality", "improvement_total", 0.05),
        ("mortality", "ma_window", 1),
    ):
        bounds = cfg[section].get(f"{field}_range")
        if bounds is None:
            continue
        path = f"{section}.{field}_range"
        for endpoint in ("start", "stop"):
            if endpoint not in bounds:
                raise ValueError(f"{path}.{endpoint} is required")
            value = bounds[endpoint]
            if field == "default_tfr_target" and value <= 0:
                raise ValueError(f"{path}.{endpoint} must be positive")
            if field == "improvement_total" and not 0 <= value < 1:
                raise ValueError(f"{path}.{endpoint} must be in [0, 1)")
            if field == "ma_window" and value < 1:
                raise ValueError(f"{path}.{endpoint} must be at least 1")
        step = bounds.get("step", default_step)
        if step == 0:
            raise ValueError(f"{path}.step must be nonzero")
        start, stop = bounds["start"], bounds["stop"]
        unusual = set()
        if field == "default_tfr_target":
            unusual = {v for v in (start, stop) if not 0.5 <= v <= 5}
        elif field == "improvement_total":
            unusual = {v for v in (start, stop) if v > 0.6}
        unusual.discard(cfg[section][field])  # already checked by the scalar validator
        if unusual:
            warnings.warn(f"{path} has unusually high or low bounds {sorted(unusual)}. Check the range.")
        if field == "ma_window" and start != stop and not cfg["mortality"]["use_ma"]:
            raise ValueError(f"{path} can vary only when mortality.use_ma is true")
        largest = max(start, stop)
        if field != "ma_window" and start != stop:
            spacing = largest - math.nextafter(largest, -math.inf)
            if abs(step) < spacing:
                raise ValueError(f"{path}.step is too small to distinguish adjacent values")
        if _grid_size(bounds, step) > sys.maxsize:
            raise ValueError(f"{path}.step produces too many values to represent")


def _record_label(label, seen, path):
    # main_wrapper drops this suffix in every output table.
    name = label.removesuffix("_omissions")
    if not name.strip():
        raise ValueError(f"{path} gives an empty scenario name after removing '_omissions'")
    if name in seen:
        raise ValueError(f"{path} gives the duplicate scenario name {name!r}. Choose distinct labels.")
    seen.add(name)


def _validate_draws(draws, active):
    count = draws["num_draws"]
    distributions = draws["dist_types"]
    if count < 0 or (active and count == 0):
        raise ValueError("runs.draws.num_draws must be positive in draws mode")
    if active and not distributions:
        raise ValueError("runs.draws.dist_types must contain a distribution in draws mode")
    if active and count * len(distributions) > sys.maxsize:
        raise ValueError("runs.draws.num_draws and runs.draws.dist_types produce too many tasks to represent")
    names = [name.lower() for name in distributions]
    for i, name in enumerate(names):
        if name not in _DISTRIBUTIONS:
            raise ValueError(f"runs.draws.dist_types[{i}] must be one of {', '.join(sorted(_DISTRIBUTIONS))}")
    if len(set(names)) != len(names):
        raise ValueError("runs.draws.dist_types must contain distinct distributions")

    pattern = draws["label_pattern"]
    path = "runs.draws.label_pattern"
    fields = set()
    lossless = True
    try:
        for _, field, spec, conversion in Formatter().parse(pattern):
            if field is not None and (field not in {"dist", "i"} or "{" in spec or "}" in spec):
                raise ValueError("use only {dist} and {i} fields with fixed format specifications")
            fields.add(field)
            if (conversion is not None or (field == "dist" and spec)
                    or (field == "i" and not re.fullmatch(r"(?:0[1-9][0-9]*)?d?", spec))):
                lossless = False
        # Even an inactive draw configuration should contain a usable template.
        pattern.format(dist="uniform", i=0)
    except (ValueError, IndexError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"{path} is invalid ({exc})") from exc
    if active:
        if count > 1 and "i" not in fields:
            raise ValueError(f"{path} must include {{i}} to distinguish multiple draws")
        if len(distributions) > 1 and "dist" not in fields:
            raise ValueError(f"{path} must include {{dist}} to distinguish multiple distributions")
        seen = set()
        # Full distribution names are alphabetic and decimal indices retain
        # every digit, so this common template cannot collide across indices.
        # Other Python format specifications can truncate either dimension.
        indices = range(1 if lossless else count)
        for dist in distributions:
            for i in indices:
                try:
                    label = pattern.format(dist=dist, i=i)
                except (ValueError, TypeError, OverflowError) as exc:
                    raise ValueError(f"{path} cannot format draw {i} ({exc})") from exc
                _record_label(label, seen, path)


def validate_scenario_config(cfg, *, run_mode=None):
    """Validate run mode, scenario identities, worker count and parameter sweeps."""
    runs = cfg["runs"]
    mode = runs["mode"]
    if mode not in {"draws", "no_draws"}:
        raise ValueError("runs.mode must be 'draws' or 'no_draws'")
    if run_mode is not None:
        if run_mode not in {"draws", "no_draws"}:
            raise ValueError("run mode override must be 'draws' or 'no_draws'")
        mode = runs["mode"] = run_mode
    if cfg.get("parallel", {}).get("processes", 1) < 1:
        raise ValueError("parallel.processes must be at least 1")

    tasks = runs["no_draws_tasks"]
    if mode == "no_draws" and not tasks:
        raise ValueError("runs.no_draws_tasks must contain a task in no_draws mode")
    seen = set()
    for i, task in enumerate(tasks):
        path = f"runs.no_draws_tasks[{i}]"
        if task.get("sample_type") not in {"low", "mid", "high"}:
            raise ValueError(f"{path}.sample_type must be 'low', 'mid', or 'high'")
        if task.get("distribution") is not None:
            raise ValueError(f"{path}.distribution must be null for a deterministic run")
        if "label" not in task:
            raise ValueError(f"{path}.label is required")
        _record_label(task["label"], seen, f"{path}.label")
    _validate_draws(runs["draws"], mode == "draws")
    _validate_sweeps(cfg)
