from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_loaders import return_default_config
from scenario_config import sweep_values, validate_scenario_config


@pytest.mark.parametrize("field, value, error", [
    ("mode", "maybe", r"runs\.mode"),
    ("no_draws_tasks", [], r"runs\.no_draws_tasks"),
    ("no_draws_tasks", [{"sample_type": "median", "label": "scenario"}], r"\[0\]\.sample_type"),
    ("no_draws_tasks", [{"sample_type": "low", "label": "x", "distribution": "normal"}],
     r"\[0\]\.distribution"),
    ("no_draws_tasks", [{"sample_type": "low", "label": "x"},
                        {"sample_type": "high", "label": "x_omissions"}], r"\[1\]\.label"),
])
def test_invalid_run_configuration(field, value, error):
    cfg = return_default_config()
    cfg["runs"][field] = value
    with pytest.raises(ValueError, match=error):
        validate_scenario_config(cfg)


@pytest.mark.parametrize("field, value", [
    ("num_draws", 0), ("dist_types", []), ("dist_types", ["poisson"]),
    ("dist_types", ["Beta", "beta"]), ("label_pattern", "{unknown}"),
    ("label_pattern", "{i"), ("label_pattern", "{i:bad}"),
    ("label_pattern", "{dist}"), ("label_pattern", "{i}"),
    ("label_pattern", "{dist:.0}{i}"),
])
def test_invalid_draw_configuration(field, value):
    cfg = return_default_config()
    cfg["runs"]["mode"] = "draws"
    cfg["runs"]["draws"] = {"num_draws": 3, "dist_types": ["uniform", "pert"],
                            "label_pattern": "{dist}_{i:02d}", field: value}
    with pytest.raises(ValueError, match=rf"runs\.draws\.{field}"):
        validate_scenario_config(cfg)


def test_label_needs_only_varying_dimensions_and_inactive_tasks_can_be_empty():
    cfg = return_default_config()
    cfg["runs"].update(mode="draws", no_draws_tasks=[])
    cfg["runs"]["draws"] = {"num_draws": 3, "dist_types": ["Normal"], "label_pattern": "draw-{i:03d}"}
    validate_scenario_config(cfg)
    cfg["runs"]["draws"].update(num_draws=1, label_pattern="one draw")
    validate_scenario_config(cfg)


def test_checking_a_large_decimal_draw_grid_does_not_construct_every_label(monkeypatch):
    import scenario_config

    def limited_range(size):
        assert size <= 2, "validation enumerated the requested draw grid"
        return range(size)

    monkeypatch.setattr(scenario_config, "range", limited_range, raising=False)
    cfg = return_default_config()
    cfg["runs"]["mode"] = "draws"
    cfg["runs"]["draws"].update(num_draws=10_000_000, label_pattern="{dist}-{i:08d}")
    validate_scenario_config(cfg)


def test_implausible_sweep_bounds_get_one_advisory():
    cfg = return_default_config()
    cfg["fertility"]["default_tfr_target_range"] = {"start": 8, "stop": 8}
    with pytest.warns(UserWarning, match=r"fertility\.default_tfr_target_range") as caught:
        validate_scenario_config(cfg)
    assert len(caught) == 1


@pytest.mark.parametrize("section,field,bounds,error", [
    ("fertility", "default_tfr_target", {"start": 0, "stop": 2}, "start"),
    ("mortality", "improvement_total", {"start": 0.2, "stop": 1}, "stop"),
    ("mortality", "ma_window", {"start": 5, "stop": 0}, "stop"),
    ("mortality", "ma_window", {"start": 5}, "stop"),
    ("fertility", "default_tfr_target", {"start": 1.7, "stop": 1.8, "step": 0}, "step"),
    ("fertility", "default_tfr_target", {"start": 1.7, "stop": 1.8, "step": 1e-300}, "step"),
    ("fertility", "default_tfr_target", {"start": 1., "stop": 1.0000000000000004, "step": 1.2e-16}, "step"),
])
def test_invalid_sweep(section, field, bounds, error):
    cfg = return_default_config()
    cfg[section][field + "_range"] = bounds
    with pytest.raises(ValueError, match=rf"{section}\.{field}_range\.{error}"):
        validate_scenario_config(cfg)


def test_window_sweep_requires_smoothing_and_workers_must_be_positive():
    cfg = return_default_config()
    cfg["mortality"].update(use_ma=False, ma_window_range={"start": 1, "stop": 3})
    with pytest.raises(ValueError, match=r"mortality\.use_ma"):
        validate_scenario_config(cfg)
    cfg["mortality"]["ma_window_range"]["stop"] = 1
    cfg["parallel"] = {"processes": 0}
    with pytest.raises(ValueError, match=r"parallel\.processes"):
        validate_scenario_config(cfg)


@pytest.mark.parametrize("field,bounds,default_step,expected", [
    ("default_tfr_target", {"start": 1.25, "stop": 1.45, "step": 0.05}, 0.02,
     [1.25, 1.30, 1.35, 1.40, 1.45]),
    ("improvement_total", {"start": 0.1, "stop": 0.30000000000000004, "step": 0.20000000000000003},
     0.05, [0.1, 0.30000000000000004]),
    ("improvement_total", {"start": 0.14, "stop": 0.01}, 0.05, [0.14, 0.09, 0.04, 0.01]),
    ("ma_window", {"start": 7, "stop": 2, "step": -2}, 1, [7, 5, 3, 2]),
    ("ma_window", {"start": 2, "stop": 7, "step": 10}, 1, [2, 7]),
    ("ma_window", {"start": 5, "stop": 5}, 1, [5]),
    ("default_tfr_target", None, 0.02, [1.5]),
])
def test_sweep_includes_every_requested_value(field, bounds, default_step, expected):
    assert sweep_values({field: 1.5, field + "_range": bounds}, field, default_step) == expected
