from pathlib import Path
import sys

import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_loaders import _load_config
from projection_config import validate_projection_inputs


def load(tmp_path, settings):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return _load_config(tmp_path, path)[0]


@pytest.mark.parametrize("annual,width", [(True, 1), (False, 5)])
def test_mode_supplies_consistent_timing(tmp_path, annual, width):
    cfg = load(tmp_path, {"unabridging": {"enabled": annual}})
    assert cfg["projections"]["period_years"] == cfg["projections"]["step_years"] == width


@pytest.mark.parametrize("annual,field,value", [
    (True, "step_years", 5), (True, "period_years", 0),
    (False, "period_years", 1), (False, "step_years", -5),
])
def test_explicit_timing_must_fit_model(tmp_path, annual, field, value):
    with pytest.raises(ValueError, match=rf"projections\.{field}"):
        load(tmp_path, {"unabridging": {"enabled": annual}, "projections": {field: value}})


@pytest.mark.parametrize("options,field", [
    ({"survival_method": "typo"}, "survival_method"),
    ({"end_year": 2017}, "end_year"),
    ({"flows_latest_year": 0}, "flows_latest_year"),
    ({"death_choices": []}, "death_choices"),
    ({"death_choices": ["EEVV", "EEVV"]}, "death_choices"),
    ({"death_choices": ["typo"]}, "death_choices"),
    ({"last_observed_year_by_death": {"EEVV": 2017}}, "last_observed_year_by_death.EEVV"),
    ({"last_observed_year_by_death": {"midpoint": 2019}}, "last_observed_year_by_death.midpoint"),
])
def test_projection_configuration_errors_name_the_field(tmp_path, options, field):
    with pytest.raises(ValueError, match=rf"projections\.{field}"):
        load(tmp_path, {"projections": options})


def test_cutoffs_fit_short_and_shifted_horizons(tmp_path):
    cfg = load(tmp_path, {"projections": {"start_year": 2020, "end_year": 2020, "flows_latest_year": 2019}})
    assert cfg["projections"]["last_observed_year_by_death"] == {
        "EEVV": 2023, "midpoint": 2020, "censo_2018": 2020,
    }
    cfg = load(tmp_path, {"projections": {"start_year": 2025, "death_choices": ["midpoint"]}})
    assert cfg["projections"]["last_observed_year_by_death"]["midpoint"] == 2025


def test_band_total_reconciliation_requires_single_age_expansion(tmp_path):
    with pytest.raises(ValueError, match=r"unabridging\.preserve_band_totals"):
        load(tmp_path, {"unabridging": {"enabled": False, "preserve_band_totals": True}})


def test_abridged_age_bins_accept_legacy_forms_and_set_the_step(tmp_path):
    cfg = load(tmp_path, {
        "unabridging": {"enabled": False},
        "age_bins": {"expected_bins": [["4+", "2-3"], "0-1"], "order": "0-1; 2-3; 4+"},
    })
    assert cfg["age_bins"]["expected_bins"] == cfg["age_bins"]["order"] == ["0-1", "2-3", "4+"]
    assert cfg["projections"]["step_years"] == cfg["projections"]["period_years"] == 2


@pytest.mark.parametrize("bins,field", [
    ({"order": []}, "order"),
    ({"order": [False]}, "order"),
    ({"order": ["0-4", "10-14", "15+"]}, "order"),
    ({"order": ["0-4", "5-9", "5-9", "10+"]}, "order"),
    ({"order": ["0-4", "5-9"]}, "order"),
    ({"expected_bins": ["0-4", "5+"], "order": ["0-4", "5-9", "10+"]}, "expected_bins"),
])
def test_invalid_abridged_grids_name_the_conflict(tmp_path, bins, field):
    with pytest.raises(ValueError, match=rf"age_bins\.{field}"):
        load(tmp_path, {"unabridging": {"enabled": False}, "age_bins": bins})


def test_null_age_bins_use_project_defaults(tmp_path):
    cfg = load(tmp_path, {"unabridging": {"enabled": False}, "age_bins": {"order": None, "expected_bins": None}})
    assert cfg["age_bins"]["order"][-1] == "80+"


def test_age_override_reports_annual_grid(tmp_path):
    with pytest.warns(UserWarning, match="age_bins applies only to abridged projections"):
        load(tmp_path, {"age_bins": {"order": ["0-4", "5+"]}})


def baseline_counts():
    return pd.DataFrame([
        (2018, "censo_2018", "poblacion_total"), (2018, "censo_2018", "defunciones"),
        (2018, "EEVV", "nacimientos"), (2018, "EEVV", "defunciones"),
    ], columns=["ANO", "FUENTE", "VARIABLE"])


@pytest.mark.parametrize("index,source,variable", [
    (0, "censo_2018", "poblacion_total"), (1, "censo_2018", "defunciones"),
    (2, "EEVV", "nacimientos"), (3, "EEVV", "defunciones"),
])
def test_midpoint_identifies_missing_baseline_input(tmp_path, index, source, variable):
    cfg = load(tmp_path, {"projections": {"death_choices": ["midpoint"]}})
    with pytest.raises(ValueError, match=rf"projections.start_year=2018.*{source} {variable}.*2018"):
        validate_projection_inputs(cfg, baseline_counts().drop(index))


def test_data_cutoff_checks_only_contributing_years_and_sources(tmp_path):
    counts = baseline_counts().drop(1)  # independent EEVV scenario needs no census deaths
    settings = {"projections": {"death_choices": ["EEVV"], "end_year": 2018}}
    validate_projection_inputs(load(tmp_path, settings), counts)

    settings["projections"]["end_year"] = 2030
    settings["unabridging"] = {"enabled": False}
    settings["projections"]["last_observed_year_by_death"] = {"EEVV": 2021}
    cfg = load(tmp_path, settings)
    with pytest.raises(ValueError, match=r"last_observed_year_by_death.EEVV=2021.*nacimientos.*2021.*2023"):
        validate_projection_inputs(cfg, counts)
    # The 2023 and 2028 steps consume 2021 births and carry forward the 2018 mortality table.
    counts.loc[4] = [2021, "EEVV", "nacimientos"]
    validate_projection_inputs(cfg, counts)
