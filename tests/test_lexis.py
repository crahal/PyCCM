"""Cohort pairs and displayed cells in the age-period diagnostic."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lexis import SERIES_COLUMNS, cohort_population_change, plot_lexis_cohort_change


def series(rows):
    return pd.DataFrame(rows, columns=["year", "EDAD", "population"]).assign(
        DPTO_NOMBRE="BOGOTA", Sex="T", scenario="mid", death_choice="EEVV",
        default_tfr_target=1.8, improvement_total=0.1, ma_window=5,
    )


def test_annual_cohort_follows_people_already_alive_to_next_closed_age():
    data = series([
        (2020, "0", 200), (2020, "1", 100), (2020, "2", 75), (2020, "3+", 50),
        (2021, "0", 850), (2021, "1", 180), (2021, "2", 105), (2021, "3+", 80),
    ])
    data["population"] = data["population"].astype("uint32")
    pairs = cohort_population_change(data.sample(frac=1, random_state=2))
    assert pairs["age"].tolist() == [0, 1]
    assert pairs["end_age"].tolist() == [1, 2]
    assert pairs["percent_change"].tolist() == [-10, 5]


def test_abridged_cohorts_preserve_counts_and_reference_period_with_missing_year():
    data = series([
        (2018, "0-4", 200), (2018, "5-9", 0), (2018, "10-14", 40),
        (2023, "0-4", 999), (2023, "5-9", 180), (2023, "10-14", 10),
        (2033, "5-9", 60), (2033, "10-14", 80),
    ])
    pairs = cohort_population_change(data)
    assert pairs[["year", "end_year"]].values.tolist() == [[2018, 2023], [2018, 2023]]
    assert pairs["end_age"].tolist() == [5, 10]
    assert pairs["population_start"].tolist() == [200, 0]
    assert pairs["population_end"].tolist() == [180, 10]
    assert pairs.loc[0, "percent_change"] == -10
    assert np.isnan(pairs.loc[1, "percent_change"])


def test_missing_age_and_count_are_distinct_from_observed_zero():
    data = series([(2018, 0, 20), (2018, 1, 39), (2018, 2, 50), (2019, 2, None), (2019, 3, 0)])
    pairs = cohort_population_change(data)
    assert pairs["age"].tolist() == [1, 2]
    assert np.isnan(pairs.loc[0, "percent_change"])
    assert pairs.loc[1, "percent_change"] == -100


def test_ten_year_bands_use_their_own_step_and_plot_label():
    import matplotlib.pyplot as plt

    data = series([
        (2020, "0-9", 100), (2020, "10-19", 65), (2020, "20+", 80),
        (2030, "0-9", 25), (2030, "10-19", 90), (2030, "20+", 142),
    ])
    pairs = cohort_population_change(data)
    assert pairs[["age", "end_age", "end_year", "percent_change"]].values.tolist() == [
        [0, 10, 2030, -10]
    ]
    ax = plot_lexis_cohort_change(data)
    try:
        assert ax.figure.axes[1].get_ylabel() == "Net population change over 10 years (%)"
        assert "MA window 5 age groups" in ax.get_title(loc="left")
        np.testing.assert_array_equal(ax.get_xticks(), [2020, 2030])
    finally:
        plt.close(ax.figure)


@pytest.mark.parametrize("column", SERIES_COLUMNS)
def test_a_series_must_have_one_value_for_every_assumption(column):
    data = series([(2018, "0", 250), (2019, "1", 300)])
    data[column] = ["first", "second"]
    with pytest.raises(ValueError, match="Select one"):
        cohort_population_change(data)


def test_duplicate_counts_are_rejected():
    data = series([(2018, "0", 20), (2018, 0, 20), (2019, 1, 30)])
    with pytest.raises(ValueError, match="Multiple population counts"):
        cohort_population_change(data)


def test_plot_leaves_gap_gray_and_centers_color_scale_on_no_change():
    import matplotlib.pyplot as plt

    data = series([(2019, "0", 20), (2020, "1", 22), (2022, "0", 4), (2023, "1", 2)])
    ax = plot_lexis_cohort_change(data)
    try:
        mesh = ax.collections[0]
        np.testing.assert_array_equal(np.ma.getmaskarray(mesh.get_array()).ravel(),
                                      [False, True, True, False])
        assert mesh.get_clim() == (-50, 50)
        assert any(text.get_text() == "2020" for text in ax.texts)
    finally:
        plt.close(ax.figure)
