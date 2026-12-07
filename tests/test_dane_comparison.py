import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from figures_static_helpers import _dane_national_population, plot_proj


@pytest.mark.parametrize("sex,label,national_2018", [
    ("T", "Total", 48258494), ("F", "Mujeres", 24644330), ("M", "Hombres", 23614164),
])
def test_national_reference_matches_every_published_all_ages_total(sex, label, national_2018):
    source = pd.read_csv(ROOT / "data" / "Projections_DANE_NAL_2018_2070.csv")
    published = (source.loc[source["EDAD"].isna() & source["SEXO"].eq(label)]
                 .groupby("ANO")["POPULATION"].max())
    # Summing just the age detail must recover the independently reported totals.
    for frame in (source.dropna(subset=["EDAD"]), source.sample(frac=1, random_state=19)):
        totals = _dane_national_population(frame, sex)
        np.testing.assert_array_equal(totals.index, range(2018, 2071))
        np.testing.assert_array_equal(totals, published)
        assert totals.loc[2018] == national_2018


@pytest.mark.parametrize("ages,counts,message", [
    ([0, 0], [10, 15], "identify one national total"),
    ([0, 0, 0], [10, 15, 30], "identify one national total"),
    ([0, 1, None], [10, 15, 30], "all-ages total"),
])
def test_rejects_ambiguous_components_or_conflicting_all_ages(ages, counts, message):
    frame = pd.DataFrame({"ANO": 2020, "SEXO": "Total", "EDAD": ages, "POPULATION": counts})
    with pytest.raises(ValueError, match=message):
        _dane_national_population(frame, "T")


@pytest.mark.parametrize("geography", ["total_nacional", "BOGOTA"])
def test_plot_compares_matching_geography_sex_and_displayed_years(tmp_path, geography):
    projections = pd.DataFrame({
        "year": [2022, 2027, 2032], "Sex": "F", "DPTO_NOMBRE": geography,
        "death_choice": "EEVV", "default_tfr_target": 1.45, "improvement_total": 0.25,
        "ma_window": 5, "scenario": "mid", "population": [10, 12, 15],
    })
    reference_file = tmp_path / "reference.csv"
    if geography == "total_nacional":
        # A single national series also works when only all-ages totals are supplied.
        reference = pd.DataFrame({
            "ANO": [2020, 2022, 2023, 2027, 2027, 2030], "SEXO": ["Mujeres"] * 4 + ["Hombres", "Mujeres"],
            "EDAD": np.nan, "POPULATION": [14, 15, 16, 17, 31, 25],
        })
        reference.to_csv(reference_file, index=False)
    try:
        plot_proj(projections, "F", "EEVV", geography, 1.45, 0.25, 5, 2030,
                  "a.", tmp_path / "plot.pdf", ["red", "green", "blue"], dane_path=reference_file)
        fig = plt.gcf()
        dane = [line for line in fig.axes[0].lines if line.get_label() == "DANE"]
        assert "2022–2027" in fig.texts[0].get_text()
        if geography == "total_nacional":
            assert len(dane) == 1
            np.testing.assert_array_equal(dane[0].get_xdata(), [2022, 2027])
            np.testing.assert_array_equal(dane[0].get_ydata(), [15, 17])
        else:
            assert not dane
    finally:
        plt.close("all")
