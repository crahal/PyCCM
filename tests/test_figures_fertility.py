import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
from matplotlib import pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from figures_static_helpers import plot_tfr, plot_tfr_converge


def test_figures_show_the_selected_full_fertility_schedule(tmp_path):
    abridged = pd.DataFrame({
        "EDAD": ["10-14", "15-19", "50-54"], "asfr": [0.01, 0.08, 0.02],
        "DPTO_NOMBRE": "A", "Sex": "F", "year": 2023, "scenario": "mid",
        "death_choice": "EEVV", "default_tfr_target": 1.3, "ma_window": 5,
    })
    annual = abridged.loc[abridged.index.repeat(5)].copy()
    annual["EDAD"] = [str(x) for lo in (10, 15, 50) for x in range(lo, lo + 5)]
    annual["year"] = 2024
    other = abridged.assign(scenario="high", death_choice="censo_2018",
                             default_tfr_target=3.2, asfr=0.2)
    rates = pd.concat([other, abridged, annual], ignore_index=True)
    plot_tfr(rates, [], 2023, tmp_path / "level.pdf", scenario="mid", death_choice="EEVV")
    ax = plt.gca()
    assert ax.patches[0].get_height() == pytest.approx(0.55)
    assert "year=2023" in ax.get_title()
    plt.close(ax.figure)

    plot_tfr_converge(rates, "mid", "EEVV", tmp_path / "convergence.pdf")
    ax = plt.gca()
    line, target = ax.lines
    np.testing.assert_array_equal(line.get_xdata(), [2023, 2024])
    np.testing.assert_allclose(line.get_ydata(), [0.55, 0.55])
    np.testing.assert_allclose(target.get_ydata(), 1.3)
    plt.close(ax.figure)


def test_figures_reject_ambiguous_fertility_schedules(tmp_path):
    rows = pd.DataFrame({
        "EDAD": ["15-19", "15-19"], "asfr": [0.08, 0.08], "DPTO_NOMBRE": "A",
        "Sex": "F", "year": 2018, "scenario": "high", "death_choice": "EEVV",
        "default_tfr_target": [1.3, 1.5],
    })
    with pytest.raises(ValueError, match="single combination"):
        plot_tfr(rows, [], 2018, tmp_path / "level.pdf")
    with pytest.raises(ValueError, match="Multiple fertility rates"):
        plot_tfr_converge(rows.drop(columns="default_tfr_target"), "high", "EEVV",
                          tmp_path / "convergence.pdf")
