import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from migration import internal_migration_rates
from multiregional import project_regional_cohort


def test_closed_migration_reproduces_observed_destinations():
    counts = pd.DataFrame([[90, 3], [10, 47]], index=["A", "B"], columns=["A", "B"])
    rates = internal_migration_rates(counts, interval_years=5)
    result = project_regional_cohort(counts.sum(axis=0), rates.loc[["B", "A"]], interval_years=5)
    np.testing.assert_allclose(result.population_end, [93, 57])
    np.testing.assert_allclose(result.internal_in - result.internal_out, [-7, 7])


def test_external_events_and_births_balance_in_each_region():
    start = pd.Series([0., 40.], index=["B", "A"])
    rates = pd.DataFrame([[-0.1, 0.02], [0.1, -0.02]], index=["A", "B"], columns=["A", "B"])
    deaths = pd.Series({"A": 0.05, "B": 0.02})
    result = project_regional_cohort(start, rates, mortality_rates=deaths,
                                     emigration_rates=deaths / 2,
                                     births=pd.Series({"A": 2., "B": 3.}),
                                     immigrants=pd.Series({"A": 0., "B": 2.}), interval_years=2)
    np.testing.assert_allclose(result.person_years, start + result.population_end)
    np.testing.assert_allclose(result.deaths, result.person_years * deaths.reindex(start.index))
    np.testing.assert_allclose(result.population_end, start + result.births - result.deaths
                               + result.immigrants - result.emigrants + result.internal_in - result.internal_out)
    assert result.internal_in.sum() == pytest.approx(result.internal_out.sum())


def test_entire_cohort_can_leave_a_region():
    counts = pd.DataFrame([[0, 0, 0], [128, 94, 232], [263, 409, 267]])
    result = project_regional_cohort(counts.sum(), internal_migration_rates(counts))
    assert result.population_end.iloc[0] == 0
    np.testing.assert_allclose(result.population_end, counts.sum(axis=1))


def test_uniform_newborn_entries_experience_half_interval_on_average():
    idx = ["A"]
    result = project_regional_cohort(pd.Series([0.], index=idx), pd.DataFrame([[0.]], index=idx, columns=idx),
                                     mortality_rates=pd.Series([0.2], index=idx),
                                     births=pd.Series([110.], index=idx))
    assert result.population_end.iloc[0] == pytest.approx(100)
    assert result.deaths.iloc[0] == pytest.approx(10)


def test_rejects_unbalanced_matrix_and_infeasible_interval():
    start = pd.Series({"A": 100., "B": 50.})
    bad = pd.DataFrame([[-1., 0.], [0., 0.]], index=start.index, columns=start.index)
    with pytest.raises(ValueError, match="diagonal"):
        project_regional_cohort(start, bad)
    with pytest.raises(ValueError, match="interval length"):
        project_regional_cohort(start, bad * 0, mortality_rates=start * 0 + 4)
    with pytest.raises(ValueError, match="each population region"):
        project_regional_cohort(start, bad * 0, immigrants=start.iloc[:1])
