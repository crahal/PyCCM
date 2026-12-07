# Projection methods from the DANE workshop

The Populorum workshop includes a four-region projection, exercises in fertility, mortality, migration and base-population estimation, and a Lexis diagram tutorial. Its regional populations and calibration factors belong to the exercise. PyCCM implements the transferable calculations in Python and continues to take Colombian observations from `data/`. The published DANE national projection in that directory remains an external comparison series.

## Reproduce the Colombian analysis

Run this command from the project root using a Python environment with the project and notebook dependencies installed.

```bash
python src/run_dane_analysis.py
```

The study uses annual ages, reconciles the reported age-band counts, estimates births from maternal person-years and applies sex-specific life-table survival. Starting from the 2018 census, it produces populations for 2019 through 2070 for the low, mid and high omission scenarios under EEVV, census and midpoint mortality. The common target is 1.45 births per woman and the long-run mortality reduction is 25%. Both convergence settings are 52 years. The midpoint uses equal weights for EEVV and census deaths. These are the Colombian study assumptions. The settings are in [config.dane.yaml](../config.dane.yaml).

| Output | Location |
| --- | --- |
| Executed notebook with the census fertility estimates and all plots | `results_dane/analysis.ipynb` |
| Projection, life-table, fertility and Leslie tables, each as CSV and Parquet | `results_dane/tables/` |
| Eight figure PDFs, including the national DANE comparison and Lexis diagram | `results_dane/figures/` |

Rerunning the command refreshes those files. To produce only the tables, run `python src/main_compute.py --config config.dane.yaml`. Paths inside a configuration file are relative to the project root.

## What changes in a standard run

PyCCM distributes each national net international migration count across departments in proportion to their starting populations **of the same age and sex**. The denominator is the sum of those departmental populations. Previously it was the separately projected national population, so shares could stop summing to one after the first step. If an age group is empty everywhere, arrivals follow that sex's all-age departmental shares. Departures from an empty cohort raise an error. The national calculation still receives the full flow. Fertility and mortality assumptions can differ by department, so the departmental population totals can still diverge from the national projection. [Migration methods](modules/migration/MIGRATION_EXPLANATION.md)

In abridged projections, PyCCM regroups the census, births, deaths, immigration and emigration to the requested age grid before calculating rates. This matters for the original census, which records 801,623 people aged 80+ in three separate bands, and for migration from 2022, which uses broad bands such as 0–17. Counts that fit wholly within a target band add exactly. Where splitting is necessary, the assigned ages are estimates. The allocation uses more detailed earlier migration observations or census age shares when available. [Age harmonization](modules/abridger/DEMOGRAPHIC_ASSESSMENT.md)

In `person_years` mode a five-year step uses the sum of the five annual migration counts. For example, the bundled records give 272,553 net international migrants from 2018 through 2022. Extending the first year's count for the whole step would give 351,205. For years beyond the configured migration cutoff, PyCCM repeats that final year's flows. In the annual study, the totals for reported migration bands are conserved. The distribution **within** a reported open band remains an assumption. Where a matching age profile is unavailable, the annual tail allocation uses geometric weights.

PyCCM counts registered births at each maternal age even when only one sex of child has a row. Across the 2018–2023 inputs, this retains 80 boys and 53 girls in 81 department, year and maternal-age combinations. The fertility plausibility check multiplies annual age-specific fertility rates by the age-band widths when calculating total fertility. This corrects warnings for five-year age schedules. The analysis notebook also estimates fertility over the five years before the census from counts of children aged 0–4 and women aged 15–49. Its extended estimate uses the share of women aged 25–34. Both measures are sensitive to child mortality, migration and census coverage. The notebook displays them as an independent check on registered births. [Fertility methods and assumptions](modules/fertility/FERTILITY_EXPLANATION.md)

The notebook's Lexis diagram follows the same cohort between successive projection dates. For example, it compares ages 0–4 in 2023 with ages 5–9 in 2028. A cell shows the net percentage change over the whole interval. It combines the effects of deaths and migration. The open oldest group pools multiple cohorts and is excluded. [Reading the Lexis diagram](modules/projections/DEMOGRAPHIC_ASSESSMENT_projections.md#following-cohorts-in-the-projection-output)

For interactive use, open `src/figures_static.ipynb` with its working directory set to `src/`. It normally reads `data/` and `results/` and writes to `figures/`. The study command sets `PYCCM_DATA_DIR`, `PYCCM_RESULTS_DIR` and `PYCCM_FIGURES_DIR` for the notebook. Its fertility figures integrate the full reported maternal age schedule, including ages 10–14 and 50–54 in the Colombian data. The national DANE comparison covers the same years and sex as the selected national projection.

## Two optional changes to the projection assumptions

These settings can be enabled independently in `config.yaml`. Keep the rest of the configuration in place. The defaults are `survivorship` and `false`.

```yaml
projections:
  survival_method: person_years
unabridging:
  enabled: true
  preserve_band_totals: true
```

When comparing assumptions, use separate `paths.results_dir` directories and retain the configuration used for each run. Set `PYCCM_RESULTS_DIR` to the desired directory when opening the notebook independently.

**Life-table survival.** With `person_years`, PyCCM projects people counted in age groups using the stationary population of each sex's life table. Let $h$ be the interval width, $L_x$ the person-years lived in the group starting at age $x$, and $l_0$ the birth radix. Newborn survival is $L_0/(h l_0)$. For closed age groups, survival from $x$ to $x+h$ is $L_{x+h}/L_x$. For the open group beginning at $w$, both contributing groups use $L_w/(L_{w-h}+L_w)$. This accounts for people already in the open group and people ageing into it. It also allows the open group, which spans many years of age, to contain more person-years than the preceding closed group. Mortality improvements act on the implied hazards. The default method uses ratios of survivors reaching exact ages and an expectancy-based closure. [United Nations Manual III, chapter IV](https://digitallibrary.un.org/record/3926474/files/un_1956_manual_iii_-_methods_for_population_projections_by_sex_and_age.pdf#page=34)

In this mode, a positive observed death count and exposure at the oldest age give its central death rate $m_w=D_w/E_w$ and remaining life expectancy $1/m_w$. When the oldest group has sparse observations, PyCCM pools usable exposures back to the nearest age with deaths, at most ten years younger. The life-table builder uses its finite closure when those ages provide no usable death rate. [Open-interval estimation](modules/mortality/MORTALITY_EXPLANATION.md)

The same mode estimates births by multiplying each annual age-specific fertility rate by the woman-years spent in that age group. Exposure uses the average of the starting and ending female stocks times the step width. This includes women who age into or out of a childbearing age group. For example, if 100 girls aged 10–14 survive a five-year step and nobody starts at 15–19, they contribute 250 woman-years at ages 15–19. An annual rate of 0.10 at those ages gives 25 births before newborn survival. [IUSSP cohort-component projection example](https://papp.iussp.org/sessions/papp101_s10/PAPP101_s10_060_090.html)

**Single-year age counts.** With `preserve_band_totals`, the single ages reaggregate to the supplied totals for populations, deaths, births and migration. The smoother gives their relative shape. The allocation respects any reported subgroups first, then distributes the remaining total. An observed zero band stays zero. Conflicting totals or partially overlapping bands raise an error. This option applies when unabridging is enabled. In a check of 36,216 reported bands starting at age five or older in the bundled mid-omission inputs, clipping the smoothed curve inflated 4,839 band totals. With reconciliation the largest absolute discrepancy was below $6\times10^{-11}$ people. [Age-band reconciliation](modules/abridger/DEMOGRAPHIC_ASSESSMENT.md)

## Projecting a cohort with observed internal migration

The workshop's multiregional calculation can be used when the analyst has a complete origin–destination table for one cohort and sex. The bundled Colombian international flows do not identify department-to-department moves. The following example runs from `src/`. Columns give origins, rows give destinations, and the diagonal counts residents who stayed through the observation interval.

```python
import pandas as pd
from migration import internal_migration_rates
from multiregional import project_regional_cohort

regions = ["A", "B"]
counts = pd.DataFrame([[90, 3], [10, 47]], index=regions, columns=regions)
rates = internal_migration_rates(counts, interval_years=5)
result = project_regional_cohort(counts.sum(axis=0), rates, interval_years=5)
print(result[["population_start", "population_end"]])
#    population_start  population_end
# A             100.0            93.0
# B              50.0            57.0
```

Dividing each origin column by its total gives the transition probabilities $P$. The midpoint conversion solves $hR(P+I)=2(P-I)$ for annual internal migration rates $R$. Each origin's departures equal the sum of moves to other regions. Each column of $R$ sums to zero. Counts implying unidentified or negative movement rates raise an error. [Multiregional population projection](https://pure.iiasa.ac.at/id/eprint/322/1/WP-75-106.pdf#page=3)

`project_regional_cohort` returns starting and ending stocks, person-years and the components of change by region. Optional `mortality_rates` and `emigration_rates` are annual rates per person-year. Optional `immigrants` and `births` are **counts over the entire interval**. Each is a Series indexed by region. The method solves for the ending population and exposure together, using $h(N_{start}+N_{end})/2$ for person-years. Internal inflows and outflows cancel across regions. To project a newborn cohort, calculate births from maternal person-years and age-specific fertility, split them by sex, and pass them to a cohort with zero starting population. Pool both contributing cohorts when advancing to the open age group. A net flow can empty a region. A step that would drive the ending stock below zero by more than numerical rounding raises an error.

## Checks against the workshop

| Reference calculation | Agreement with Python |
| --- | --- |
| Four-region workbook and original R projection engine, 53 annual steps from 2018 to 2071 | For each of the original and fertility-adjusted runs, all 42,824 region, sex, cohort and year cells agreed to within $10^{-9}$ people for ending population and $10^{-9}$ person-years for exposure. Deaths and external emigrants agreed to within $3\times10^{-11}$ people. |
| Internal migration workbook | All 175 complete four-region matrices reproduced the reference rates to within $7\times10^{-17}$ per person-year. The other 25 tables contain missing observations. |
| Census-pyramid fertility examples | The implied and extended TFRs reproduced the 2005 values of 2.573 and 2.591 and the 2018 values of 1.789 and 1.762 births per woman. |
| Mortality workbook | At age 100+, observed deaths and exposure gave 5.12 remaining years for females and 6.99 for males. |

In a separate run with the bundled Colombian data (mid omissions, EEVV deaths, 2018–2070 and the default survival and unabridging methods), all 14,196 national projection rows matched the previous implementation exactly. The revised allocation lowered the sum of departmental populations in 2070 from 50,248,409 to 50,240,420 people. That comparison isolates the change to migration allocation. After also retaining the single-sex birth registrations, the current departmental sum is 50,242,202 and all 14,196 national rows still match.

The fertility-adjusted check used the original regional engine and the four factors supplied with Andrés Hoyos's workshop master script. That script refers to three absent helper files on its second pass. Its calibration compares two *projected* newborn cohorts. Applying the factors to Colombia would impose a trend from the exercise.

Several workshop methods would require additional observations. The Brass and relational Gompertz fertility exercises need parity data. Historical cohort reconstruction and the mortality trend exercises need comparable census and age-specific exposure histories, and the target life-table exercise needs externally justified mortality anchors. The international migration simulations supply country-level trajectories without departmental origins, destinations, ages or sexes. These inputs, and the individual lifelines used to teach Lexis diagrams, have no observed counterparts in the standard PyCCM run.
