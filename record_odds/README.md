# Will 2026 be the warmest year on record? Odds by dataset

Status as of 27 December 2026, with November observed in five of six datasets (HadCRUT5 ends in October) and December projected.

![Record odds by dataset](../figures/record_odds_2026.png)

| Dataset | 2026 minus 2024, °C (5–95%) | Any record | Clear record | Statistical tie | Clearly below |
|---|---|---|---|---|---|
| GISTEMP | +0.045 (+0.036 to +0.054) | >99% | >99% | <1% | <1% |
| Berkeley Earth | +0.040 (+0.033 to +0.047) | >99% | >99% | <1% | <1% |
| HadCRUT5 (to Oct) | +0.028 (+0.013 to +0.044) | >99% | 36% | 64% | <1% |
| Six-dataset average | +0.020 (+0.016 to +0.024) | >99% | <1% | >99% | <1% |
| JRA-3Q | +0.016 (+0.011 to +0.022) | >99% | 82% | 18% | <1% |
| NOAA | -0.005 (-0.012 to +0.002) | 13% | <1% | 96% | 4% |
| ERA5 | -0.006 (-0.009 to -0.003) | <1% | <1% | >99% | <1% |

"Any record" is the chance that the 2026 annual mean ends above 2024 in that dataset. "Clear record" is the chance that it ends above 2024 by more than the dataset's own uncertainty on the difference between two years (one-sided 95%). Differences between years do not depend on the baseline.

## Method

```bash
python record_odds/record_odds.py
```

Takes a second and reproduces `output/` and the figure from the three files in `data/`. 10,000 draws with a fixed seed.

1. **ERA5.** The annual value comes from the [Climate Dashboard](https://github.com/hausfath/climate-dashboard): observed days through 25 December plus the remaining days implied by its December projection (1.87°C above 1850–1900, 5–95% 1.83–1.91°C, from month-to-date ERA5 and the ECMWF extended-range ensemble). That gives 2026 at 1.593°C (1σ 0.002°C) against 1.599°C for 2024.
2. **Other datasets.** Each missing month (December; November and December for HadCRUT5) is the previous month plus β × the ERA5 change plus φ × the previous month's residual plus noise, fitted on 1979–2025 month-to-month changes. The φ term captures the tendency of a dataset to catch up after a month in which it moved less than ERA5.

   | Dataset | β | φ | Residual σ, °C |
   |---|---|---|---|
   | HadCRUT5 | 0.86 | -0.26 | 0.056 |
   | GISTEMP | 0.96 | -0.18 | 0.062 |
   | NOAA | 0.83 | -0.15 | 0.048 |
   | Berkeley Earth | 0.92 | -0.40 | 0.047 |
   | JRA-3Q | 0.93 | -0.11 | 0.031 |

3. **Annual margin.** 2026 is the mean of its 12 months, compared with the same dataset's 2024. The six-dataset average margin is the mean of the six margins, draw by draw, with the ERA5 December draw shared across datasets.
4. **Clear record or tie.** A draw counts as a clear record if the margin exceeds crit × σ_d, and as a tie if it is within ±crit × σ_d. σ_d is the across-member standard deviation of the difference between two annual means two years apart, averaged over the ten latest pairs of years, from the member ensembles behind a multi-dataset GSAT ensemble.

   | Dataset | σ_d, °C | crit | Ensemble used |
   |---|---|---|---|
   | HadCRUT5 | 0.0192 | 1.65 | native 200-member ensemble |
   | GISTEMP | 0.0192 | 1.65 | HadCRUT5 donor spread (not GISTEMP's own) |
   | NOAA | 0.0075 | 1.65 | NOAAGlobalTemp v5 donor spread, ends 2016 |
   | Berkeley Earth | 0.0141 | 1.83 | native 10-member ensemble |
   | ERA5 | 0.0075 | 1.81 | native ERA5 EDA, 11 members |
   | JRA-3Q | 0.0075 | 1.81 | ERA5 EDA donor spread (not JRA-3Q's own) |
   | Six-dataset average | 0.0250 | 1.65 | merged 10,000-member GSAT ensemble (structural + parametric) |

## Caveats

- **Within-dataset uncertainty only, for individual datasets.** Each dataset is tested against its own ensemble spread. GISTEMP, NOAA and JRA-3Q do not use their own ensembles (see the table), and the reanalysis spreads come from ERA5's data-assimilation ensemble, which does not include structural uncertainty. The scatter between datasets in two-year differences (0.022°C) is treated as uncertainty in the six-dataset average, where it sets a floor on σ_d (not binding: the average's σ_d is 0.025°C), and is not applied to individual datasets. Applying it to them is a sensitivity case in `output/record_odds_2026_sensitivities.csv`.
- **Provisional data.** Recent months get revised. Inflating σ_d by 1.5 gives clear-record odds of 34% for GISTEMP, 64% for Berkeley Earth and 10% for JRA-3Q.
- **December.** With six days left, the 5–95% range on the December mean is ±0.04°C. A December 0.05°C warmer than projected raises the any-record odds to 38% for NOAA and 21% for ERA5; 0.05°C cooler lowers them to 3% and <1%. The other four datasets stay above 99% either way.
- **Hindcast of the fill.** Filling the same months in each year of 1980–2025 (in-sample) gives annual errors with a standard deviation of 0.002–0.007°C and a mean of -0.001 to -0.003°C (observed minus filled), so the fill runs slightly warm. Removing the mean error leaves the any-record odds above 99% in the same four datasets and lowers NOAA to 9%, but cuts the JRA-3Q clear-record odds to 44%, so JRA-3Q's clear record is sensitive to method. See `output/record_odds_2026_hindcast.csv`.
- **HadCRUT5** has two projected months, so its range is the widest.
- **ERA5 weighting.** The ERA5 margin uses day-weighted annual means, as Copernicus does; the other datasets use the mean of 12 monthly values.
- The six-dataset average here compares like with like for the two years, but it is a plain mean of margins and is not the same calculation as the year-ahead forecast's 2026 estimate in the main README.

## Files

| File | Contents |
|---|---|
| `record_odds.py` | Everything: fit, simulation, classification, figure |
| `data/monthly_six_datasets_1981_2010.csv` | Monthly anomalies, °C relative to 1981–2010, 1979 to the latest month, fetched 27 December 2026. Sources as in [../data/README.md](../data/README.md) |
| `data/era5_dashboard_2026-12-27.json` | Climate Dashboard ERA5 December projection and annual values |
| `data/dataset_difference_sigma.json` | σ_d and critical values per dataset. Derived from ensemble members that are not stored here |
| `output/` | Results table, sensitivity cases, fit coefficients, hindcast errors |
