# Methods

Provisional run on inputs of 10 December 2026 (December 2026 not yet observed). A final run is planned for early January 2027. All temperatures are in °C; the blend is relative to 1850–1900. Numbers in this document come from the files in `output/`.

## 1. Target

The calendar-year mean of the six-dataset blend (HadCRUT5, GISTEMP, NOAA, Berkeley Earth, ERA5, JRA-3Q), with each dataset on its own 1850–1900 baseline as described in `data/README.md`.

## 2. Inputs

### 2.1 Temperature

- Months where all six datasets have reported are the plain six-dataset mean.
- **Partial months.** The newest months, where only some datasets have reported, are put on the six-dataset basis with a calendar-month correction: the mean over the previous 10 full-coverage years of (subset mean − six-dataset mean) for the same calendar month and the same subset. The standard deviation of that difference is carried as input uncertainty. A calendar-month correction is needed because ERA5 minus the blend has a seasonal cycle (December mean +0.113°C over 2016–2025).
- In this run October 2026 has five of six datasets (correction +0.005°C, sd 0.005°C) and November has GISTEMP, NOAA and ERA5 (1.930 → 1.955°C, sd 0.008°C).
- **December 2026 is provisional.** It is an ERA5 estimate of 4 December from month-to-date observations and the ECMWF extended-range ensemble, 1.852°C (5–95% 1.634–2.071°C), minus the December ERA5-minus-blend offset of 0.113°C, giving 1.739 ± 0.135°C on the blend basis. Set in `DEC_PROVISIONAL` in `year_ahead.py`. Once December is in the temperature file the script uses the observed value automatically.
- Training uses complete years with full coverage only (through 2025 here).

### 2.2 Niño 3.4 from five SST products

Niño 3.4 (5°S–5°N, 170°W–120°W) total SST from gridded ERSSTv5, ERSSTv6, HadISST1, COBE-SST2 and DCENT-I from 1920, area-weighted with fractional edge cells (`fetch_nino34_products.py`).

Anomalies use ONI-style rolling bases: centred 30-year climatologies stepped every five years, with 1991–2020 for all recent years. This is the plain Niño 3.4 anomaly, not the relative index (RONI). Each model is fitted and run on one product at a time, so differences in mean amplitude between products are absorbed by the coefficient.

Check against NOAA CPC's ONI, 3-month means from 1950:

| Product | rms difference (°C) | NDJ peak 1982 / 1997 / 2015 (°C) |
|---|---|---|
| ERSSTv6 | 0.040 | 2.14 / 2.38 / 2.50 |
| ERSSTv5 | 0.111 | 2.24 / 2.40 / 2.65 |
| HadISST1 | 0.110 | 2.27 / 2.41 / 2.53 |
| COBE-SST2 | 0.161 | 2.20 / 2.57 / 2.77 |
| DCENT-I | 0.133 (against ERSSTv6 here, not CPC) | 2.58 / 2.62 / 2.73 |

ERSSTv5 and v6 share inputs and are not independent, so with equal weights the ERSST family has two fifths of the weight. ERA5 SST and OISST are not used as products: ERA5's SST source changes in 2007 and OISST starts in 1981.

**DCENT-I** (v1.1.0.0, ensemble mean) was added on 15 December 2026. It is an infilled 5° dataset with its own bias adjustments, distributed as anomalies relative to 1982–2014; the dataset's climatology is added back to give total SST. It differs from ERSSTv5 by 0.15°C rms in monthly Niño 3.4 after 1980 and 0.21°C over 1950–1979, similar to the spread among the other products, though its 1982–83 peak is higher than the others'. It is updated about once a year and currently ends in December 2025, so all of its 2026 values are OISST shifted onto its basis (section 2.3), with the shift estimated from October–December 2025. Adding it moved the 2027 central value from 1.721 to 1.724°C.

**HadSST4** was tested as a replacement for HadISST1 and not adopted. It is not infilled, and the Niño 3.4 box is 20 of its 5° cells: in the 1950s half the months have fewer than 10 cells with data, and June–August 2026 have 12–14. The swap changed the 2027 kernel value by +0.009°C with equivalent hindcast skill.

### 2.3 El Niño forecast plume

657 members from 13 models (C3S, NMME, CFSv2, CanSIPS, SINTEX-F), equal weight per model. Two shifts are applied to every member:

1. **Latest-month correction per model.** OISST observed minus the model's ensemble mean at the latest observed month (November 2026, 3.20°C), held constant over all leads. Models whose forecasts start after that month get zero, since they were initialised with those observations. In this run only Météo-France (November initialisation) is corrected, by −0.91°C.
2. **Product offset.** The mean over the last three common months of (product index − OISST): ERSSTv5 +0.05, DCENT-I −0.02, COBE-SST2 −0.19, HadISST1 −0.23, ERSSTv6 −0.46°C. A product that lags OISST has its missing months filled with OISST plus this offset (one month for HadISST1, all of 2026 for DCENT-I).

The resulting January–March 2027 predictor (ensemble mean) is 3.21 / 3.14 / 2.97 / 2.93 / 2.70°C for ERSSTv5 / DCENT-I / COBE-SST2 / HadISST1 / ERSSTv6, against training maxima of 2.09–2.23°C. All five are outside the training range.

The December initialisations have ensemble means averaging 3.74°C for December against 3.58°C in OISST over 1–9 December, so they may sit about 0.16°C warm. A correction of that size would lower the forecast by about 0.01°C. It is not applied.

### 2.4 Volcanic forcing

Monthly volcanic effective radiative forcing passed through a one-box response with a 1-year timescale. A 4-year box put the Pinatubo minimum in mid-1993, which is too late.

## 3. Models

### 3.1 Kernel model (headline; "C" in the code)

Monthly fit, 1950 to the last complete year:

    T_m = a + b·t + c·t² + d·V_m + β·E_m + residual

where `V` is the volcanic response and `E` is Niño 3.4 convolved with an exponential kernel over lags 0–36 months with an 8-month mean lag. β is 0.155–0.169°C per °C across the five products.

The annual forecast is the fitted trend and ENSO terms averaged over the target year, plus

    ρ_dec · (prior-December residual) + ρ_ann · (prior-year mean residual)

with both coefficients fitted jointly on non-volcanic years (ρ_dec 0.15–0.18, ρ_ann 0.18–0.21).

**ENSO path for the target year.** Observed index, then each member's shifted forecast to its horizon (April to November 2027 depending on the model), then a linear relaxation to a December 2027 value drawn from the December values that followed past strong events (NDJ ≥ 1.5°C from 1950; 7–9 events per product, range −2.3 to +0.4°C).

The mean lag is fixed, not refitted. Refits on data ending in each year from 2015 to 2026 all selected 8 months (ERA5 and ERSSTv6; see section 6), and fixing it keeps past values stable.

### 3.2 Levels regression (continuity estimate; "A")

    T_t = a + b·yc + c·yc² + d·Dec_{t−1} + e·JFM_t,   yc = year − 1970

fitted on 1970–2025 excluding 1982 and 1992 (n = 54). `Dec` is the prior December's blend anomaly and `JFM` the target year's January–March Niño 3.4. This is the approach used for earlier years' forecasts, without a prior-year annual-mean term: that term had a coefficient of 0.07 ± 0.12, a variance inflation factor of 24, and did not improve skill. With the term included, the code reproduces the December 2025 forecast for 2026 (1.409°C) to six decimals; the input file for that check is not in this repository.

### 3.3 Reference model ("B")

The older model, `ΔT = a + b·year + c·Niño3.4_SepDec(t−1)`, is scored in the hindcasts only. Differencing imposes a unit coefficient on the prior year, which is the main reason for its larger error.

## 4. Hindcast skill

Non-volcanic target years (1982, 1983 and 1991–1993 are skipped). Walk-forward fits use only earlier years (targets 1990–2025, n = 33). Leave-one-out targets are 1971–2025 (n = 50).

Both tests use information that would not have been available in real time. A uses the observed January–March index; `A_rt` in the output replaces it with a regression on the prior-December index. C uses the observed index through April, then relaxes to the training-years December mean for the April sign group.

| RMSE (°C), range over SST products | Kernel (C) | Levels (A) | A, real-time proxy | Older ΔT (B) |
|---|---|---|---|---|
| Walk-forward | 0.065–0.067 | 0.073–0.076 | 0.077–0.079 | 0.111–0.114 |
| Leave-one-out | 0.059–0.062 | 0.066–0.068 | n/a | 0.111–0.113 |

- The README figure shows the mean of the five products' walk-forward kernel hindcasts. Its RMSE is 0.066°C (levels 0.074°C, ΔT 0.112°C) and it is tabulated in `output/hindcast_summary.csv`.
- Walk-forward mean error: C +0.007 to +0.015°C, A −0.023 to −0.026°C.
- 2015–2025 mean error (product mean): C −0.027°C, A −0.050°C. Both run cool over the last decade. 2023 was missed by −0.24°C (C) and −0.27°C (A).
- After El Niño years (prior September–December index ≥ 1; n = 5 in walk-forward): C bias +0.04 to +0.05°C, A bias −0.01°C.
- A and C errors correlate at 0.90–0.93.
- **2026 (provisional).** The same walk-forward hindcast for 2026, scored against the current estimate of the year (1.547°C, section 5), gives 1.393°C for C (error −0.154°C; −0.149 to −0.160°C across products) and 1.350°C for A (−0.197°C). It is reported separately in `output/hindcast_wf_provisional_2026.csv` and is not in the table above. Including it raises the product-mean walk-forward RMSE from 0.066 to 0.070°C for C and from 0.074 to 0.080°C for A. With the observed Niño 3.4 through November (held flat for December) in place of the April-onward relaxation, C gives 1.468°C (−0.079°C), so about half of the miss comes from the El Niño that developed during the year (ERSSTv5 Niño 3.4: −0.58°C in January, +0.29°C in April, +3.24°C in October) and half is unexplained by the model.
- A's walk-forward 90% coverage is 0.91. The kernel model's predictive distribution has not been checked for coverage in a hindcast.

### 4.1 Recent cool bias: why no correction is applied

Variants tested on targets 1996–2025 (run before the prior-year persistence term was added to C, so the absolute values are slightly out of date): subtracting the mean of the last five errors removes the mean bias without improving RMSE, and for 2027 that correction (+0.06 to +0.07°C) comes mostly from the 2023 miss. Shortening the training window to 30 years gives the same skill and 2027 values 0.1°C apart depending on the trend form. Neither is applied. A persistent level shift after 2023 would raise the 2027 forecast by up to about 0.05°C.

### 4.2 Prior-year persistence term

The persistence predictor was swapped in each model and the hindcasts rerun. RMSE in °C, mean over the four products in use at the time (before DCENT-I was added):

| Prior-year term | C walk-forward | C leave-one-out | A walk-forward | A leave-one-out |
|---|---|---|---|---|
| None | 0.072 | 0.068 | 0.072 | 0.073 |
| December | 0.067 | 0.063 | 0.074 | 0.067 |
| November–December mean | 0.069 | 0.065 | 0.075 | 0.071 |
| October–December mean | 0.069 | 0.064 | 0.075 | 0.070 |
| Annual mean | 0.068 | 0.062 | 0.072 | 0.071 |
| December + annual mean | 0.066 | 0.061 | 0.074 | 0.068 |
| July–December mean | 0.066 | 0.061 | 0.073 | 0.069 |

For C the predictors are residuals from the monthly fit; for A they are temperatures. Eight variants were tried on 33 walk-forward years, so the gain from December + annual over December alone (0.001–0.003°C) is within selection noise. It was adopted for C because it is the only variant that improves both tests. A keeps December alone. For 2027 the change raises C's central value by about 0.015°C. The code for these variants is not in this repository; the adopted form is.

## 5. Predictive distribution

20,000 draws. Each draw picks an SST product (equal weight), a plume member (equal weight per model) and a December 2026 value (normal, section 2.1). Both models are evaluated on every draw.

- **Kernel model:** the residual is resampled from its leave-one-out annual errors, which keeps the 2023 miss in the tail. β is drawn with its standard error inflated for lag-1 autocorrelation and applied to the excess of the target-year `E` over the training mean, net of its effect on the prior-year residuals that feed the persistence term.
- **Levels regression:** coefficients from the multivariate normal of the fit; residual resampled from the in-sample residuals, scaled by √(n/(n−k)).
- **Structural term:** an added N(0, 0.05°C). This is a judgment value for ENSO nonlinearity beyond the observed range and for the unresolved post-2023 level. It is not estimated. Without it the kernel model's 5–95% range is 1.59–1.88°C.
- **Record probability:** P(2027 > max(2024, 2026)), with 2026 computed in the same draw from the observed January–November values and the December draw.

### Results

| | Kernel (headline) | Levels regression | Equal mix |
|---|---|---|---|
| 2027 median | 1.72 | 1.66 | 1.69 |
| 5–95% range | 1.56–1.90 | 1.50–1.84 | 1.53–1.88 |
| P(warmest year) | 97% | 88% | n/a |

Central values by product (ensemble-mean predictors):

| Product | Kernel | Levels | JFM 2027 Niño 3.4 |
|---|---|---|---|
| ERSSTv5 | 1.742 | 1.681 | 3.21 |
| ERSSTv6 | 1.702 | 1.654 | 2.70 |
| HadISST1 | 1.721 | 1.661 | 2.93 |
| COBE-SST2 | 1.720 | 1.658 | 2.97 |
| DCENT-I | 1.732 | 1.668 | 3.14 |
| Mean | 1.724 | 1.664 | |

The 2026 estimate is 1.547°C (5–95% 1.528–1.566°C), with a 92% chance of exceeding 2024's 1.531°C.

Sensitivities from an earlier four-product run (not rerun): no latest-month plume correction +0.024°C; December 2026 ERA5 at 1.70°C instead of 1.85°C −0.035°C, at 2.00°C +0.035°C.

## 6. ENSO removal

`enso_removal.py` fits the monthly model of section 3.1 for each SST product over 1950 to the last complete year. The ENSO component is β·(E − mean of E over the fit period), averaged over the five products, and the ENSO-removed series is the blend minus that component. De-meaning leaves the long-run level unchanged. The component has a trend of −0.008°C per decade over 1980–2025, so removal has almost no effect on the long-term trend.

Months after the last complete year use the same coefficients. The index for the newest months comes from OISST shifted onto each product's basis (section 2.3) where a product has not yet reported.

`method="single_lag"` fits Niño 3.4 at a 3-month lag with a quadratic trend and no volcanic term, for comparison. On this record it gives 0.082–0.090°C per °C.

### Why an exponential kernel

This choice comes from a separate comparison of index-based removal methods, summarised here. Its code and data (about 50 MB of large-ensemble extracts) are not in this repository.

- **Test.** Seven historical large ensembles (ACCESS-ESM1-5, CanESM5, CESM2-LE, CNRM-CM6-1, IPSL-CM6A-LR, MIROC-ES2L, MIROC6; 29–50 members each). Each method was fitted to each member's global temperature and its own Niño 3.4 over 1940–2014 as if it were the observed record, and the ENSO-removed series was compared with the ensemble mean of the other members. The score is the share of the gap closed between no removal and the best linear removal possible with the forced response known.
- **Result.** With the same trend, volcanic term and index, the exponential kernel closed 89% of the gap on average and the single 3-month lag 81%. The kernel was ahead in all seven models. Gamma kernels, two-component kernels, separate land and ocean kernels and free distributed lags over 24 months were within 0.01 of the exponential kernel. An asymmetric El Niño / La Niña response added about one point.
- **Index.** A fixed-base Niño 3.4 index was worse (82%), because forced warming of the Niño 3.4 region gets removed as ENSO. The relative index (Niño 3.4 minus the tropical mean) was worse in all seven models (85%). A rolling 30-year base performed like the ONI-style base used here.
- **Stability.** Refitting ERA5 each year from 2015 to 2026 changed the exponential kernel's equilibrium response by 4.5% and past years' ENSO contributions by at most 0.008°C. Free distributed-lag fits changed by 17–23%.
- **Observations cannot rank the methods on their own.** In blocked cross-validation on ERA5 and Berkeley Earth, differences between kernel families were smaller than their standard errors. The in-sample comparison in the README (annual scatter of 0.069°C against 0.072°C) is consistent with that.

Caveats specific to the removal:

- It is linear in one index and assumes a stationary response. It does not address differences between eastern and central Pacific events.
- Removing ENSO linearly also removes any forced change that is correlated with the index. The rolling base limits this.
- Volcanic cooling is fitted but not removed, so 1964, 1983 and 1992–1993 remain low in the output.
- The large ensembles differ from observations in ENSO amplitude and skewness, and their scoring ends in 2014.

## 7. Caveats on the 2027 forecast

- Every ENSO predictor is outside its training range. Linearity at this amplitude cannot be tested with observations.
- The spring 2027 decay of the event is the main ENSO-path risk.
- November 2026 was an unusually large one-month jump in global temperature. December is the anchor in both models, so a December that stays elevated for transient reasons would bias the forecast warm.
- A solar-cycle term is not included. Its effect on the 2026 to 2027 change is probably of order −0.01 to −0.02°C; this figure is an unverified estimate.
- No relative-index (RONI) variant of the forecast is included.
- Published forecasts for past years were not compared with outcomes here. The errors in section 4 are hindcasts of the method.

## 8. Rerun

    python fetch_nino34_products.py     # optional; about 1 GB of downloads, deleted after extraction
    python year_ahead.py --hindcast
    python enso_removal.py
    python make_figures.py

Tested with Python 3.13, numpy 2.2, pandas 2.2 and matplotlib 3.10. With the original four SST products the code reproduces the run of 10 December 2026 exactly (identical Monte Carlo draws; commit `6b7f74d`). The current outputs add DCENT-I, which changes the random draws as well as the product set: the median moved from 1.719 to 1.723°C and the record probability from 96.4% to 96.6%.
