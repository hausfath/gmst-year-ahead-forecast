# Year-ahead global temperature forecast and ENSO removal

Code and data for two related things:

1. A statistical forecast of next year's annual global mean surface temperature, made each December/January.
2. A method for removing the El Niño / La Niña signal from the monthly global temperature record.

Both use the same model. Monthly global temperature is fitted as a smooth trend, a volcanic response, and the Niño 3.4 index passed through an exponential lag kernel with an 8-month mean lag. The forecast extends that fit a year ahead with a multi-model El Niño forecast and adds the persistence of the prior year's residual. The ENSO removal subtracts the fitted Niño 3.4 term.

Niño 3.4 comes from five sea surface temperature datasets (ERSSTv5, ERSSTv6, HadISST1, COBE-SST2 and DCENT-I), with the model fitted on each separately and the results averaged. Temperatures are the mean of six datasets (HadCRUT5, GISTEMP, NOAA, Berkeley Earth, ERA5, JRA-3Q) in °C relative to 1850–1900, with each dataset on its own preindustrial baseline (see [data/README.md](data/README.md)).

**Status: provisional.** Inputs are a snapshot from 10 December 2026. December 2026 is not yet observed and is estimated from the ECMWF extended-range forecast. The numbers below will be rerun in early January 2027.

## How well does it work?

![Year-ahead hindcasts, 1990–2025](figures/hindcast.png)

Each open circle is a forecast for that year from a model fitted only to earlier years, using temperatures through the prior December. Across the 33 years tested (1990–2025, leaving out the three Pinatubo years) the root-mean-square error is 0.066°C and the mean error is +0.011°C. The same test gives 0.074°C for the levels regression used for earlier years' forecasts and 0.112°C for an older model that predicts the year-to-year change in temperature.

Three things to keep in mind when reading this:

- **2023 was missed by 0.24°C.** No version of the model anticipated it. Without 2023 the error is 0.052°C.
- **2026 would also have been missed, by about 0.15°C.** The hatched bar scores the hindcast for 2026 (1.39°C) against the current estimate of the year (1.55°C). It is not in the 0.066°C figure because the year is incomplete; including it gives 0.070°C. About half of that miss is the El Niño itself: Niño 3.4 went from −0.6°C in January to above 3°C by October, which nothing in the model's inputs at the start of the year pointed to. Given the observed Niño 3.4 through November, the model's 2026 value is 1.47°C, still 0.08°C low.
- **The hindcasts are somewhat optimistic.** They use the observed Niño 3.4 index through April of the target year in place of an archived seasonal forecast. Real-time errors would be larger.
- **The model has run slightly cool over the last decade** (mean error −0.027°C over 2015–2025, before counting 2026) and slightly warm in the five years that followed an El Niño autumn (+0.04 to +0.05°C). Neither is corrected.

## The 2027 forecast

| | Kernel model (headline) | Levels regression |
|---|---|---|
| 2027 median | **1.72°C** | 1.66°C |
| 5–95% range | **1.56–1.90°C** | 1.50–1.84°C |
| Chance 2027 is the warmest year on record | **97%** | 88% |

The record to beat is 2024 at 1.53°C. 2026 is estimated at 1.55°C (1.53–1.57°C) with January to November observed. The chance that 2027 exceeds 1.5°C is 99%.

The El Niño forecast for early 2027 is outside anything in the training data: the January–March Niño 3.4 anomaly is 2.7–3.2°C depending on the SST dataset, against a previous January–March maximum of 2.1–2.2°C. The model assumes the temperature response stays linear at that strength, which cannot be tested with observations. The range includes an added 0.05°C (1σ) judgment term for this.

## Is 2026 a record?

A separate calculation of the odds that 2026 beats 2024 in each of the six datasets, and whether the gap exceeds each dataset's own uncertainty, is in [record_odds/](record_odds/README.md).

![Record odds by dataset](figures/record_odds_2026.png)

## ENSO removal

![Global temperature with ENSO removed](figures/enso_removed.png)

The fitted response is 0.16–0.17°C of global temperature per °C of Niño 3.4 once the full lag has played out. A commonly used alternative, a single 3-month lag ([Foster & Rahmstorf 2011](https://doi.org/10.1088/1748-9326/6/4/044022)), gives 0.08–0.09°C on the same data because it captures only part of the delayed response. The exponential kernel is a one-box response of the kind used by [Thompson et al. 2009](https://doi.org/10.1175/2009JCLI3089.1).

Estimated ENSO contributions to annual means include +0.18°C in 2016, +0.16°C in 1983, +0.11°C in 2024, −0.04°C in 2023 and −0.15°C in 2000. The 2023 value is slightly negative because the kernel carries memory of the 2020–2022 La Niña.

In this record the two methods reduce the scatter of annual temperatures about the trend by similar amounts (from 0.101°C to 0.069°C for the kernel and 0.072°C for the single lag, excluding volcanic years). That is an in-sample comparison and cannot separate them. The case for the kernel comes from a separate test on seven climate-model large ensembles, where the forced response is known: the exponential kernel recovered 89% of the best possible linear removal against 81% for the single lag, and did better in all seven models. That analysis is summarised in [METHODS.md](METHODS.md) but its code is not in this repository.

Volcanic cooling is included in the fit, so that the eruptions of El Chichón and Pinatubo (which coincided with El Niño events) do not bias the ENSO response. It is not removed from the output.

To apply the removal to another monthly series:

```python
import pandas as pd
import enso_removal as er

# series: pd.Series of monthly anomalies with a monthly PeriodIndex, from 1950 or earlier
out = er.remove_enso(series)
out["T_enso_removed"]   # the series minus the ENSO component
out["enso"]             # the ENSO component, mean of five SST products
```

## Running it

Python 3.11 or later.

```bash
pip install -r requirements.txt
```

```bash
python year_ahead.py --hindcast
```

```bash
python enso_removal.py
```

```bash
python make_figures.py
```

`year_ahead.py` takes a few seconds and reproduces everything in `output/` from the files in `data/`. The Monte Carlo seed is fixed, so the results are exact.

| File | What it does |
|---|---|
| `year_ahead.py` | The forecast model, the walk-forward and leave-one-out hindcasts, and the 20,000-draw Monte Carlo |
| `enso_removal.py` | ENSO removal from the six-dataset blend, or from any monthly series |
| `make_figures.py` | The two figures above |
| `fetch_nino34_products.py` | Rebuilds `data/nino34_products/` from the gridded SST files (about 1 GB of downloads, deleted after extraction). Not needed to reproduce the results |
| `data/` | Input snapshot; sources and baselines in [data/README.md](data/README.md) |
| `output/` | Forecast summary and draws, hindcasts by SST product, ENSO-removed series |
| [METHODS.md](METHODS.md) | Parameter choices, tests, and caveats |

The temperature file and the El Niño forecast plume in `data/` are snapshots from a separate data pipeline that is not part of this repository. To update the forecast, replace those two files with current versions in the same format.

## License

Code is under the MIT license. The input data are derived from third-party datasets and remain subject to their providers' terms; see [data/README.md](data/README.md).
