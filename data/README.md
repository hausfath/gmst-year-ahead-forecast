# Input data

Snapshot of 10 December 2026. Everything here is a small derived product
(global or box means); no gridded data is stored. The MIT license in this
repository covers the code only. The data remain subject to their providers'
terms, linked below. Please cite the original sources.

| File | Contents | Source |
|---|---|---|
| `monthly_temperatures_1850_1900.csv` | Monthly global mean surface temperature anomalies from six datasets, °C relative to 1850–1900, January 1850 to November 2026 | [HadCRUT5](https://www.metoffice.gov.uk/hadobs/hadcrut5/) (5.2.0.0), [GISTEMP v4](https://data.giss.nasa.gov/gistemp/), [NOAAGlobalTemp](https://www.ncei.noaa.gov/products/land-based-station/noaa-global-temp), [Berkeley Earth](https://berkeleyearth.org/data/) (high-resolution), [ERA5](https://climate.copernicus.eu/climate-reanalysis) via Climate Pulse, [JRA-3Q](https://jra.kishou.go.jp/JRA-3Q/index_en.html) |
| `nino34_products/*.csv` | Monthly Niño 3.4 (5°S–5°N, 170°W–120°W) and 20°S–20°N mean SST, °C, from 1920 | [ERSSTv5](https://psl.noaa.gov/data/gridded/data.noaa.ersst.v5.html) and [ERSSTv6](https://psl.noaa.gov/data/gridded/data.noaa.ersst.v6.html) (NOAA), [HadISST1](https://www.metoffice.gov.uk/hadobs/hadisst/) (Met Office), [COBE-SST2](https://psl.noaa.gov/data/gridded/data.cobe2.html) (JMA), [DCENT-I v1.1.0.0](https://doi.org/10.7910/DVN/ROG38Q) (ensemble mean; CC0; through December 2025). Built by `fetch_nino34_products.py` |
| `nino34_oisst_monthly.csv` | Monthly Niño 3.4 anomaly, °C relative to 1991–2020, from 1982 | [NOAA OISST v2.1](https://www.ncei.noaa.gov/products/optimum-interpolation-sst) |
| `enso_plume_members_2026-12-10.csv` | Monthly Niño 3.4 anomaly forecasts by ensemble member: 657 members from 13 models, most initialised on 1 December 2026 (Météo-France and SINTEX-F on 1 November) | [C3S seasonal forecasts](https://climate.copernicus.eu/seasonal-forecasts) (ECMWF, Met Office, Météo-France, DWD, CMCC, JMA, BOM), [NMME](https://www.cpc.ncep.noaa.gov/products/NMME/) (NCAR CCSM4 and CESM1), [NOAA CFSv2](https://www.cpc.ncep.noaa.gov/products/CFSv2/CFSv2_body.html), [CanSIPS](https://weather.gc.ca/saisons/index_e.html) (ECCC), [SINTEX-F](https://www.jamstec.go.jp/aplinfo/sintexf/e/index.html) (JAMSTEC) |
| `volcanic_erf_monthly.csv` | Monthly volcanic effective radiative forcing, W/m², from 1900 | Through 2012: −20 × the [GISS stratospheric aerosol optical depth](https://data.giss.nasa.gov/modelforce/strataer/) (Sato et al.). After: annual volcanic forcing from Indicators of Global Climate Change 2024 ([Forster et al. 2025](https://doi.org/10.5194/essd-17-2641-2025)), interpolated to months and held flat after mid-2024 |

## How the temperature file was put on a 1850–1900 baseline

- HadCRUT5, NOAA and Berkeley Earth: each minus its own 1850–1900 mean.
- GISTEMP: minus its own 1880–1900 mean (the record starts in 1880).
- ERA5 (from 1940): anomalies relative to 1981–2010 plus month-specific
  offsets of 0.61–0.77°C (annual mean 0.69°C). This is equivalent to the
  0.88°C that Copernicus adds to its 1991–2020 anomalies.
- JRA-3Q (from 1948): anomalies relative to 1981–2010 plus the mean
  1981–2010 warming of the four observational datasets above (0.67°C).

The blend is the plain mean of whichever datasets are available in a month.
This differs from the WMO convention of adding a common 0.69°C to every
dataset's 1981–2010 anomaly: values here are about 0.02°C lower (2024 is
1.53°C here against 1.55°C in the WMO average).

Columns: `hadcrut5`, `gistemp`, `noaa`, `berkeley`, `copernicus` (ERA5), `jra3q`.
