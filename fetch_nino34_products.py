"""Monthly Nino 3.4 (and 20S-20N tropical-mean) SST from five SST products.

Used by year_ahead.py and enso_removal.py so the ENSO predictor can be built, trained and
forecast on one product at a time (ERSSTv5, ERSSTv6, HadISST1, COBE-SST2,
DCENT-I)
rather than on CPC's ERSSTv6 ONI alone.

Each gridded file is downloaded, reduced to two box means (total SST, degC)
from 1920 onward, and deleted. Output: data/nino34_products/<product>.csv with
columns date, nino34, tropics.  Raw sizes (2026-12-10): ERSSTv5 166 MB,
ERSSTv6 90 MB, HadISST1 244 MB (gz), COBE-SST2 551 MB, DCENT-I 47 MB.

DCENT-I (v1.1.0.0, Harvard Dataverse doi:10.7910/DVN/ROG38Q) is distributed as
anomalies relative to 1982-2014 on a 5-degree grid; the ensemble-mean SST
anomaly is added to the dataset's own 1982-2014 climatology to give total SST.
It is updated about once a year (through December 2025 as of this writing).

Run:  python fetch_nino34_products.py [ersstv5 ersstv6 hadisst cobe2 dcent_i]
"""
from __future__ import annotations

import gzip
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "nino34_products"
RAW = OUT / "raw"
R_EARTH = 6371.0
START = "1920-01"

PSL = "https://downloads.psl.noaa.gov/Datasets/"
DATAVERSE = "https://dataverse.harvard.edu/api/access/datafile/"
SOURCES = {
    "ersstv5": dict(url=PSL + "noaa.ersst.v5/sst.mnmean.nc", var="sst"),
    "ersstv6": dict(url=PSL + "noaa.ersst.v6/sst.mnmean.nc", var="sst"),
    "cobe2": dict(url=PSL + "COBE2/sst.mon.mean.nc", var="sst"),
    "hadisst": dict(url="https://www.metoffice.gov.uk/hadobs/hadisst/data/HadISST_sst.nc.gz",
                    var="sst", gz=True),
    "dcent_i": dict(url=DATAVERSE + "13636515", var="sst_mean",          # DCENT_I_1.1.0.0_mean_spread_sst.nc
                    clim_url=DATAVERSE + "13202723", clim_var="sst_clim"),  # DCENT_I_1.1.0.0_clim_1982_2014.nc
}
BOXES = {"nino34": (-5, 5, 190, 240), "tropics": (-20, 20, 0, 360)}


def cell_area(da, lat0, lat1, lon0, lon1):
    """Area of each grid cell inside the box (fractional edge cells).
    Validated against the CPC Nino 3.4 table to rms 0.009 degC on ERSSTv6."""
    lat, lon = da.lat.values, da.lon.values
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    lo = np.clip(lat - dlat / 2, lat0, lat1)
    hi = np.clip(lat + dlat / 2, lat0, lat1)
    wlat = np.clip(np.sin(np.deg2rad(hi)) - np.sin(np.deg2rad(lo)), 0, None)
    w0, w1 = lon - dlon / 2, lon + dlon / 2
    wlon = np.zeros_like(lon, dtype=float)
    for s in (-360, 0, 360):
        wlon += np.clip(np.minimum(w1 + s, lon1) - np.maximum(w0 + s, lon0), 0, None)
    a = R_EARTH ** 2 * np.outer(wlat, np.deg2rad(wlon))
    return xr.DataArray(a, dims=("lat", "lon"), coords={"lat": da.lat, "lon": da.lon})


def fetch(name: str) -> None:
    src = SOURCES[name]
    RAW.mkdir(parents=True, exist_ok=True)
    f = RAW / (name + (".nc.gz" if src.get("gz") else ".nc"))
    subprocess.run(["curl", "-sS", "-f", "-L", "--retry", "3", "-A", "Mozilla/5.0",
                    "-o", str(f), src["url"]], check=True)
    if src.get("gz"):
        nc = RAW / (name + ".nc")
        with gzip.open(f, "rb") as fi, open(nc, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        f.unlink()
        f = nc
    ds = xr.open_dataset(f)
    da = ds[src["var"]]
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon"}.items() if k in da.dims}
    da = da.rename(ren).sortby("lat")
    da = da.assign_coords(lon=da.lon % 360).sortby("lon")
    da = da.sel(time=slice(START, None))
    da = da.assign_coords(time=pd.DatetimeIndex(da.time.values).to_period("M").to_timestamp())
    if src.get("clim_url"):                       # anomalies -> total SST
        fc = RAW / (name + "_clim.nc")
        subprocess.run(["curl", "-sS", "-f", "-L", "--retry", "3", "-A", "Mozilla/5.0",
                        "-o", str(fc), src["clim_url"]], check=True)
        clim = xr.open_dataset(fc)[src["clim_var"]].sortby("lat")
        clim = clim.assign_coords(lon=clim.lon % 360).sortby("lon")
        clim = clim.assign_coords(month=clim.month.astype(int))
        da = da.groupby("time.month") + clim
        da = da.drop_vars("month")
        fc.unlink()
    # sea-ice / land / missing flags: HadISST uses -1000 (ice) and -1.8 floor;
    # ERSST uses -1.8 under ice. Anything below -1.9 or absurdly large is masked.
    da = da.where((da > -1.9) & (da < 50))
    out = {}
    for box, lim in BOXES.items():
        out[box] = da.weighted(cell_area(da, *lim)).mean(("lat", "lon")).to_series()
    df = pd.DataFrame(out).dropna(how="all").rename_axis("date").round(4)
    df.to_csv(OUT / f"{name}.csv")
    print(f"{name}: {df.index[0]:%Y-%m} to {df.index[-1]:%Y-%m}  "
          f"title={ds.attrs.get('title', ds.attrs.get('Title', '?'))!r} "
          f"last nino34 {df.nino34.iloc[-3:].round(2).tolist()}", flush=True)
    ds.close()
    f.unlink()


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(SOURCES)):
        fetch(n)
