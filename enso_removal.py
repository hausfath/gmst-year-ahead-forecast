"""Remove the ENSO signal from monthly global mean surface temperature.

Same statistical model as the kernel forecast in year_ahead.py:

    T_m = a + b*t + c*t^2 + d*V_m + beta*E_m + residual        (monthly, 1950 on)

    E_m = sum over lags k = 0..36 months of h(k) * Nino3.4(m - k),
          h(k) proportional to exp(-(k + 0.5) / 8), sum h = 1
    V_m = volcanic effective radiative forcing through a one-year box

The ENSO component is beta * (E_m - mean of E over the fit period) and the
ENSO-removed series is T_m minus that component. De-meaning keeps the
long-run level unchanged. The volcanic term is in the fit only (so that the
El Chichon and Pinatubo coolings, which coincided with El Nino events, do
not bias beta low); volcanic cooling is NOT removed from the output.

The fit is repeated for each of five SST products (ERSSTv5, ERSSTv6,
HadISST1, COBE-SST2, DCENT-I) and the components are averaged.

Use as a script:   python enso_removal.py
  -> output/enso_removed_monthly.csv, output/enso_removed_annual.csv,
     output/enso_removal_fit.json

Use as a module on any monthly series:
    import enso_removal as er
    out = er.remove_enso(series)     # pd.Series with a monthly PeriodIndex
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import year_ahead as ya

FIT_START = ya.C_START          # 1950
SINGLE_LAG = 3                  # months, for the comparison method only


def enso_indices(products=ya.PRODUCTS) -> dict:
    """Observed Nino 3.4 anomaly per SST product, extended to the latest
    month of the OISST reference series where a product lags behind it."""
    enso, _, _ = ya.build_enso(products)
    return {p: e["obs"] for p, e in enso.items()}


def fit_component(T: pd.Series, idx: pd.Series, fit_end: pd.Period | None = None,
                  method: str = "kernel") -> tuple[pd.Series, dict]:
    """ENSO component of monthly series `T` (PeriodIndex) for one index.

    method="kernel"      exponential kernel, 8-month mean lag (default)
    method="single_lag"  Nino 3.4 lagged 3 months, no volcanic term
                         (Foster & Rahmstorf 2011 style; for comparison)
    Returns (de-meaned component on T's index, fit summary)."""
    T = T.dropna()
    T = T[T.index >= pd.Period(f"{FIT_START}-01", "M")]
    index = T.index
    tt = (index.year + (index.month - 0.5) / 12 - 1990).to_numpy(float)
    if method == "kernel":
        E = ya.convolve(idx, index)
        X = np.column_stack([tt, tt ** 2, ya.volcanic_response(index), E])
    elif method == "single_lag":
        E = idx.reindex(index - SINGLE_LAG).to_numpy(float)
        X = np.column_stack([tt, tt ** 2, E])
    else:
        raise ValueError(method)
    ok = np.isfinite(E)
    if fit_end is not None:
        ok &= np.asarray(index <= fit_end)
    m = ya.OLS(X[ok], T.to_numpy()[ok])
    beta = float(m.b[-1])
    comp = pd.Series(beta * (E - E[ok].mean()), index)
    r = m.res
    r1 = float(np.corrcoef(r[1:], r[:-1])[0, 1])
    info = dict(beta=round(beta, 4),
                beta_se_ar1=round(float(np.sqrt(m.cov[-1, -1]) * np.sqrt((1 + r1) / (1 - r1))), 4),
                n_months=int(ok.sum()), fit=f"{index[ok].min()} to {index[ok].max()}",
                resid_sd=round(float(np.sqrt(m.s2)), 4), resid_lag1=round(r1, 3))
    return comp, info


def remove_enso(T: pd.Series, fit_end: pd.Period | None = None, method: str = "kernel",
                products=ya.PRODUCTS) -> pd.DataFrame:
    """Columns: T, enso_<product>..., enso (mean over products), T_enso_removed."""
    out = pd.DataFrame({"T": T[T.index >= pd.Period(f"{FIT_START}-01", "M")].dropna()})
    fits = {}
    for p, idx in enso_indices(products).items():
        out[f"enso_{p}"], fits[p] = fit_component(out["T"], idx, fit_end, method)
    out["enso"] = out[[f"enso_{p}" for p in products]].mean(axis=1, skipna=False)
    out["T_enso_removed"] = out["T"] - out["enso"]
    out.attrs["fits"] = fits
    return out


def blend_series() -> tuple[pd.Series, int]:
    """Monthly six-dataset blend (1850-1900 baseline) and the last complete year."""
    bm, _ = ya.blend_monthly(ya.load_temperatures())
    T = pd.Series(bm["T"].to_numpy(), pd.PeriodIndex.from_fields(year=bm.year, month=bm.month, freq="M"))
    return T, ya.last_full_year(bm)


def annual(df: pd.DataFrame) -> pd.DataFrame:
    g = df[["T", "enso", "T_enso_removed"]].groupby(df.index.year)
    a = g.mean()[g["T"].count() == 12]
    return a.rename_axis("year")


def main():
    ya.OUT.mkdir(exist_ok=True)
    T, last_full = blend_series()
    fit_end = pd.Period(f"{last_full}-12", "M")       # same fit window as the forecast model
    k = remove_enso(T, fit_end, "kernel")
    s = remove_enso(T, fit_end, "single_lag")
    m = k.copy()
    m["enso_single_lag"] = s["enso"]
    m.insert(0, "month", m.index.month)
    m.insert(0, "year", m.index.year)
    m.round(4).to_csv(ya.OUT / "enso_removed_monthly.csv", index=False)
    a = annual(k).join(annual(s)["enso"].rename("enso_single_lag"))
    a.round(4).to_csv(ya.OUT / "enso_removed_annual.csv")
    ak = a.loc[:last_full]
    summ = dict(
        series="six-dataset blend, degC vs 1850-1900", fit_window=f"{FIT_START}-01 to {fit_end}",
        kernel=dict(mean_lag_months=ya.KERNEL_MEAN_LAG, max_lag_months=ya.KERNEL_MAX_LAG,
                    volcanic_tau_years=ya.VOLC_TAU_YEARS),
        per_product_kernel=k.attrs["fits"], per_product_single_lag=s.attrs["fits"],
        annual_sd_about_quadratic_trend={
            name: dict(zip(("all_years", "excluding_volcanic_years"), _detrended_sd(y)))
            for name, y in [("raw", ak["T"]), ("kernel_enso_removed", ak["T_enso_removed"]),
                            ("single_lag_enso_removed", ak["T"] - ak["enso_single_lag"])]},
        largest_annual_enso_contributions={int(y): round(float(v), 3) for y, v in
                                           ak["enso"].sort_values().iloc[[0, 1, 2, -3, -2, -1]].items()},
        component_trend_1980_on_degC_per_decade=round(float(
            np.polyfit(ak.loc[1980:].index, ak.loc[1980:, "enso"], 1)[0] * 10), 4))
    (ya.OUT / "enso_removal_fit.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=1))


VOLCANIC_YEARS = [1963, 1964, 1965, 1982, 1983, 1984, 1991, 1992, 1993]


def _detrended_sd(y: pd.Series) -> tuple[float, float]:
    """SD of annual values about a quadratic trend fitted to non-volcanic
    years: (all years, excluding the three years from Agung, El Chichon and
    Pinatubo). In-sample, so not a test of the method; see METHODS.md."""
    x = y.index.to_numpy(float) - 1990
    keep = ~y.index.isin(VOLCANIC_YEARS)
    r = y.to_numpy() - np.polyval(np.polyfit(x[keep], y.to_numpy()[keep], 2), x)
    return round(float(r.std(ddof=3)), 4), round(float(r[keep].std(ddof=3)), 4)


if __name__ == "__main__":
    main()
