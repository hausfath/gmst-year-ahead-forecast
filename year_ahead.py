"""Year-ahead forecast of annual global mean surface temperature (GMST).

Target: calendar-year mean of a six-dataset blend (HadCRUT5, GISTEMP, NOAA,
Berkeley Earth, ERA5, JRA-3Q), anomaly in degC relative to 1850-1900.
See METHODS.md for choices, tests and caveats.

Two model forms, each fitted separately on Nino 3.4 from five SST products
(ERSSTv5, ERSSTv6, HadISST1, COBE-SST2, DCENT-I; equal weight):

  C  kernel model (headline). Monthly fit from 1950:
       T_m = quadratic trend + volcanic response
             + beta * (Nino 3.4 through an exponential kernel, 8-month mean lag)
     annual forecast = fitted trend + ENSO for the target year
       + rho_dec * (prior-December residual) + rho_ann * (prior-year mean residual).
  A  levels regression (the approach used for earlier years' forecasts):
       T_t = a + b*yc + c*yc^2 + d*Dec_{t-1} + e*JFM_t
     fit 1970+, excluding 1982 and 1992.

"B" in the hindcast tables is the older change-in-temperature model
(dT = a + b*year + c*Nino3.4_SepDec(t-1)), scored for reference only.

Run:  python year_ahead.py [--hindcast]
Everything is read from data/ and written to output/.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# numpy linked against Apple Accelerate emits spurious floating-point warnings
# from matmul on finite inputs; results match np.linalg.lstsq to 1e-15.
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
DATA, OUT = HERE / "data", HERE / "output"
DATASET_COLS = ["hadcrut5", "gistemp", "noaa", "berkeley", "copernicus", "jra3q"]
TEMPS_FILE = DATA / "monthly_temperatures_1850_1900.csv"
PLUME_FILE = DATA / "enso_plume_members_2026-12-10.csv"
REFERENCE_FILE = DATA / "nino34_oisst_monthly.csv"
VOLC_FILE = DATA / "volcanic_erf_monthly.csv"

TARGET = 2027
PRODUCTS = ["ersstv5", "ersstv6", "hadisst", "cobe2", "dcent_i"]
PRODUCT_DIR = DATA / "nino34_products"
INDEX_BASE = (1991, 2020)        # latest ONI-style base (CPC convention for 2006+)
A_START, A_EXCLUDE = 1970, {1982, 1992}          # as in earlier years' forecasts
VOLCANIC_YEARS = {1982, 1983, 1991, 1992, 1993}  # scoring / persistence fits
C_START = 1950
KERNEL_MEAN_LAG, KERNEL_MAX_LAG, VOLC_TAU_YEARS = 8.0, 36, 1.0
STRONG_PEAK = 1.5                # NDJ index threshold for "strong event" decay set
LEAD0_SCALE = 1.0                # fraction of each model's latest-month error carried to all leads
HEADLINE = "C"                   # kernel model leads: lower walk-forward error in every SST
                                 # product, smaller recent cold bias; A is the continuity estimate
STRUCT_SD = 0.05                 # judgment term: ENSO nonlinearity + trend level (reviews)
N_DRAWS, SEED = 20000, 42
SEASONAL_REF_YEARS = 10
# Provisional December (only used while December of TARGET-1 is unobserved):
# ERA5 December estimate from month-to-date observations plus the ECMWF
# extended-range (EC46) ensemble, median and 5-95 % range.
DEC_PROVISIONAL = dict(median=1.8522, p05=1.6339, p95=2.0706, asof="2026-12-04")


# ----------------------------------------------------------------------
# small OLS helper
# ----------------------------------------------------------------------
class OLS:
    def __init__(self, X, y):
        X = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
        y = np.asarray(y, float)
        self.n, self.k = X.shape
        self.XtXi = np.linalg.inv(X.T @ X)
        self.b = self.XtXi @ X.T @ y
        self.res = y - X @ self.b
        self.s2 = float(self.res @ self.res / (self.n - self.k))
        self.cov = self.s2 * self.XtXi
        if not (np.isfinite(self.b).all() and np.isfinite(self.s2)):
            raise FloatingPointError("non-finite OLS fit")

    def predict(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        return np.column_stack([np.ones(len(x)), x]) @ self.b

    def leverage(self, x):
        x1 = np.concatenate([[1.0], np.asarray(x, float)])
        return float(x1 @ self.XtXi @ x1)

    def stdf(self, x):
        return float(np.sqrt(self.s2 * (1 + self.leverage(x))))


# ----------------------------------------------------------------------
# 1. temperatures
# ----------------------------------------------------------------------
def load_temperatures() -> pd.DataFrame:
    """Monthly frame [year, month, six dataset columns], each dataset already
    on its own 1850-1900 baseline (see METHODS.md section 2.1)."""
    return pd.read_csv(TEMPS_FILE)


def blend_monthly(pi: pd.DataFrame):
    """Monthly six-dataset blend. Full-coverage months: plain mean. Months
    with fewer datasets than that year's maximum (the newest months, where
    only the reanalyses have reported) are put on the six-dataset basis with
    a calendar-month-specific correction: the mean over the previous
    SEASONAL_REF_YEARS of (subset mean - full blend) for the same calendar
    month and the same subset. ERA5-minus-blend has a seasonal cycle of about
    0.1 degC, so a year-mean correction is biased in winter. Returns
    (frame[year, month, T, sigma, n], log)."""
    cols = DATASET_COLS
    d = pi[pi.year >= 1940].copy()
    d["year"] = d.year.astype(int)
    d["month"] = d.month.astype(int)
    v = d[cols]
    cov = v.notna().sum(axis=1)
    maxcov = cov.groupby(d.year).transform("max")
    d["T"], d["sigma"], d["n"] = v.mean(axis=1, skipna=True), 0.0, cov
    log = []
    for i in d.index[(cov < maxcov) & (cov > 0) & (d.year >= d.year.max() - 1)]:
        y, mth = d.at[i, "year"], d.at[i, "month"]
        avail = [c for c in cols if pd.notna(v.at[i, c])]
        ref = d[(d.month == mth) & (d.year < y) & (v.notna().sum(axis=1) == len(cols))].tail(SEASONAL_REF_YEARS)
        diff = ref[avail].mean(axis=1) - ref[cols].mean(axis=1)
        raw = float(v.loc[i, avail].mean())
        d.at[i, "T"], d.at[i, "sigma"] = raw - diff.mean(), diff.std(ddof=1)
        log.append(dict(year=int(y), month=int(mth), datasets=avail, raw=round(raw, 4),
                        corrected=round(raw - diff.mean(), 4), correction=round(-diff.mean(), 4),
                        sigma=round(diff.std(ddof=1), 4), ref_years=f"{ref.year.min()}-{ref.year.max()}"))
    return d[["year", "month", "T", "sigma", "n"]].dropna(subset=["T"]).reset_index(drop=True), log


def era5_blend_dec_offset(pi: pd.DataFrame):
    """(mean, sd) of ERA5 minus six-dataset blend in December over the last
    SEASONAL_REF_YEARS full-coverage years (for the provisional December)."""
    cols = DATASET_COLS
    d = pi[(pi.month == 12) & pi[cols].notna().all(axis=1)].tail(SEASONAL_REF_YEARS)
    diff = d["copernicus"] - d[cols].mean(axis=1)
    return float(diff.mean()), float(diff.std(ddof=1))


# ----------------------------------------------------------------------
# 2. ENSO: product indices, plume on each product's basis
# ----------------------------------------------------------------------
def product_index(name: str) -> pd.Series:
    """Monthly Nino 3.4 anomaly (PeriodIndex) on ONI-style rolling bases:
    centred 30-year climatologies stepped every 5 years, the latest
    (INDEX_BASE) used for all later years; the earliest for all earlier."""
    s = pd.read_csv(PRODUCT_DIR / f"{name}.csv", parse_dates=["date"]).set_index("date")["nino34"].dropna()
    s.index = s.index.to_period("M")
    y0 = s.index.year.min()
    out = pd.Series(np.nan, s.index)
    for y in range(y0, s.index.year.max() + 1):
        b0 = 5 * ((y - 1) // 5) + 1 - 15           # 1956-60 -> 1941-1970, etc.
        b0 = min(max(b0, y0), INDEX_BASE[0])
        clim = s[(s.index.year >= b0) & (s.index.year <= b0 + 29)]
        clim = clim.groupby(clim.index.month).mean()
        sel = s.index.year == y
        out[sel] = s[sel].to_numpy() - clim.reindex(s.index[sel].month).to_numpy()
    return out.rename(name)


def reference_index() -> pd.Series:
    """OISST monthly Nino 3.4 anomaly (1991-2020): the most current observed
    series, and the basis the forecast plume is aligned to."""
    d = pd.read_csv(REFERENCE_FILE)
    return pd.Series(d.nino34_anom.to_numpy(float),
                     pd.PeriodIndex.from_fields(year=d.year, month=d.month, freq="M")).dropna()


def plume_members() -> pd.DataFrame:
    """Per-member monthly Nino 3.4 forecasts (snapshot of the multi-model
    ensemble). Columns: model, member_id, period (Period[M]), nino34_anom."""
    m = pd.read_csv(PLUME_FILE)
    m["period"] = pd.PeriodIndex(m["target_month"], freq="M")
    return m.dropna(subset=["nino34_anom"])


def model_weights(members: pd.DataFrame) -> np.ndarray:
    """Equal weight per underlying model, split across that model's members."""
    counts = members.groupby("model").size()
    n_models = len(counts)
    w = np.array([1.0 / (n_models * counts[m]) for m in members["model"]])
    return w / w.sum()


def build_enso(products=PRODUCTS):
    """Per product: observed index extended to the latest reference month,
    and the member plume shifted onto that product's basis.

    Two adjustments to every member:
      lead0[model]  = reference obs - model ensemble mean at the latest
                      observed month L (models whose forecasts start after L
                      get 0: they were initialised with those observations);
      offset[prod]  = mean over the last 3 common months of
                      (product index - reference index).
    """
    ref = reference_index()
    L = ref.index.max()
    mem = plume_members()
    piv = mem.pivot_table(index=["model", "member_id"], columns="period",
                          values="nino34_anom", aggfunc="first").sort_index(axis=1)
    models = piv.index.get_level_values("model")
    lead0 = pd.Series(0.0, index=sorted(set(models)))
    if L in piv.columns:
        mm = piv[L].groupby(level="model").mean().dropna()
        lead0.loc[mm.index] = LEAD0_SCALE * (float(ref[L]) - mm)
    piv = piv.add(pd.Series(lead0.reindex(models).to_numpy(), piv.index), axis=0)
    fut = [p for p in piv.columns if p > L]
    piv = piv[fut]
    piv = piv[piv.notna().any(axis=1)]
    w = model_weights(piv.reset_index()[["model"]])
    out = {}
    for p in products:
        idx = product_index(p)
        common = idx.dropna().index.intersection(ref.index)[-3:]
        off = float((idx[common] - ref[common]).mean())
        ext = ref[ref.index > idx.dropna().index.max()] + off      # e.g. HadISST lags a month
        obs = pd.concat([idx.dropna(), ext])
        out[p] = dict(obs=obs, plume=piv + off, offset=off, offset_months=[str(c) for c in common],
                      extended=[str(e) for e in ext.index])
    meta = dict(latest_obs_month=str(L), ref_latest=float(ref[L]),
                lead0={k: round(float(x), 3) for k, x in lead0.items()},
                n_members=int(len(piv)), n_models=int(piv.index.get_level_values("model").nunique()),
                horizon={m: str(g.dropna(axis=1, how="all").columns.max())
                         for m, g in piv.groupby(level="model")})
    return out, w, meta


# ----------------------------------------------------------------------
# 3. model A
# ----------------------------------------------------------------------
def annual_table(bm: pd.DataFrame, idx: pd.Series, last_full_year: int) -> pd.DataFrame:
    piv = bm.pivot(index="year", columns="month", values="T")
    ann = pd.DataFrame({"T": piv.mean(axis=1, skipna=False), "dec": piv[12]})
    ann.loc[ann.index > last_full_year, "T"] = np.nan
    ann = ann.reindex(range(1949, TARGET + 1))
    ann["decprev"] = ann["dec"].shift(1)
    ann["last"] = ann["T"].shift(1)
    i = idx.copy()
    jfm = i[i.index.month <= 3].groupby(i[i.index.month <= 3].index.year).agg(["mean", "count"])
    ann["jfm"] = jfm.loc[jfm["count"] == 3, "mean"].reindex(ann.index)
    sd = i[i.index.month >= 9]
    ann["sdprev"] = sd.groupby(sd.index.year).mean().reindex(ann.index).shift(1)
    ann["dec_idx_prev"] = i[i.index.month == 12].groupby(i[i.index.month == 12].index.year).mean().reindex(ann.index).shift(1)
    ann["yc"] = ann.index - 1970
    ann["yc2"] = ann.yc ** 2
    return ann


A_FEATS = ["yc", "yc2", "decprev", "jfm"]


def fit_A(ann, years, feats=A_FEATS):
    tr = ann.loc[[y for y in years if y >= A_START and y not in A_EXCLUDE]].dropna(subset=["T"] + feats)
    return OLS(tr[feats], tr["T"]), tr


# ----------------------------------------------------------------------
# 4. model C
# ----------------------------------------------------------------------
def kernel():
    k = np.arange(KERNEL_MAX_LAG + 1) + 0.5
    g = np.exp(-k / KERNEL_MEAN_LAG)
    return g / g.sum()


def volcanic_response(index: pd.PeriodIndex) -> np.ndarray:
    v = pd.read_csv(VOLC_FILE, comment="#")
    s = pd.Series(v.erf_volc.to_numpy(float), pd.PeriodIndex.from_fields(year=v.year, month=v.month, freq="M")).sort_index()
    a = np.exp(-(1 / 12) / VOLC_TAU_YEARS)
    st, r = 0.0, []
    for f in s.to_numpy():
        st = a * st + (1 - a) * f
        r.append(st)
    return pd.Series(r, s.index).reindex(index).ffill().bfill().to_numpy()


def monthly_frame(bm: pd.DataFrame, end_year: int) -> pd.DataFrame:
    idx = pd.period_range(f"{C_START}-01", f"{end_year}-12", freq="M")
    T = pd.Series(bm["T"].to_numpy(), pd.PeriodIndex.from_fields(year=bm.year, month=bm.month, freq="M"))
    d = pd.DataFrame({"T": T.reindex(idx)}, index=idx)
    d["tt"] = d.index.year + (d.index.month - 0.5) / 12 - 1990
    d["volc"] = volcanic_response(idx)
    return d


def convolve(series: pd.Series, index: pd.PeriodIndex) -> np.ndarray:
    """Kernel-convolved index at each month of `index` (NaN if any lag missing)."""
    h = kernel()
    full = series.reindex(pd.period_range(index.min() - KERNEL_MAX_LAG, index.max(), freq="M")).to_numpy(float)
    out = np.empty(len(index))
    for j in range(len(index)):
        seg = full[j:j + KERNEL_MAX_LAG + 1][::-1]
        out[j] = np.dot(h, seg)
    return out


class ModelC:
    """Monthly fit on `fit_mask` months; residual persistence fitted on
    `pers_years`: annual residual of year y regressed on the December residual
    and the annual-mean residual of year y-1 (METHODS.md section 4.2).
    self.rho = [slope_dec, intercept, slope_ann]."""

    def __init__(self, mf: pd.DataFrame, E: np.ndarray, fit_mask: np.ndarray, pers_years):
        ok = fit_mask & np.isfinite(E) & mf["T"].notna().to_numpy()
        X = np.column_stack([mf.tt, mf.tt ** 2, mf.volc, E])
        self.m = OLS(X[ok], mf["T"].to_numpy()[ok])
        self.Ebar_fit = float(E[ok].mean())
        r = self.m.res
        self.r1 = float(np.corrcoef(r[1:], r[:-1])[0, 1])
        self.beta = float(self.m.b[4])
        self.beta_se = float(np.sqrt(self.m.cov[4, 4]) * np.sqrt((1 + self.r1) / (1 - self.r1)))
        self.mf, self.E = mf, E
        fit = self.m.predict(X)
        res = pd.Series(mf["T"].to_numpy() - fit, mf.index)
        ra = res.groupby(res.index.year).agg(["mean", "count"])
        ra = ra.loc[ra["count"] == 12, "mean"]
        rd = res[res.index.month == 12]
        rd.index = rd.index.year
        ys = [y for y in pers_years if y in ra.index and (y - 1) in rd.index
              and y not in VOLCANIC_YEARS and (y - 1) not in VOLCANIC_YEARS and np.isfinite(rd[y - 1])]
        ys = [y for y in ys if (y - 1) in ra.index]
        Z = np.column_stack([[rd[y - 1] for y in ys], np.ones(len(ys)), [ra[y - 1] for y in ys]])
        self.rho = np.linalg.lstsq(Z, np.array([ra[y] for y in ys]), rcond=None)[0]
        self.res_dec, self.res = rd, res

    def base_year(self, year: int) -> float:
        """Mean fitted trend + volcanic term over the calendar year (no ENSO)."""
        s = self.mf.index.year == year
        b = self.m.b
        return float((b[0] + b[1] * self.mf.tt[s] + b[2] * self.mf.tt[s] ** 2 + b[3] * self.mf.volc[s]).mean())

    def fit_month(self, period, E_val) -> float:
        r = self.mf.loc[period]
        b = self.m.b
        return float(b[0] + b[1] * r.tt + b[2] * r.tt ** 2 + b[3] * r.volc + b[4] * E_val)

    def forecast(self, year, Ebar, dec_T, E_dec):
        res_dec = dec_T - self.fit_month(pd.Period(f"{year - 1}-12", "M"), E_dec)
        return self.base_year(year) + self.beta * Ebar + self.persistence(year, res_dec)

    def s11(self, year) -> float:
        """Sum of the January-November residuals of year-1."""
        r = self.res[(self.res.index.year == year - 1) & (self.res.index.month <= 11)]
        if len(r) != 11 or not np.isfinite(r).all():
            raise RuntimeError(f"January-November residuals of {year - 1} incomplete")
        return float(r.sum())

    def persistence(self, year, res_dec):
        """Works on a scalar or an array of prior-December residuals."""
        return self.rho[1] + self.rho[0] * res_dec + self.rho[2] * (self.s11(year) + res_dec) / 12


def strong_event_dec_values(idx: pd.Series, before_year: int) -> np.ndarray:
    """December index values in the year after each strong El Nino peak
    (NDJ mean >= STRONG_PEAK), for events from 1950 that end before `before_year`."""
    vals = []
    for y in range(max(idx.index.year.min() + 1, C_START), before_year - 1):   # 1950+: index quality
        ndj = idx.reindex(pd.period_range(f"{y}-11", f"{y + 1}-01", freq="M"))
        d = idx.get(pd.Period(f"{y + 1}-12", "M"), np.nan)
        if ndj.notna().all() and ndj.mean() >= STRONG_PEAK and np.isfinite(d):
            vals.append(d)
    return np.array(vals)


def decay_groups(idx: pd.Series, years) -> dict:
    """Mean December index by sign group of the same year's April value."""
    g = {"pos": [], "neg": [], "neu": []}
    for y in years:
        a, d = idx.get(pd.Period(f"{y}-04", "M"), np.nan), idx.get(pd.Period(f"{y}-12", "M"), np.nan)
        if np.isfinite(a) and np.isfinite(d):
            g["pos" if a > 0.5 else "neg" if a < -0.5 else "neu"].append(d)
    return {k: (float(np.mean(v)) if v else 0.0) for k, v in g.items()}


def path_with_relax(known: pd.Series, year: int, dec_value: float) -> pd.Series:
    """`known` through some month of `year`; later months relax linearly to
    `dec_value` in December."""
    last = known.dropna().index.max()
    rest = pd.period_range(last + 1, f"{year}-12", freq="M")
    if len(rest) == 0:
        return known
    n = len(rest)
    v0 = float(known[last])
    ext = pd.Series([v0 + (dec_value - v0) * (j + 1) / n for j in range(n)], rest)
    return pd.concat([known.dropna(), ext])


# ----------------------------------------------------------------------
# 5. hindcasts (leave-one-out and walk-forward), per product
# ----------------------------------------------------------------------
def hindcast(bm, idx, last_full_year, mode="wf", years=None):
    ann = annual_table(bm, idx, last_full_year)
    mf = monthly_frame(bm, last_full_year)
    E_obs = convolve(idx, mf.index)
    years = years or range(1990 if mode == "wf" else 1971, last_full_year + 1)
    rows = []
    for y in years:
        if y in VOLCANIC_YEARS:
            continue
        train = [t for t in range(1950, last_full_year + 1) if (t < y if mode == "wf" else t != y)]
        r = ann.loc[y]
        mA, _ = fit_A(ann, train)
        xA = r[A_FEATS].to_numpy(float)
        # A with a real-time proxy for JFM (regression on prior-December index)
        trp = ann.loc[[t for t in train if t >= A_START]].dropna(subset=["jfm", "dec_idx_prev"])
        pj = np.polyfit(trp.dec_idx_prev, trp.jfm, 1)
        xA_rt = xA.copy()
        xA_rt[3] = np.polyval(pj, r.dec_idx_prev)
        # older change-in-temperature model (reference only)
        trB = ann.loc[[t for t in train if t not in VOLCANIC_YEARS]].dropna(subset=["T", "last", "sdprev"])
        mB = OLS(np.column_stack([trB.index, trB.sdprev]), trB["T"] - trB["last"])
        # C
        fit_mask = np.isin(mf.index.year, train)
        # January-vantage ENSO path: observed through April, then relax to the
        # training-years December mean for the April sign group
        grp = decay_groups(idx, [t for t in train if t >= 1950])
        apr = idx.get(pd.Period(f"{y}-04", "M"))
        dec_val = grp["pos" if apr > 0.5 else "neg" if apr < -0.5 else "neu"]
        known = idx[idx.index <= pd.Period(f"{y}-04", "M")]
        path = path_with_relax(known, y, dec_val)
        ysel = mf.index.year == y
        E_jan = convolve(path, mf.index[ysel])
        mC = ModelC(mf, E_obs, fit_mask, train)
        decT = ann.loc[y, "decprev"]
        E_dec = E_obs[mf.index == pd.Period(f"{y - 1}-12", "M")][0]
        rows.append(dict(
            year=y, obs=r["T"],
            A=float(mA.predict(xA)[0]), A_sd=mA.stdf(xA), A_lev=mA.leverage(xA),
            A_rt=float(mA.predict(xA_rt)[0]),
            B=float(r["last"] + mB.predict([y, r.sdprev])[0]), B_sd=mB.stdf([y, r.sdprev]),
            C=mC.forecast(y, float(E_jan.mean()), decT, E_dec),
            C_pp=mC.forecast(y, float(E_obs[ysel].mean()), decT, E_dec),
            sdprev=r.sdprev))
    R = pd.DataFrame(rows).set_index("year")
    for c in ["A", "A_rt", "B", "C", "C_pp"]:
        R["e_" + c] = R[c] - R["obs"]
    return R


def score(R: pd.DataFrame) -> dict:
    out = {}
    for c in ["A", "A_rt", "B", "C", "C_pp"]:
        e = R["e_" + c].dropna()
        out[c] = dict(n=int(len(e)), rmse=round(float(np.sqrt((e ** 2).mean())), 4), bias=round(float(e.mean()), 4))
    e = R[["e_A", "e_C"]].dropna()
    out["corr_A_C"] = round(float(e.corr().iloc[0, 1]), 3)
    out["rmse_mean_AC"] = round(float(np.sqrt((e.mean(axis=1) ** 2).mean())), 4)
    post = R[R.sdprev >= 1.0]
    out["after_el_nino"] = {c: dict(n=int(len(post)), rmse=round(float(np.sqrt((post["e_" + c] ** 2).mean())), 4),
                                    bias=round(float(post["e_" + c].mean()), 4)) for c in ["A", "B", "C"]}
    return out


# ----------------------------------------------------------------------
# 6. forecast
# ----------------------------------------------------------------------
def forecast(pi, bm, bm_log, enso, weights, meta, rng, struct_sd=STRUCT_SD, verbose=True):
    last_obs = bm[bm.year == TARGET - 1].month.max() if (bm.year == TARGET - 1).any() else 0
    last_full_year = TARGET - 1 if (last_obs == 12 and bm[(bm.year == TARGET - 1)].sigma.max() == 0) else TARGET - 2
    prev = bm[bm.year == TARGET - 1].set_index("month")
    N = N_DRAWS
    # December of TARGET-1 on the blend basis
    if 12 in prev.index:
        dec_mu, dec_sd, dec_src = float(prev.at[12, "T"]), float(prev.at[12, "sigma"]), "observed"
    else:
        off, off_sd = era5_blend_dec_offset(pi)
        e_sd = (DEC_PROVISIONAL["p95"] - DEC_PROVISIONAL["p05"]) / 3.29
        dec_mu, dec_sd = DEC_PROVISIONAL["median"] - off, float(np.hypot(e_sd, off_sd))
        dec_src = f"PROVISIONAL EC46 blend as of {DEC_PROVISIONAL['asof']} (ERA5 {DEC_PROVISIONAL['median']:.3f} - offset {off:.3f})"
    dec_draw = dec_mu + dec_sd * rng.standard_normal(N)
    # TARGET-1 annual mean draws (observed months, their sigmas, December draw)
    obs_m = prev.drop(index=12, errors="ignore")
    missing = [m for m in range(1, 12) if m not in obs_m.index]
    if missing:
        raise RuntimeError(f"{TARGET - 1} months missing from the blend: {missing}")
    part = obs_m["T"].to_numpy()[None, :] + obs_m["sigma"].to_numpy()[None, :] * rng.standard_normal((N, len(obs_m)))
    prev_draw = (part.sum(axis=1) + dec_draw) / 12
    annual_obs = bm[bm.sigma == 0].pivot(index="year", columns="month", values="T").dropna().mean(axis=1)
    rec_year = int(annual_obs.idxmax())
    record_draw = np.maximum(float(annual_obs.max()), prev_draw)

    per, draws_all = {}, []
    prod_of = rng.integers(0, len(enso), N)
    z_struct = rng.standard_normal(N)
    out = {"A": np.empty(N), "C": np.empty(N)}
    for ip, (p, e) in enumerate(enso.items()):
        idx, plume = e["obs"], e["plume"]
        ann = annual_table(bm, idx, last_full_year)
        train = list(range(1950, last_full_year + 1))
        mA, trA = fit_A(ann, train)
        loo = hindcast(bm, idx, last_full_year, mode="loo")
        # member predictors
        tgt = pd.period_range(f"{TARGET}-01", f"{TARGET}-12", freq="M")
        cols = pd.period_range(plume.columns.min(), f"{TARGET}-12", freq="M")
        P = plume.reindex(columns=cols)
        first = P.bfill(axis=1)                         # start month missing -> first forecast
        P = P.where(P.notna() | P.ffill(axis=1).notna(), first)
        jfm = P[[c for c in tgt[:3]]].ffill(axis=1).mean(axis=1).to_numpy()
        # C: observed part + member path, relaxing to a December value
        mf = monthly_frame(bm, TARGET)
        E_obs = convolve(idx, mf.index)                 # NaN beyond observations
        fit_mask = mf.index.year <= last_full_year
        mC = ModelC(mf, E_obs, fit_mask, train)
        decvals = strong_event_dec_values(idx, TARGET)
        h = kernel()
        tsel = mf.index.year == TARGET

        def ebar_for(dec_value):
            vals = np.empty(len(P))
            for j, (_, row) in enumerate(P.iterrows()):
                known = pd.concat([idx[idx.index < cols.min()], row.dropna()])
                path = path_with_relax(known, TARGET, dec_value)
                vals[j] = convolve(path, mf.index[tsel]).mean()
            return vals
        e0, e1 = ebar_for(0.0), ebar_for(1.0)           # linear in the December value
        # E at December TARGET-1 per member (uses member December if not yet observed)
        dp = pd.Period(f"{TARGET - 1}-12", "M")
        if dp in idx.index:
            Edec = np.full(len(P), convolve(idx, pd.PeriodIndex([dp]))[0])
        else:
            Edec = np.array([convolve(pd.concat([idx[idx.index < cols.min()], row.dropna()]),
                                      pd.PeriodIndex([dp]))[0] for _, row in P.iterrows()])
        sel = np.where(prod_of == ip)[0]
        n = len(sel)
        mem = rng.choice(len(P), size=n, p=weights)
        dT = dec_draw[sel]
        # --- A draws
        bA = rng.multivariate_normal(mA.b, mA.cov, size=n)
        XA = np.column_stack([np.ones(n), np.full(n, TARGET - 1970), np.full(n, (TARGET - 1970) ** 2), dT, jfm[mem]])
        resA = rng.choice(mA.res, size=n) * np.sqrt(mA.n / (mA.n - mA.k))
        yA = (XA * bA).sum(axis=1) + resA
        # --- C draws
        d27 = rng.choice(decvals, size=n)
        Ebar = e0[mem] + (e1[mem] - e0[mem]) * d27
        res_dec = dT - np.array([mC.fit_month(dp, x) for x in Edec])[mem]
        yC0 = mC.base_year(TARGET) + mC.beta * Ebar + mC.persistence(TARGET, res_dec)
        dbeta = mC.beta_se * rng.standard_normal(n)
        # a beta error also shifts the prior-year residuals that feed persistence
        psel = (mf.index.year == TARGET - 1) & (mf.index.month <= 11)
        Eprev = (E_obs[psel].sum() + Edec[mem]) / 12
        yC = yC0 + dbeta * ((Ebar - mC.Ebar_fit) - mC.rho[0] * (Edec[mem] - mC.Ebar_fit)
                            - mC.rho[2] * (Eprev - mC.Ebar_fit)) \
            + rng.choice(loo["e_C"].dropna().to_numpy(), size=n) * -1.0
        out["A"][sel], out["C"][sel] = yA, yC
        # central values (ensemble-weighted mean predictor, central December)
        jbar, ebar_c = float(np.dot(weights, jfm)), float(np.dot(weights, e0 + (e1 - e0) * decvals.mean()))
        xA_c = [TARGET - 1970, (TARGET - 1970) ** 2, dec_mu, jbar]
        cA = float(mA.predict(xA_c)[0])
        cC = mC.forecast(TARGET, ebar_c, dec_mu, float(np.dot(weights, Edec)))
        per[p] = dict(
            A=round(cA, 4), C=round(cC, 4), A_stdf=round(mA.stdf(xA_c), 4), A_leverage=round(mA.leverage(xA_c), 3),
            A_coefs={k: round(float(v), 5) for k, v in zip(["const"] + A_FEATS, mA.b)}, A_n=mA.n,
            C_beta=round(mC.beta, 4), C_beta_se_adj=round(mC.beta_se, 4), C_rho=round(float(mC.rho[0]), 3), C_rho_ann=round(float(mC.rho[2]), 3),
            C_prev_year_resid_jan_nov=round(mC.s11(TARGET) / 11, 4),
            jfm_target=round(jbar, 3), jfm_train_max=round(float(trA.jfm.max()), 3),
            Ebar_target=round(ebar_c, 3),
            Ebar_train_max=round(float(pd.Series(E_obs, mf.index)[fit_mask].groupby(mf.index[fit_mask].year).mean().max()), 3),
            plume_offset=round(e["offset"], 3), offset_months=e["offset_months"], obs_extended=e["extended"],
            latest_obs=round(float(idx.iloc[-1]), 3), strong_event_dec_values=np.round(decvals, 2).tolist(),
            mc_A=_summ(yA), mc_C=_summ(yC), loo=score(loo))
        if verbose:
            print(f"  {p:8s} A {cA:.3f} (stdf {mA.stdf(xA_c):.3f}, lev {mA.leverage(xA_c):.2f})  C {cC:.3f}  "
                  f"JFM {jbar:.2f} (train max {trA.jfm.max():.2f})  plume offset {e['offset']:+.2f}")
    out_draws = out[HEADLINE]
    total = out_draws + struct_sd * z_struct
    other = "A" if HEADLINE == "C" else "C"
    mix = np.where(rng.integers(0, 2, N) == 0, out["A"], out["C"]) + struct_sd * z_struct
    res = dict(
        target=TARGET, run_date=pd.Timestamp.now().strftime("%Y-%m-%d"),
        december=dict(source=dec_src, blend_value=round(dec_mu, 4), sd=round(dec_sd, 4)),
        partial_months=bm_log, last_full_year=int(last_full_year),
        prev_year=_summ(prev_draw), record_year=rec_year, record_value=round(float(annual_obs.max()), 4),
        enso=meta, per_product=per,
        central=dict(A=round(float(np.mean([v["A"] for v in per.values()])), 4),
                     C=round(float(np.mean([v["C"] for v in per.values()])), 4)),
        headline_form=HEADLINE, mc_model_only=_summ(out_draws), mc=_summ(total), struct_sd=struct_sd,
        mc_by_form={f: _summ(out[f] + struct_sd * z_struct) for f in ("A", "C")}, mc_equal_mix=_summ(mix),
        p_record_by_form={f: round(float((out[f] + struct_sd * z_struct > record_draw).mean()), 4) for f in ("A", "C")},
        p_record=round(float((total > record_draw).mean()), 4),
        p_prev_year_record=round(float((prev_draw > float(annual_obs.max())).mean()), 4),
        p_gt_1p5=round(float((total > 1.5).mean()), 4), p_gt_1p7=round(float((total > 1.7).mean()), 4),
        n_draws=N)
    res["central"]["headline"] = res["central"][HEADLINE]
    return res, pd.DataFrame({"t_target": total, "t_model_only": out_draws, "t_A": out["A"] + struct_sd * z_struct,
                              "t_C": out["C"] + struct_sd * z_struct, "t_prev": prev_draw,
                              "product": np.array(list(enso))[prod_of]})


def _summ(a):
    q = np.percentile(a, [2.5, 5, 25, 50, 75, 95, 97.5])
    return dict(zip(["p025", "p05", "p25", "median", "p75", "p95", "p975"], np.round(q, 4).tolist()))


def provisional_hindcast(bm, enso, year: int, estimate: dict) -> pd.DataFrame:
    """Walk-forward hindcast for a year that is not yet complete, scored
    against the current estimate of its annual mean (`estimate`: median, p05,
    p95). Same rules as hindcast(): fit on earlier years only, observed
    Nino 3.4 through April, then relaxation. C_obs_enso instead uses the
    observed index through its latest month (held flat to December) and shows
    how much of the error comes from the ENSO path."""
    rows = []
    for p, e in enso.items():
        idx = e["obs"]
        h = hindcast(bm, idx, year, "wf", years=[year]).iloc[0]
        mf = monthly_frame(bm, year)
        E_obs = convolve(idx, mf.index)
        train = list(range(1950, year))
        mC = ModelC(mf, E_obs, np.isin(mf.index.year, train), train)
        known = idx[idx.index.year <= year].dropna()
        path = path_with_relax(known, year, float(known.iloc[-1]))
        ysel = mf.index.year == year
        E_dec = E_obs[mf.index == pd.Period(f"{year - 1}-12", "M")][0]
        dec_prev = float(bm[(bm.year == year - 1) & (bm.month == 12)]["T"].iloc[0])
        rows.append(dict(product=p, year=year, estimate=estimate["median"], estimate_p05=estimate["p05"],
                         estimate_p95=estimate["p95"], C=h["C"], A=h["A"], A_rt=h["A_rt"], B=h["B"],
                         C_obs_enso=mC.forecast(year, float(convolve(path, mf.index[ysel]).mean()), dec_prev, E_dec),
                         nino34_through=str(known.index.max())))
    R = pd.DataFrame(rows).set_index("product")
    for c in ["C", "A", "A_rt", "B", "C_obs_enso"]:
        R["e_" + c] = R[c] - R["estimate"]
    return R


def last_full_year(bm: pd.DataFrame) -> int:
    return int(bm[bm.sigma == 0].groupby("year").month.count().loc[lambda s: s == 12].index.max())


def main():
    args = set(sys.argv[1:])
    OUT.mkdir(exist_ok=True)
    pi = load_temperatures()
    bm, bm_log = blend_monthly(pi)
    for l in bm_log:
        print("  [partial month]", {k: (float(v) if isinstance(v, np.floating) else v) for k, v in l.items()})
    enso, w, meta = build_enso(PRODUCTS)
    print("  ENSO:", json.dumps({k: meta[k] for k in ["latest_obs_month", "ref_latest", "n_members", "n_models"]}))
    print("  lead-0 corrections:", meta["lead0"])
    if "--hindcast" in args:
        last_full = last_full_year(bm)
        allres = {}
        for p in PRODUCTS:
            idx = enso[p]["obs"]
            wf, loo = hindcast(bm, idx, last_full, "wf"), hindcast(bm, idx, last_full, "loo")
            wf.round(4).to_csv(OUT / f"hindcast_wf_{p}.csv")
            loo.round(4).to_csv(OUT / f"hindcast_loo_{p}.csv")
            allres[p] = dict(walk_forward_1990on=score(wf), leave_one_out_1971on=score(loo))
            z = (wf.e_A / wf.A_sd)
            allres[p]["A_wf_cover90"] = round(float((z.abs() < 1.68).mean()), 3)
            s = allres[p]
            print(f"  hindcast {p}: walk-forward rmse C {s['walk_forward_1990on']['C']['rmse']} "
                  f"A {s['walk_forward_1990on']['A']['rmse']} B {s['walk_forward_1990on']['B']['rmse']} "
                  f"| leave-one-out C {s['leave_one_out_1971on']['C']['rmse']} "
                  f"A {s['leave_one_out_1971on']['A']['rmse']} B {s['leave_one_out_1971on']['B']['rmse']}")
        (OUT / "hindcast_scores.json").write_text(json.dumps(allres, indent=2))
    rng = np.random.default_rng(SEED)
    res, draws = forecast(pi, bm, bm_log, enso, w, meta, rng)
    (OUT / f"forecast_{TARGET}_results.json").write_text(json.dumps(res, indent=2, default=float))
    draws.round(4).to_csv(OUT / f"forecast_{TARGET}_draws.csv", index=False)
    if "--hindcast" in args and res["last_full_year"] < TARGET - 1:
        ph = provisional_hindcast(bm, enso, TARGET - 1, res["prev_year"])
        ph.round(4).to_csv(OUT / f"hindcast_wf_provisional_{TARGET - 1}.csv")
        print(f"  provisional {TARGET - 1} hindcast vs estimate {res['prev_year']['median']:.3f}: "
              f"C {ph.C.mean():.3f} ({ph.e_C.mean():+.3f}), with observed ENSO {ph.C_obs_enso.mean():.3f} "
              f"({ph.e_C_obs_enso.mean():+.3f}), A {ph.A.mean():.3f} ({ph.e_A.mean():+.3f})")
    print(json.dumps({k: res[k] for k in ["december", "prev_year", "record_year", "record_value", "central",
                                          "headline_form", "mc", "mc_by_form", "p_record_by_form",
                                          "p_record", "p_prev_year_record", "p_gt_1p5"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
