"""Odds that 2026 beats 2024 in each of six global temperature datasets, and
odds that the gap is larger than the dataset's own uncertainty.

With observations through November (October for HadCRUT5), 2026 is completed
directly:
  * ERA5: the Climate Dashboard's annual value, which is the observed days plus
    the December projection (ERA5 month to date + ECMWF extended-range ensemble).
  * Other datasets: each missing month = previous month
    + beta * (ERA5 change) + phi * (previous month's residual) + noise,
    fitted per dataset on 1979-2025 month-to-month changes.
  * 2026 annual = mean of the 12 months; margin = 2026 minus the dataset's 2024.
  * Six-dataset average margin = mean of the six margins, draw by draw.
A margin is "clear" if it exceeds the one-sided 95% uncertainty on the
difference between two years in that dataset (data/dataset_difference_sigma.json).

Run: python record_odds/record_odds.py        (seed fixed; results are exact)
"""
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA, OUT, FIG = HERE / "data", HERE / "output", HERE.parent / "figures"
COLS = ["hadcrut5", "gistemp", "noaa", "berkeley", "copernicus", "jra3q"]
OTHERS = [c for c in COLS if c != "copernicus"]
NAMES = {"hadcrut5": "HadCRUT5", "gistemp": "GISTEMP", "noaa": "NOAA", "berkeley": "Berkeley Earth",
         "copernicus": "ERA5", "jra3q": "JRA-3Q", "blend": "Six-dataset average"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
YEAR, RECORD_YEAR = 2026, 2024
FIT_YEARS, N, SEED = (1979, 2025), 10000, 42
Z90 = 1.645


def load_inputs():
    live = pd.read_csv(DATA / "monthly_six_datasets_1981_2010.csv")
    era = json.loads((DATA / "era5_dashboard_2026-12-31.json").read_text())
    sig = json.loads((DATA / "dataset_difference_sigma.json").read_text())
    return live, era, sig


def fit_response(live):
    """Per dataset: monthly change = beta * ERA5 change + phi * previous residual + noise."""
    s = live.sort_values(["year", "month"]).reset_index(drop=True)
    fit = {}
    for c in OTHERS:
        x = s[["year", "month", c, "copernicus"]].copy()
        x["dy"], x["dx"] = x[c].diff(), x["copernicus"].diff()
        f = x[x.year.between(*FIT_YEARS)].dropna()
        b0 = float((f.dy * f.dx).sum() / (f.dx ** 2).sum())
        x["e"] = x.dy - b0 * x.dx
        x["el"] = x.e.shift(1)
        f = x[x.year.between(*FIT_YEARS)].dropna()
        A = np.c_[f.dx, f.el]
        with np.errstate(all="ignore"):            # spurious BLAS warnings on some macOS builds
            co = np.linalg.lstsq(A, f.dy, rcond=None)[0]
            res = f.dy.values - A @ co
        e26 = x[x.year == YEAR].set_index("month")["e"].dropna()
        fit[c] = {"beta0": b0, "beta": float(co[0]), "phi": float(co[1]),
                  "sigma": float(res.std(ddof=2)), "n": int(len(f)),
                  "resid_2026": {int(m): float(v) for m, v in e26.items()}}
    return fit


def simulate(live, era, fit, dec_shift=0.0, bias_correct=True):
    """Margin draws (2026 minus 2024, degC) per dataset and for the six-dataset mean.
    dec_shift moves the ERA5 December projection (degC) for sensitivity tests.
    bias_correct adds each dataset's mean hindcast error (observed minus filled)
    to its annual margin."""
    rng = np.random.default_rng(SEED)
    r26 = live[live.year == YEAR].set_index("month")
    a24 = live[live.year == RECORD_YEAR][COLS].mean()
    dp = era["december_2026_projection"]
    off = era["december_offset_1850_1900_minus_1981_2010"]
    dec_sd = (dp["p95"] - dp["p05"]) / (2 * Z90)
    z = rng.standard_normal(N)
    era_dec = dp["median"] + dec_shift - off + dec_sd * z      # 1981-2010 scale
    era_obs = {m: float(r26.loc[m, "copernicus"]) for m in range(1, 12)}

    ann = era["annual_2026"]
    margin = {"copernicus": ann["prediction"] - era["annual_2024_record"]
              + (dec_shift + dec_sd * z) * 31 / 365}
    info = {"copernicus": 11}
    dec_med = {"copernicus": float(np.median(era_dec))}
    for c in OTHERS:
        f = fit[c]
        last = int(r26[c].last_valid_index())
        vals = {m: np.full(N, float(r26.loc[m, c])) for m in range(1, last + 1)}
        prev, e_prev = vals[last], np.full(N, f["resid_2026"][last])
        for m in range(last + 1, 13):
            dx = (era_dec - era_obs[11]) if m == 12 else np.full(N, era_obs[m] - era_obs[m - 1])
            d = f["beta"] * dx + f["phi"] * e_prev + rng.normal(0, f["sigma"], N)
            vals[m] = prev + d
            e_prev, prev = d - f["beta0"] * dx, vals[m]
        margin[c] = np.mean([vals[m] for m in range(1, 13)], axis=0) - float(a24[c])
        info[c], dec_med[c] = last, float(np.median(vals[12]))
    if bias_correct:
        for c, e in hindcast_errors(live, fit, info).items():
            margin[c] = margin[c] + e.mean()
    margin["blend"] = np.mean([margin[c] for c in COLS], axis=0)
    return margin, info, dec_med


def hindcast_errors(live, fit, info):
    """Annual-mean error (degC, observed minus filled) from filling the same missing
    months in each past year with the observed ERA5 changes. In-sample fit."""
    out = {}
    for c in OTHERS:
        f, last, err = fit[c], info[c], {}
        for y in range(FIT_YEARS[0] + 1, FIT_YEARS[1] + 1):
            d = live[live.year == y].set_index("month")
            step = lambda col, m: d.loc[m, col] - d.loc[m - 1, col]
            v, e, tot = d.loc[last, c], step(c, last) - f["beta0"] * step("copernicus", last), 0.0
            for m in range(last + 1, 13):
                dx = step("copernicus", m)
                dd = f["beta"] * dx + f["phi"] * e
                v, e = v + dd, dd - f["beta0"] * dx
                tot += d.loc[m, c] - v
            err[y] = tot / 12
        out[c] = pd.Series(err)
    return out


def classify(margin, sd, crit):
    thr = crit * sd
    return {"record_pct": 100 * float((margin > 0).mean()),
            "clear_record_pct": 100 * float((margin > thr).mean()),
            "statistical_tie_pct": 100 * float((np.abs(margin) <= thr).mean()),
            "clearly_below_pct": 100 * float((margin < -thr).mean()),
            "threshold_C": thr}


def table(margin, info, sig, scale=1.0, floor=0.0):
    rows = []
    for k in COLS + ["blend"]:
        s = sig["datasets"][k]
        sd = max(scale * s["sigma_d"], floor)
        if k == "blend":       # between-dataset scatter is a floor for the average only
            sd = max(sd, sig["structural_sigma_lag2"])
        m = margin[k]
        # projection spread plus the dataset's own uncertainty on a two-year difference
        # (scaled so that 5-95% of the second term is +/- crit * sigma_d)
        tot = m + np.random.default_rng(SEED + 1).normal(0, s["crit"] * sd / Z90, N)
        rows.append({"key": k, "dataset": NAMES[k],
                     "observed_through": MONTHS[info[k] - 1] if k in info else "",
                     **classify(m, sd, s["crit"]),
                     "median_margin_C": float(np.median(m)),
                     "margin_p05_C": float(np.quantile(m, .05)),
                     "margin_p95_C": float(np.quantile(m, .95)),
                     "total_p05_C": float(np.quantile(tot, .05)),
                     "total_p95_C": float(np.quantile(tot, .95)),
                     "sigma_d_C": sd, "sigma_source": s["source"]})
    return pd.DataFrame(rows)


def pct(p):
    return ">99%" if p > 99 else ("<1%" if p < 1 else f"{round(p)}%")


def headline(per):
    words = ["none", "one", "two", "three", "four", "five", "all six"]
    n = int((per.record_pct > 99).sum())
    return f"2026 is virtually certain to be the warmest year on record in {words[n]} of six datasets"


def chart_social(df, era):
    """One panel, large type: odds that 2026 beats 2024 in each dataset."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    red, blue, navy, ink, muted = "#C7432B", "#2f8fce", "#0b4572", "#333333", "#666666"
    plt.rcParams.update({"font.family": ["PT Sans", "DejaVu Sans"]})
    per = df[df.key != "blend"].sort_values("median_margin_C", ascending=False)
    d = pd.concat([per, df[df.key == "blend"]])
    yy = np.r_[np.arange(len(per), 0, -1) + 0.35, 0.0]
    fig = plt.figure(figsize=(10.8, 9), dpi=150)
    ax = fig.add_axes([0.235, 0.17, 0.52, 0.585])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.barh(yy, 100, color="#f0f0f0", height=0.66)
    cols = [red if p >= 50 else blue for p in per.record_pct] + [navy]
    ax.barh(yy, d.record_pct, color=cols, height=0.66)
    for y, p, m, c in zip(yy, d.record_pct, d.median_margin_C, cols):
        inside = p > 50
        ax.text(p - 2 if inside else p + 2, y, pct(p), ha="right" if inside else "left",
                va="center", fontsize=21, fontweight="bold", color="white" if inside else c)
        ax.text(118, y, f"{m:+.3f}°C".replace("-", "\u2212"), ha="center", va="center",
                fontsize=18, color=ink)
    ax.text(118, yy[0] + 0.62, "2026 minus 2024", ha="center", fontsize=14, color=muted)
    ax.text(0, yy[0] + 0.62, "Chance of a new record", ha="left", fontsize=14, color=muted)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.5, yy[0] + 0.5)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=14, color=muted)
    ax.set_yticks(yy, d.dataset, fontsize=18, color=ink)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0)
    lag = "; ".join(f"{r.dataset} through {r.observed_through}" for r in per.itertuples()
                    if r.observed_through != "November")
    asof = f"{pd.Timestamp(era['as_of']):%-d %B %Y}"
    fig.text(0.03, 0.965, textwrap.fill(headline(per), 50), fontsize=27, color=ink,
             fontweight="bold", va="top", linespacing=1.15)
    fig.text(0.03, 0.853, "Probability that 2026 ends up warmer than 2024, the record year in all six",
             fontsize=17, color=muted, va="top")
    fig.text(0.03, 0.03, f"Observations through November ({lag}), with December projected from ERA5 data "
             "and\nECMWF forecasts. °C values are the central estimate of the 2026 minus 2024 annual mean.\n"
             f"Data as of {asof}. Analysis: Zeke Hausfather", fontsize=12.5, color=muted,
             va="bottom", linespacing=1.4)
    fig.savefig(FIG / "record_odds_2026_social.png", dpi=150, facecolor="white")
    plt.close(fig)


def chart_margin(df, era):
    """Social figure: 2026 minus the 2024 record, with projection and total uncertainty."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    red, blue, navy, ink, muted = "#C7432B", "#2f7fbf", "#0b4572", "#222222", "#666666"
    plt.rcParams.update({"font.family": ["PT Sans", "DejaVu Sans"]})
    per = df[df.key != "blend"].sort_values("median_margin_C", ascending=False)
    d = pd.concat([per, df[df.key == "blend"]])
    yy = np.r_[np.arange(len(per), 0, -1) + 0.45, 0.0]
    fig = plt.figure(figsize=(10.8, 10.8), dpi=150)
    ax = fig.add_axes([0.235, 0.252, 0.565, 0.513])
    for s in ax.spines.values():
        s.set_visible(False)
    x0, x1, y0, y1 = -0.045, 0.095, -0.6, yy[0] + 0.6
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.axvspan(0, x1, color="#fbeeea", lw=0, zorder=0)
    ax.axvspan(x0, 0, color="#ecf3f9", lw=0, zorder=0)
    ax.axvline(0, color=ink, lw=2.2, zorder=1)
    ax.axhline(0.72, color="white", lw=4, zorder=1.5)
    for y, r in zip(yy, d.itertuples()):
        c = navy if r.key == "blend" else (red if r.median_margin_C > 0 else blue)
        ax.plot([r.total_p05_C, r.total_p95_C], [y, y], color=c, lw=15, alpha=0.30, solid_capstyle="butt", zorder=2)
        ax.plot([r.margin_p05_C, r.margin_p95_C], [y, y], color=c, lw=15, alpha=0.75, solid_capstyle="butt", zorder=3)
        ax.scatter(r.median_margin_C, y, s=250, color=c, edgecolor="white", lw=2.2, zorder=4)
        ax.text(1.17, y, f"{r.median_margin_C:+.3f}°C".replace("-", "\u2212"), transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=20, fontweight="bold", color=c)
    ax.text(1.17, y1 + 0.12, "2026 minus\n2024", transform=ax.get_yaxis_transform(), ha="center", va="bottom",
            fontsize=14, color=muted, linespacing=1.15)
    ax.text(0.002, y1 + 0.12, "Warmer than 2024 \u2192", ha="left", va="bottom", fontsize=16, color=red, fontweight="bold")
    ax.text(-0.002, y1 + 0.12, "\u2190 Cooler", ha="right", va="bottom", fontsize=16, color=blue, fontweight="bold")
    ticks = [-0.04, -0.02, 0, 0.02, 0.04, 0.06, 0.08]
    ax.set_xticks(ticks, ["2024\nrecord" if v == 0 else f"{v:+.2f}".replace("-", "\u2212") for v in ticks],
                  fontsize=14, color=muted)
    ax.set_xlabel("2026 annual temperature minus 2024 (°C)", fontsize=15, color=muted, labelpad=8)
    ax.set_yticks(yy, d.dataset, fontsize=19, color=ink)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.tick_params(length=0, pad=8)
    words = ["none", "one", "two", "three", "four", "five", "all six"]
    n = int((per.record_pct > 99).sum())
    fig.text(0.035, 0.968, f"2026 is set to be the hottest year on record\nin {words[n]} of six global temperature datasets",
             fontsize=28, color=ink, fontweight="bold", va="top", linespacing=1.15)
    fig.text(0.035, 0.864, "How far each dataset's 2026 estimate sits above or below its own 2024 record",
             fontsize=17.5, color=muted, va="top")
    kx = fig.add_axes([0.035, 0.112, 0.93, 0.04])
    kx.set_xlim(0, 100)
    kx.set_ylim(0, 1)
    kx.axis("off")
    g = "#555555"
    kx.scatter(1.5, .5, s=170, color=g, edgecolor="white")
    kx.text(3.7, .5, "Central estimate", va="center", fontsize=14, color=ink)
    kx.plot([24, 29], [.5, .5], color=g, lw=13, alpha=0.75, solid_capstyle="butt")
    kx.text(30.3, .5, "Range from months not yet in", va="center", fontsize=14, color=ink)
    kx.plot([62, 67], [.5, .5], color=g, lw=13, alpha=0.30, solid_capstyle="butt")
    kx.text(68.3, .5, "Plus measurement uncertainty", va="center", fontsize=14, color=ink)
    lag = "; ".join(f"{r.dataset} to {r.observed_through}" for r in per.itertuples() if r.observed_through != "November")
    asof = f"{pd.Timestamp(era['as_of']):%-d %B %Y}"
    fig.text(0.035, 0.025, f"Ranges are 5–95%. Monthly data to November ({lag}), with the rest projected from ERA5 daily data and ECMWF "
             "forecasts.\nMeasurement uncertainty is for the difference between two years, estimated from ensembles of each dataset "
             f"or a related one.\nData as of {asof}. Analysis: Zeke Hausfather", fontsize=12, color=muted, va="bottom", linespacing=1.4)
    fig.savefig(FIG / "record_margin_2026_social.png", dpi=150, facecolor="white")
    plt.close(fig)


def chart(df, era):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    red, orange, blue, navy, grey, ink, muted = ("#C7432B", "#DF9239", "#2f8fce", "#0b4572",
                                                 "#c9c9c9", "#333333", "#666666")
    plt.rcParams.update({"font.family": ["PT Sans", "DejaVu Sans"], "font.size": 13,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#e6e6e6",
                         "axes.labelcolor": muted, "xtick.color": muted, "ytick.major.size": 0,
                         "axes.axisbelow": True, "legend.frameon": False})
    per = df[df.key != "blend"].sort_values("median_margin_C", ascending=False)
    d = pd.concat([per, df[df.key == "blend"]])
    yy = np.arange(len(d))[::-1]
    fig = plt.figure(figsize=(12.8, 7.3), dpi=150)
    axL = fig.add_axes([0.165, 0.15, 0.33, 0.56])
    axR = fig.add_axes([0.575, 0.15, 0.405, 0.56])
    for ax in (axL, axR):
        ax.grid(axis="x", color="#e6e6e6", lw=1)
        ax.set_ylim(-0.6, len(d) - 0.4)
    band = lambda p: red if p >= 66 else (orange if p >= 33 else blue)
    axL.barh(yy, d.record_pct, color=[band(p) for p in d.record_pct[:-1]] + [navy], height=0.62)
    for y, p in zip(yy, d.record_pct):
        axL.annotate(pct(p), xy=(p, y), xytext=(6, 0), textcoords="offset points", va="center",
                     fontsize=12.5, color=ink, fontweight="bold")
    for x0 in (33, 66):
        axL.axvline(x0, color="#999999", ls=":", lw=1, zorder=0.5)
    axL.set_xlim(0, 122)
    axL.set_xticks([0, 20, 40, 60, 80, 100])
    axL.set_yticks(yy, [f"{n}*" if o not in ("November", "") else n
                        for n, o in zip(d.dataset, d.observed_through)])
    axL.tick_params(axis="y", labelsize=12.5, colors=ink)
    axL.set_xlabel("Chance that 2026 beats 2024 (%)", fontsize=12)
    axL.set_title("Any record", loc="left", fontsize=13.5, color=ink, fontweight="bold", pad=34)
    left = np.zeros(len(d))
    for col, colour, lab in (("clear_record_pct", red, "Clear record"),
                             ("statistical_tie_pct", grey, "Statistical tie"),
                             ("clearly_below_pct", blue, "Clearly below 2024")):
        v = d[col].values
        axR.barh(yy, v, left=left, color=colour, height=0.62, label=lab)
        for y, l0, w in zip(yy, left, v):
            if w >= 9:
                axR.text(l0 + w / 2, y, pct(w), ha="center", va="center", fontsize=11.5,
                         color=ink if colour == grey else "white", fontweight="bold")
        left = left + v
    axR.set_xlim(0, 100)
    axR.set_yticks(yy, [""] * len(d))
    axR.set_xlabel("Probability (%)", fontsize=12)
    axR.set_title("Clear record or statistical tie", loc="left", fontsize=13.5, color=ink,
                  fontweight="bold", pad=34)
    axR.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, fontsize=10.5,
               handlelength=1.1, columnspacing=1.2, borderaxespad=0.2)
    asof = f"{pd.Timestamp(era['as_of']):%-d %B %Y}"
    head = headline(per)
    lag = per[per.observed_through != "November"]
    sub = ("Probability that 2026 is warmer than 2024 in each dataset (left) and that the gap is "
           "larger than the dataset's own uncertainty (right), %. Observations through November "
           "plus a projected December."
           + "".join(f" *{r.dataset} through {r.observed_through}." for r in lag.itertuples()))
    fig.text(0.015, 0.97, head, fontsize=19, color=ink, fontweight="bold", va="top")
    fig.text(0.015, 0.905, textwrap.fill(sub, int(fig.get_figwidth() * 11.6)), fontsize=12.5,
             color=muted, va="top", linespacing=1.3)
    fig.text(0.015, 0.02, "Sources: Berkeley Earth, NASA GISTEMP, NOAA GlobalTemp, Met Office "
             f"HadCRUT5, Copernicus ERA5, JMA JRA-3Q; ECMWF. Data as of {asof}.",
             fontsize=10.5, color=muted, va="bottom")
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "record_odds_2026.png", dpi=150, facecolor="white")
    plt.close(fig)
    return head


def main():
    live, era, sig = load_inputs()
    fit = fit_response(live)
    margin, info, dec_med = simulate(live, era, fit)
    df = table(margin, info, sig)
    OUT.mkdir(exist_ok=True)
    df.drop(columns="key").round(4).to_csv(OUT / "record_odds_2026.csv", index=False)

    dp = era["december_2026_projection"]
    sens = {"sigma_x1.5": table(margin, info, sig, scale=1.5),
            "structural_floor": table(margin, info, sig, floor=sig["structural_sigma_lag2"]),
            "december_+0.05C": table(simulate(live, era, fit, dec_shift=0.05)[0], info, sig),
            "december_-0.05C": table(simulate(live, era, fit, dec_shift=-0.05)[0], info, sig)}
    err = hindcast_errors(live, fit, info)
    sens["no_bias_correction"] = table(simulate(live, era, fit, bias_correct=False)[0], info, sig)
    pd.DataFrame([{"dataset": NAMES[c], "mean_C": e.mean(), "sd_C": e.std(), "min_C": e.min(),
                   "max_C": e.max(),
                   "mean_2010_2025_C": e.loc[2010:].mean()} for c, e in err.items()]).round(4).to_csv(
        OUT / "record_odds_2026_hindcast.csv", index=False)
    s = pd.concat([t.assign(case=k)[["case", "dataset", "record_pct", "clear_record_pct",
                                      "statistical_tie_pct", "clearly_below_pct"]]
                   for k, t in sens.items()])
    s.round(1).to_csv(OUT / "record_odds_2026_sensitivities.csv", index=False)
    (OUT / "record_odds_2026_fit.json").write_text(json.dumps(
        {"fit": {k: {a: b for a, b in v.items() if a != "resid_2026"} for k, v in fit.items()},
         "december_median_1981_2010_before_bias_correction": dec_med, "era5_december_1850_1900": dp}, indent=1))
    head = chart(df, era)
    chart_social(df, era)
    chart_margin(df, era)
    pd.set_option("display.width", 220)
    print(df.drop(columns=["key", "sigma_source"]).round(3).to_string(index=False))
    print(s.round(1).pivot(index="dataset", columns="case", values="record_pct").to_string())
    print(s.round(1).pivot(index="dataset", columns="case", values="clear_record_pct").to_string())
    print(head)


if __name__ == "__main__":
    main()
