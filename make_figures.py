"""Figures for the README. Every number shown is computed from output/.

Run after `python year_ahead.py --hindcast` and `python enso_removal.py`:
    python make_figures.py
  -> figures/hindcast.png, figures/enso_removed.png, output/hindcast_summary.csv
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm

import year_ahead as ya

HERE = Path(__file__).resolve().parent
OUT, FIG = HERE / "output", HERE / "figures"
FIG.mkdir(exist_ok=True)

# Optional: point GMST_FONT_DIR at a folder of .ttf files to use them.
for f in Path(os.environ.get("GMST_FONT_DIR", "/nonexistent")).glob("*.ttf"):
    fm.fontManager.addfont(str(f))
have = {f.name for f in fm.fontManager.ttflist}
DISPLAY = next(f for f in ["Bricolage Grotesque", "Helvetica Neue", "Arial", "DejaVu Sans"] if f in have)
BODY = next(f for f in ["IBM Plex Sans", "Helvetica Neue", "Arial", "DejaVu Sans"] if f in have)
C = dict(bg="#faf9f6", text="#1f2430", dim="#5a6172", faint="#9198a8", grid="#e6e5e0",
         ember="#d94f2e", blue="#2e6fc9", obs="#1f2430")
plt.rcParams.update({"font.family": BODY, "font.size": 12.5, "axes.edgecolor": C["faint"],
                     "axes.labelcolor": C["dim"], "xtick.color": C["dim"], "ytick.color": C["dim"],
                     "figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "savefig.facecolor": C["bg"],
                     "axes.spines.top": False, "axes.spines.right": False})
PROD_LABEL = "ERSSTv5, ERSSTv6, HadISST1, COBE-SST2, DCENT-I"


def style(ax):
    ax.grid(axis="y", color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def header(fig, title, subtitle, left):
    fig.text(left, 0.965, title, fontsize=21, fontweight="bold", family=DISPLAY, color=C["text"], va="top")
    fig.text(left, 0.905, subtitle, fontsize=12.5, color=C["dim"], va="top", linespacing=1.35)


def hindcast_figure():
    wf = {p: pd.read_csv(OUT / f"hindcast_wf_{p}.csv", index_col=0) for p in ya.PRODUCTS}
    R = json.loads((OUT / f"forecast_{ya.TARGET}_results.json").read_text())
    obs = wf[ya.PRODUCTS[0]]["obs"]
    S = pd.DataFrame({"observed": obs})
    for col, name in [("C", "kernel"), ("A", "levels"), ("B", "older_dT")]:
        S[name] = pd.concat([wf[p][col] for p in ya.PRODUCTS], axis=1).mean(axis=1)
        S[f"{name}_error"] = S[name] - S["observed"]
    S["kernel_min"] = pd.concat([wf[p]["C"] for p in ya.PRODUCTS], axis=1).min(axis=1)
    S["kernel_max"] = pd.concat([wf[p]["C"] for p in ya.PRODUCTS], axis=1).max(axis=1)
    S["status"] = "observed"
    # provisional hindcast for the year in progress, against its current estimate (not in the RMSE)
    pf = OUT / f"hindcast_wf_provisional_{ya.TARGET - 1}.csv"
    P = pd.read_csv(pf, index_col=0) if pf.exists() else None
    out = S.copy()
    if P is not None:
        py_ = int(P.year.iloc[0])
        out.loc[py_] = dict(observed=P.estimate.mean(), kernel=P.C.mean(), kernel_error=P.e_C.mean(),
                            levels=P.A.mean(), levels_error=P.e_A.mean(), older_dT=P.B.mean(),
                            older_dT_error=P.e_B.mean(), kernel_min=P.C.min(), kernel_max=P.C.max(),
                            status="estimate (year incomplete)")
    out.round(4).to_csv(OUT / "hindcast_summary.csv")
    S = S.drop(columns="status")
    rmse = {n: float(np.sqrt((S[f"{n}_error"] ** 2).mean())) for n in ["kernel", "levels", "older_dT"]}
    bias = float(S["kernel_error"].mean())
    worst = S["kernel_error"].abs().idxmax()
    n, y0, y1 = len(S), int(S.index.min()), int(S.index.max())
    rmse_incl = float(np.sqrt(np.append(S["kernel_error"].to_numpy() ** 2, P.e_C.mean() ** 2).mean())) if P is not None else None
    skipped = sorted(set(range(y0, y1 + 1)) - set(S.index))
    # all annual observations for context (complete years)
    bm, _ = ya.blend_monthly(ya.load_temperatures())
    ann = bm[bm.sigma == 0].pivot(index="year", columns="month", values="T").dropna().mean(axis=1).loc[y0:]
    tgt, mc, prev = R["target"], R["mc"], R["prev_year"]

    fig = plt.figure(figsize=(12.5, 9.2))
    L, Rr = 0.075, 0.975
    ax = fig.add_axes([L, 0.375, Rr - L, 0.435])
    bx = fig.add_axes([L, 0.165, Rr - L, 0.16], sharex=ax)
    header(fig, f"Year-ahead hindcasts of global temperature, {y0}–{y1}",
           f"Each year predicted by the kernel model fitted only to earlier years (walk-forward), mean of five SST products.\n"
           f"Annual mean of six temperature datasets, °C above 1850–1900. RMSE {rmse['kernel']:.3f}°C over {n} years.", L)
    for a in (ax, bx):
        style(a)
        a.axvspan(skipped[0] - 0.5, skipped[-1] + 0.5, color=C["grid"], alpha=0.75, lw=0)
    ax.plot(ann.index, ann.values, "-", color=C["obs"], lw=1.6, zorder=3)
    ax.plot(ann.index, ann.values, "o", color=C["obs"], ms=5.5, zorder=4, label="Observed")
    ax.vlines(S.index, S["observed"], S["kernel"], color=C["ember"], lw=1.1, alpha=0.55, zorder=2)
    ax.plot(S.index, S["kernel"], "o", mfc=C["bg"], mec=C["ember"], mew=2.0, ms=7.5, zorder=5,
            label="Hindcast (made with data through the prior December)")
    # current-year estimate and forecast
    ax.errorbar([tgt - 1], [prev["median"]], yerr=[[prev["median"] - prev["p05"]], [prev["p95"] - prev["median"]]],
                fmt="o", color=C["faint"], ms=5.5, capsize=0, lw=1.5, zorder=4)
    ax.plot([y1, tgt - 1], [ann[y1], prev["median"]], "-", color=C["faint"], lw=1.3, zorder=2)
    ax.errorbar([tgt], [mc["median"]], yerr=[[mc["median"] - mc["p05"]], [mc["p95"] - mc["median"]]],
                fmt="o", color=C["ember"], ms=8.5, capsize=4, lw=2.2, zorder=6,
                label=f"{tgt} forecast, median and 5–95% range")
    ax.annotate(f"{tgt}: {mc['median']:.2f}°C\n({mc['p05']:.2f}–{mc['p95']:.2f})", (tgt, mc["p95"]),
                xytext=(0, 8), textcoords="offset points", ha="center", va="bottom", fontsize=11.5,
                color=C["ember"], fontweight="bold", linespacing=1.3)
    ax.annotate(f"{tgt - 1} estimate\n(Jan–Nov observed)", (tgt - 1, prev["median"]), xytext=(-22, 30),
                textcoords="offset points", ha="right", va="bottom", fontsize=10.5, color=C["dim"],
                arrowprops=dict(arrowstyle="-", color=C["faint"], lw=0.8))
    if P is not None:
        ax.vlines([tgt - 1], P.C.mean(), prev["median"], color=C["ember"], lw=1.1, alpha=0.55, zorder=2)
        ax.plot([tgt - 1], [P.C.mean()], "o", mfc=C["bg"], mec=C["ember"], mew=2.0, ms=7.5, zorder=5)
        ax.annotate(f"{tgt - 1}: {P.e_C.mean():+.2f}°C\nvs estimate".replace("-", "−"), (tgt - 1, P.C.mean()),
                    xytext=(0, -11), textcoords="offset points", ha="center", va="top", fontsize=11, color=C["dim"],
                    linespacing=1.25)
    ax.text(np.mean([skipped[0], skipped[-1]]), 1.03, "not scored:\nPinatubo", ha="center", va="center",
            fontsize=10.5, color=C["dim"], linespacing=1.3)
    miss = S.loc[worst, "kernel_error"]
    ax.annotate(f"{worst}: {miss:+.2f}°C".replace("-", "\u2212"), (worst, S.loc[worst, "kernel"]),
                xytext=(6, -12), textcoords="offset points", ha="left", va="top", fontsize=11, color=C["dim"])
    ax.set_ylabel("°C above 1850–1900")
    ax.set_ylim(0.3, 2.2)
    ax.set_xlim(y0 - 0.8, tgt + 1.1)
    ax.legend(loc="upper left", frameon=False, fontsize=11.5, handletextpad=0.4, borderaxespad=0.2)
    plt.setp(ax.get_xticklabels(), visible=False)

    e = S["kernel_error"]
    bx.bar(e.index, e.values, width=0.72, color=[C["ember"] if v > 0 else C["blue"] for v in e.values], zorder=3)
    if P is not None:
        bx.bar([tgt - 1], [P.e_C.mean()], width=0.72, facecolor=C["bg"], hatch="////", lw=1.2,
               edgecolor=C["ember"] if P.e_C.mean() > 0 else C["blue"], zorder=3)
    bx.axhline(0, color=C["dim"], lw=0.9, zorder=4)
    for s in (-1, 1):
        bx.axhline(s * rmse["kernel"], color=C["faint"], lw=1.0, ls=(0, (4, 3)), zorder=2)
    bx.text(tgt + 1.0, rmse["kernel"] + 0.012, f"± RMSE ({rmse['kernel']:.3f}°C)", ha="right", va="bottom",
            fontsize=10.5, color=C["dim"])
    bx.set_ylabel("Hindcast minus\nobserved (°C)")
    lim = np.ceil(e.abs().max() / 0.05) * 0.05 + 0.02
    bx.set_ylim(-lim, lim)
    bx.set_xticks(range(1990, tgt + 1, 5))
    bx.text(y0 - 0.5, lim * 0.93, "too warm", fontsize=10, color=C["ember"], va="top")
    bx.text(y0 - 0.5, -lim * 0.93, "too cool", fontsize=10, color=C["blue"], va="bottom")
    fig.text(L, 0.108,
             f"Mean error {bias:+.3f}°C. RMSE of the same test for the levels regression: {rmse['levels']:.3f}°C; "
             f"for the older change-in-temperature model: {rmse['older_dT']:.3f}°C.\n"
             + (f"{tgt - 1} (hatched) is scored against the current estimate of its annual mean and is not in the RMSE; "
                f"including it gives {rmse_incl:.3f}°C.\n" if P is not None else "") +
             f"Hindcasts use observed Niño 3.4 through April of the target year in place of a seasonal forecast, "
             f"so real-time errors would be somewhat larger.\nSST products: {PROD_LABEL}.",
             fontsize=10, color=C["dim"], va="top", linespacing=1.45)
    fig.savefig(FIG / "hindcast.png", dpi=160)
    plt.close(fig)
    print(f"rmse incl provisional year: {rmse_incl}")
    print(f"hindcast: n={n} rmse={rmse} bias={bias:+.4f} worst={worst} ({S.loc[worst, 'kernel_error']:+.3f})")


def enso_figure():
    m = pd.read_csv(OUT / "enso_removed_monthly.csv")
    fit = json.loads((OUT / "enso_removal_fit.json").read_text())
    t = m.year + (m.month - 0.5) / 12
    sel = t >= 1970
    r12 = lambda s: s.rolling(12, center=True).mean()
    betas = [v["beta"] for v in fit["per_product_kernel"].values()]
    sd = fit["annual_sd_about_quadratic_trend"]
    last = pd.Period(year=int(m.year.iloc[-1]), month=int(m.month.iloc[-1]), freq="M").strftime("%B %Y")

    fig = plt.figure(figsize=(12.5, 9.0))
    L, Rr = 0.075, 0.975
    ax = fig.add_axes([L, 0.385, Rr - L, 0.425])
    bx = fig.add_axes([L, 0.115, Rr - L, 0.21], sharex=ax)
    header(fig, "Global temperature with El Niño and La Niña removed",
           f"12-month running mean of six temperature datasets, °C above 1850–1900, through {last}. ENSO response fitted\n"
           f"as Niño 3.4 through an exponential kernel with an 8-month mean lag ({min(betas):.2f}–{max(betas):.2f}°C per °C of Niño 3.4).", L)
    for a in (ax, bx):
        style(a)
    ax.plot(t[sel], r12(m["T"])[sel], color=C["faint"], lw=1.6, label="Observed")
    ax.plot(t[sel], r12(m["T_enso_removed"])[sel], color=C["ember"], lw=2.4, label="ENSO removed")
    for yr, name in [(1982.25, "El Chichón"), (1991.46, "Pinatubo")]:
        ax.annotate(name, (yr, 0.08), ha="left", va="bottom", fontsize=10.5, color=C["dim"], xytext=(4, 0),
                    textcoords="offset points")
        ax.axvline(yr, ymax=0.16, color=C["faint"], lw=1)
    ax.set_ylabel("°C above 1850–1900")
    ax.set_ylim(0.0, 1.8)
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    plt.setp(ax.get_xticklabels(), visible=False)
    c = m["enso"]
    bx.fill_between(t[sel], 0, c[sel], where=c[sel] >= 0, color=C["ember"], alpha=0.85, lw=0, interpolate=True)
    bx.fill_between(t[sel], 0, c[sel], where=c[sel] < 0, color=C["blue"], alpha=0.85, lw=0, interpolate=True)
    bx.plot(t[sel], m["enso_single_lag"][sel], color=C["text"], lw=0.9, label="Single 3-month lag, for comparison")
    bx.axhline(0, color=C["dim"], lw=0.8)
    bx.set_ylabel("ENSO contribution\n(°C, monthly)")
    bx.set_xlim(1970, t.iloc[-1] + 0.6)
    bx.set_ylim(-0.3, 0.3)
    bx.legend(loc="upper left", frameon=False, fontsize=10.5, borderaxespad=0.1)
    fig.text(L, 0.058,
             f"Volcanic cooling is included in the fit but not removed. Scatter of annual means about a quadratic trend, "
             f"excluding volcanic years: {sd['raw']['excluding_volcanic_years']:.3f}°C observed,\n"
             f"{sd['kernel_enso_removed']['excluding_volcanic_years']:.3f}°C with the kernel, "
             f"{sd['single_lag_enso_removed']['excluding_volcanic_years']:.3f}°C with a single lag (in-sample). "
             f"Mean of five SST products: {PROD_LABEL}.",
             fontsize=10, color=C["dim"], va="top", linespacing=1.45)
    fig.savefig(FIG / "enso_removed.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    hindcast_figure()
    enso_figure()
