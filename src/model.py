"""Weekly model of supplier sites. Stoppages emerge from capacity and stock.

An internal disruption lowers first-pass yield and raises downtime. The site then
needs more test hours per good unit, ships from stock and stops the customer line
only when stock runs out. Sudden stoppages have no earlier sign in any record.
"""
import json
from pathlib import Path
import numpy as np

WEEKS_PER_MONTH = 52 / 12
DAYS_PER_WEEK = 5.0  # working days of demand per week


def load_config(path=None, **changes):
    path = path or Path(__file__).resolve().parents[1] / "config" / "base.json"
    cfg = {k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}
    unknown = set(changes) - set(cfg)
    if unknown:
        raise KeyError(f"unknown settings: {unknown}")
    cfg.update(changes)
    return cfg


def month_ends(n_months):
    """Index of the last week of each month."""
    return np.round(np.arange(1, n_months + 1) * WEEKS_PER_MONTH).astype(int) - 1


def capacity(cfg, fpy, down, fpy0, down0):
    """Good output possible per week, in days of demand. Each failed unit is retested once."""
    return (DAYS_PER_WEEK * (1 + cfg["spare_capacity"])
            * (1 - down) / (1 - down0) * (2 - fpy0) / (2 - fpy))


def simulate(cfg, seed, sudden_rate=0.0):
    """Simulate all sites. The same seed gives the same random draws in every scenario."""
    N, M = cfg["n_sites"], cfg["n_months"]
    ends = month_ends(M)
    T = ends[-1] + 1
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence([20270105, seed]).spawn(8)]
    g_site, g_state, g_dem, g_fpy, g_down, g_sud, _, _ = streams

    weakness = g_site.normal(size=N)           # seen only through noisy customer records
    resp = g_site.uniform(size=N)              # hidden responsiveness, 0 to 1
    fpy0 = np.clip(cfg["fpy_stable"] + cfg["site_sd_fpy"] * g_site.normal(size=N), 0.5, 0.995)
    down0 = np.clip(cfg["downtime_stable"] + cfg["site_sd_downtime"] * g_site.normal(size=N), 0.005, 0.5)

    b = cfg["weakness_on_onset"]
    onset = cfg["onset_per_month"] * np.exp(b * weakness - b**2 / 2) / WEEKS_PER_MONTH
    dur = cfg["duration_months"] * WEEKS_PER_MONTH * (1 + cfg["recovery_effect"] * (1 - 2 * resp))
    u = g_state.uniform(size=(T, N))
    dem = DAYS_PER_WEEK * np.clip(1 + cfg["demand_cv"] * g_dem.normal(size=(T, N)), 0.5, 1.5)
    e_f, e_d = g_fpy.normal(size=(T, N)), g_down.normal(size=(T, N))
    u_s = g_sud.uniform(size=(T, N))

    drop = cfg["effect_scale"] * (cfg["fpy_stable"] - cfg["fpy_disrupted"])
    rise = cfg["effect_scale"] * (cfg["downtime_disrupted"] - cfg["downtime_stable"])

    active = np.zeros(N, bool)
    level = np.zeros(N)
    stock = np.full(N, cfg["stock_days"])
    out = {k: np.zeros((T, N)) for k in ("level", "stock", "short", "fpy", "down", "gap")}
    out["active"] = np.zeros((T, N), bool)
    for t in range(T):
        starts = ~active & (u[t] < onset)
        ends_now = active & (u[t] < 1 / np.maximum(dur, 1.0))
        active = (active | starts) & ~ends_now
        level = np.clip(level + np.where(active, 1 / cfg["ramp_weeks"], -1 / cfg["recovery_weeks"]), 0, 1)
        mf, md = fpy0 - drop * level, down0 + rise * level
        fpy = np.clip(mf + cfg["noise_fpy"] * e_f[t], 0.3, 1.0)
        down = np.clip(md + cfg["noise_downtime"] * e_d[t], 0.0, 0.9)
        cap = capacity(cfg, fpy, down, fpy0, down0)
        make = np.minimum(cap, np.maximum(dem[t] + cfg["stock_days"] - stock, 0))
        balance = stock + make - dem[t]
        stock = np.maximum(balance, 0)
        out["short"][t] = np.maximum(-balance, 0)
        out["stock"][t], out["level"][t], out["active"][t] = stock, level, active
        out["fpy"][t], out["down"][t] = fpy, down
        out["gap"][t] = DAYS_PER_WEEK - capacity(cfg, mf, md, fpy0, down0)

    # A stoppage starts in the first week with a shortage after stop_gap_weeks without one.
    sudden = u_s < sudden_rate / WEEKS_PER_MONTH
    stopped = (out["short"] > 1e-9) | sudden
    recent = np.zeros((T, N), bool)            # stopped in this or the last few weeks
    start = np.zeros((T, N), bool)
    since = np.full(N, 10**6)
    for t in range(T):
        start[t] = stopped[t] & (since >= cfg["stop_gap_weeks"])
        since = np.where(stopped[t], 0, since + 1)
        recent[t] = since < cfg["stop_gap_weeks"]
    out.update(stop=start, sudden_stop=start & sudden & (out["short"] <= 1e-9), ongoing=recent,
               stopped=stopped, demand=dem, weakness=weakness, resp=resp, ends=ends,
               fpy0=fpy0, down0=down0)
    return out


def calibrate_sudden_rate(cfg, seeds=range(9000, 9010)):
    """Monthly sudden stoppage rate per site that gives sudden_share under full disruption effects.

    It is set once from the base effect size and then held fixed, so scenarios that change the
    disruption effect do not also change the number of sudden stoppages.
    """
    ref = dict(cfg, effect_scale=1.0)
    gradual = np.mean([simulate(ref, s)["stop"].sum() for s in seeds]) / (cfg["n_sites"] * cfg["n_months"])
    f = cfg["sudden_share"]
    return gradual * f / (1 - f)
