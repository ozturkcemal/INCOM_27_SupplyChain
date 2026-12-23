"""What reviewers can see at each month end. Nothing here uses later weeks."""
import numpy as np

SETS = {
    "A": ["rating", "log_ppm", "otd", "log_ppm_avg6"],
    "B": ["fpy", "fpy_change", "down", "down_change", "changes_open", "action_age", "issues", "missing"],
    "C": ["met_share", "unrated"],
}
COLUMNS = {"A": SETS["A"], "B": SETS["A"] + SETS["B"], "C": SETS["A"] + SETS["B"] + SETS["C"]}
# Robustness check: let the weight of the production signals depend on the behavioral score
COLUMNS["C_combined"] = COLUMNS["C"] + ["met_x_fpy", "met_x_down"]


def _monthly(x, ends):
    first = np.r_[0, ends[:-1] + 1]
    return np.stack([x[a:b + 1].mean(0) for a, b in zip(first, ends)])


def _trailing(x, k, fn=np.mean):
    return np.stack([fn(x[max(0, m - k + 1):m + 1], axis=0) for m in range(len(x))])


def _shift(x, delay):
    """Value known at month m when each site's reports arrive delay months late."""
    m = np.maximum(np.arange(len(x))[:, None] - delay[None, :], 0)
    return np.take_along_axis(x, m, axis=0)


def observe(cfg, sim, seed, shuffle=False):
    """Monthly records (month, site). shuffle=True swaps B and C records between sites (placebo)."""
    g_a, g_b, g_c, g_m, g_p = [np.random.default_rng(s) for s in
                               np.random.SeedSequence([20270106, seed]).spawn(5)]
    ends, d = sim["ends"], cfg["delay_months"]
    M, N = cfg["n_months"], cfg["n_sites"]
    level = _monthly(sim["level"], ends)
    w = sim["weakness"]

    # A: customer-side records, no reporting delay
    ppm = cfg["ppm_median"] * np.exp(cfg["weakness_on_defects"] * w + cfg["ppm_noise"] * g_a.normal(size=(M, N)))
    short = _monthly(sim["short"] / sim["demand"], ends)
    otd = np.clip(1 - g_a.exponential(cfg["otd_noise_late"], size=(M, N)) - short, 0, 1)
    audit = 80 - 5 * w + 5 * g_a.normal(size=N)
    rating = (0.4 * np.clip(100 - ppm, 0, 100) + 0.4 * 100 * otd + 0.2 * audit)
    f = {"rating": rating, "log_ppm": np.log(ppm), "otd": otd, "log_ppm_avg6": _trailing(np.log(ppm), 6)}

    # B: supplier-side records, with noise, gaps and delay
    fpy, down = _monthly(sim["fpy"], ends), _monthly(sim["down"], ends)
    # reporting_effect > 0: the least responsive third reports one month later, the most responsive
    # third one month sooner, and gaps shrink with responsiveness. Averages over sites stay the same.
    r = cfg["reporting_effect"]
    late = np.where(sim["resp"] < 1 / 3, 1, np.where(sim["resp"] > 2 / 3, -1, 0)) if r > 0 else np.zeros(N, int)
    site_delay = np.maximum(d + late, 0)
    seen = g_m.uniform(size=(M, N)) >= cfg["missing_share"] * (1 + r * (1 - 2 * sim["resp"]))
    seen[0] = True
    last = np.maximum.accumulate(np.where(seen, np.arange(M)[:, None], 0), axis=0)
    take = lambda x: np.take_along_axis(x, last, axis=0)
    changes = g_b.poisson(cfg["changes_base"] + cfg["changes_disrupted"] * level)
    slow = 1.5 - sim["resp"]
    age = g_b.gamma(4, (cfg["action_age_base"] + cfg["action_age_disrupted"] * level) * slow / 4)
    issues = g_b.poisson(cfg["issues_base"] + cfg["issues_disrupted"] * level)
    fpy_s, down_s = take(fpy), take(down)
    b = {"fpy": fpy_s, "fpy_change": fpy_s - _trailing(fpy_s, 6),
         "down": down_s, "down_change": down_s - _trailing(down_s, 6),
         "changes_open": take(changes).astype(float), "action_age": take(age),
         "issues": _trailing(take(issues).astype(float), 3), "missing": (~seen).astype(float)}

    # C: share of issue responses in the last 12 months that met the agreed requirements
    met = g_c.binomial(issues, cfg["response_floor"] + cfg["response_slope"] * sim["resp"])
    n12, k12 = _trailing(issues, 12, np.sum), _trailing(met, 12, np.sum)
    rated = n12 > 0
    c = {"met_share": np.where(rated, k12 / np.maximum(n12, 1), 0.6), "unrated": (~rated).astype(float)}

    perm = g_p.permutation(N) if shuffle else np.arange(N)
    f.update({k: _shift(v, site_delay)[:, perm] for k, v in {**b, **c}.items()})

    f["met_x_fpy"] = (f["met_share"] - 0.6) * f["fpy_change"]
    f["met_x_down"] = (f["met_share"] - 0.6) * f["down_change"]

    # Eligible: both customer targets met this month and no ongoing stoppage
    f["eligible"] = (ppm <= cfg["ppm_target"]) & (otd >= cfg["otd_target"]) & ~sim["ongoing"][ends]
    return f


def hidden(cfg, sim):
    """Hidden state at month end, used only for the ceiling."""
    e = sim["ends"]
    return {"h_active": sim["active"][e].astype(float), "h_level": sim["level"][e],
            "h_stock": sim["stock"][e], "h_gap": sim["gap"][e], "h_resp": np.repeat(sim["resp"][None], len(e), 0),
            "h_weak": np.repeat(sim["weakness"][None], len(e), 0)}
