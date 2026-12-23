"""Scenarios from the design document, and paired summaries across replications."""
import time
import numpy as np
from . import model, evaluate

SCENARIOS = [
    ("base", "base", {}),
    ("Effect of internal disruption", "none", {"effect_scale": 0.0}),
    ("Effect of internal disruption", "weak (0.5x)", {"effect_scale": 0.5}),
    ("Effect of internal disruption", "strong (1.5x)", {"effect_scale": 1.5}),
    ("Reporting delay", "0 months", {"delay_months": 0}),
    ("Reporting delay", "2 months", {"delay_months": 2}),
    ("Responsiveness and recovery", "none", {"recovery_effect": 0.0}),
    ("Responsiveness and recovery", "strong", {"recovery_effect": 0.8}),
    ("Responsiveness and reporting", "also sooner, fewer gaps", {"reporting_effect": 1.0}),
    ("Responsiveness and reporting", "sooner only, same recovery", {"reporting_effect": 1.0, "recovery_effect": 0.0}),
    ("Share of sudden stoppages", "10%", {"sudden_share": 0.1}),
    ("Share of sudden stoppages", "50%", {"sudden_share": 0.5}),
    ("Reviews per month", "5", {"reviews_per_month": 5}),
    ("Reviews per month", "20", {"reviews_per_month": 20}),
    ("Placebo", "B and C records swapped between sites", {}),
]


# Speed of the disruption against speed of reporting
GRID = [(f"effect {e}", f"delay {d}", {"effect_scale": e, "delay_months": d})
        for e in (0.5, 1.0, 1.5) for d in (0, 1, 2)]


def run(reps, config=None, scenarios=SCENARIOS):
    rows = []
    start = time.time()
    print(f"Running {len(scenarios)} scenarios with {reps} replications each.", flush=True)
    for i, (group, level, change) in enumerate(scenarios, 1):
        cfg = model.load_config(config, **change)
        rate = model.calibrate_sudden_rate(cfg)
        for seed in range(1, reps + 1):
            for r in evaluate.run_once(cfg, seed, rate, shuffle=group == "Placebo"):
                rows.append({"scenario": group, "level": level, **r})
        print(f"  scenario {i} of {len(scenarios)} done ({time.time() - start:.0f} s): {group}, {level}", flush=True)
    return rows


def interval(x):
    """Mean and 95% interval across replications (normal approximation, for 100 replications)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h
