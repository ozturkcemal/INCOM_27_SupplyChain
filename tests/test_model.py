"""Checks that the model does what the design says. Run: python tests/test_model.py"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import evaluate, model, records  # noqa: E402

QUIET = dict(site_sd_fpy=0, site_sd_downtime=0, noise_fpy=0, noise_downtime=0, demand_cv=0)


def test_early_warning_window():
    """With no noise, a fully disrupted site must run out of stock when the arithmetic says it does."""
    cfg = model.load_config(**QUIET, onset_per_month=50.0, duration_months=1e6, ramp_weeks=1,
                            weakness_on_onset=0, recovery_effect=0, n_sites=5, n_months=12)
    s = model.simulate(cfg, 1)
    cap = 5 * 1.08 * (0.88 / 0.95) * (1.03 / 1.15)
    expected = int(np.floor(5 / (5 - cap))) + 1       # first week in which demand cannot be met
    started = s["active"].argmax(0)
    assert (s["stop"].argmax(0) - started + 1 == expected).all()
    assert expected == 10


def test_no_disruption_no_stoppage():
    s = model.simulate(model.load_config(onset_per_month=0.0), 1)
    assert s["stop"].sum() == 0


def test_same_seed_same_history():
    cfg = model.load_config()
    a, b = model.simulate(cfg, 3, 0.002), model.simulate(cfg, 3, 0.002)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_stock_balance():
    s = model.simulate(model.load_config(), 2)
    assert (s["stock"] >= 0).all() and (s["stock"] <= 5 + 1e-9).all()
    assert not ((s["short"] > 0) & (s["stock"] > 0)).any()


def test_records_do_not_use_the_future():
    """Changing what happens after month 30 must not change the records seen up to month 30."""
    cfg = model.load_config()
    s = model.simulate(cfg, 4, 0.002)
    changed = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s.items()}
    cut = s["ends"][30] + 1
    for k in ("fpy", "down", "level", "short"):
        changed[k][cut:] = changed[k][cut:][::-1] * 0.5
    changed["ongoing"][cut:] = ~changed["ongoing"][cut:]
    a, b = records.observe(cfg, s, 4), records.observe(cfg, changed, 4)
    for k in ("fpy", "fpy_change", "down", "down_change", "otd", "eligible"):
        assert np.array_equal(a[k][:31], b[k][:31]), k


def test_delay_shifts_supplier_records_only():
    s = model.simulate(model.load_config(), 5)
    now = records.observe(model.load_config(delay_months=0), s, 5)
    late = records.observe(model.load_config(delay_months=2), s, 5)
    assert np.array_equal(late["fpy"][2:], now["fpy"][:-2])
    assert np.array_equal(late["log_ppm"], now["log_ppm"])


def test_reporting_behavior_changes_timing_not_the_average():
    """Responsive sites report sooner in this case, but the average delay stays about one month."""
    base = model.load_config(missing_share=0.0)
    s = model.simulate(base, 6)
    same = records.observe(base, s, 6)
    diff = records.observe(model.load_config(missing_share=0.0, reporting_effect=1.0), s, 6)
    now = records.observe(model.load_config(missing_share=0.0, delay_months=0), s, 6)
    hi, mid, lo = s["resp"] > 2 / 3, (s["resp"] >= 1 / 3) & (s["resp"] <= 2 / 3), s["resp"] < 1 / 3
    assert np.array_equal(diff["fpy"][:, hi], now["fpy"][:, hi])
    assert np.array_equal(diff["fpy"][:, mid], same["fpy"][:, mid])
    assert np.array_equal(diff["fpy"][2:, lo], now["fpy"][:-2, lo])


def test_training_outcomes_end_before_testing():
    M = model.load_config()["n_months"]
    first_test = M - evaluate.HORIZON - evaluate.TEST_MONTHS
    last_train = first_test - evaluate.HORIZON - 1
    assert last_train + evaluate.HORIZON < first_test


def test_logistic_regression_reaches_the_optimum():
    """The gradient of the stated objective must vanish at the solution (checked by finite differences)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4)) * [1, 10, 0.01, 1]
    y = rng.uniform(size=500) < 1 / (1 + np.exp(2 - X[:, 0] - 0.1 * X[:, 1]))
    prob = evaluate.fit_logistic(X, y, 0.1)
    Z = (X - X.mean(0)) / X.std(0)
    logit = np.log(prob(X) / (1 - prob(X)))
    w = np.linalg.lstsq(np.column_stack([np.ones(500), Z]), logit, rcond=None)[0]
    loss = lambda w: 0.5 * np.sum(w[1:]**2) + 0.1 * np.sum(np.logaddexp(0, w[0] + Z @ w[1:]) - y * (w[0] + Z @ w[1:]))
    grad = [(loss(w + h) - loss(w - h)) / 2e-5 for h in 1e-5 * np.eye(5)]
    assert np.abs(grad).max() < 1e-4


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed", name)
