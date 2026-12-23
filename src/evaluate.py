"""Fit the same model to A, B and C, select the same number of sites, and score."""
import numpy as np
from . import model, records

HORIZON = 3        # months in the forecast window
MIN_LEAD = 30      # days between review and stoppage
FIRST = 6          # first month used for training
TEST_MONTHS = 18   # last review months with a complete outcome window
PENALTIES = (0.01, 0.1, 1.0)


def outcomes(sim):
    """1 if a new stoppage starts in the three months after each month end."""
    e, S = sim["ends"], sim["stop"]
    y = np.zeros((len(e), S.shape[1]), bool)
    for m in range(len(e) - HORIZON):
        y[m] = S[e[m] + 1:e[m + HORIZON] + 1].any(0)
    return y


def fit_logistic(X, y, C, steps=100, tol=1e-9):
    """L2-regularized logistic regression on standardized records, by Newton's method.

    Minimizes 0.5*|w|^2 + C*sum(log loss); the intercept is not penalized. This is the
    objective scikit-learn uses, so results can be compared with it directly.
    Returns a function that maps records to probabilities.
    """
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    pen = np.r_[0.0, np.ones(X.shape[1])]
    y = y.astype(float)
    w = np.zeros(Z.shape[1])
    w[0] = np.log(y.mean() / (1 - y.mean()))
    loss = lambda w: 0.5 * np.sum(pen * w**2) + C * np.sum(np.logaddexp(0, Z @ w) - y * (Z @ w))
    now = loss(w)
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w)))
        grad = pen * w + C * Z.T @ (p - y)
        hess = np.diag(pen) + C * (Z * (p * (1 - p))[:, None]).T @ Z
        step, size = np.linalg.solve(hess, grad), 1.0
        while loss(w - size * step) > now and size > 1e-6:
            size /= 2
        w = w - size * step
        prev, now = now, loss(w)
        if abs(prev - now) <= tol * (1 + abs(now)):
            break
    return lambda F: 1 / (1 + np.exp(-(w[0] + (F - mu) / sd @ w[1:])))


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -np.mean(np.where(y, np.log(p), np.log(1 - p)))


def scores(F, y, ok, M):
    """Train on early months, choose the penalty on later training months, score the test months."""
    test = np.arange(M - HORIZON - TEST_MONTHS, M - HORIZON)
    train = np.arange(FIRST, test[0] - HORIZON)          # outcomes known before testing starts
    val = train[-8:]
    fit = train[train < val[0] - HORIZON]
    pick = lambda ms: (F[ms][ok[ms]], y[ms][ok[ms]])
    Xf, yf = pick(fit)
    Xv, yv = pick(val)
    C = PENALTIES[1]
    if yf.any() and yv.any():
        C = min(PENALTIES, key=lambda c: _logloss(yv, fit_logistic(Xf, yf, c)(Xv)))
    X, t = pick(train)
    if not t.any():
        return test, np.zeros((len(test), F.shape[1]))
    prob = fit_logistic(X, t, C)
    return test, np.stack([prob(F[m]) for m in test])


def select(s, ok, k, rng):
    """Flag the k highest-scoring eligible sites each month; ties are broken at random."""
    flag = np.zeros(s.shape, bool)
    for i in range(len(s)):
        order = np.lexsort((rng.uniform(size=s.shape[1]), -np.where(ok[i], s[i], -np.inf)))
        chosen = order[:k]
        flag[i, chosen[ok[i, chosen]]] = True
    return flag


def measure(sim, flag, test, ok, y):
    """Primary measure and review burden."""
    e = sim["ends"]
    caught = total = none = gradual = gradual_ok = 0
    thirds = {"low": [], "high": []}
    lo, hi = e[test[0]] + 1, e[test[-1] + HORIZON]
    for t, j in zip(*np.nonzero(sim["stop"][lo:hi + 1])):
        t += lo
        rows = [i for i, m in enumerate(test) if ok[m, j] and t <= e[m + HORIZON]
                and 7 * (t - e[m] - 1) >= MIN_LEAD]
        if not sim["sudden_stop"][t, j]:
            gradual += 1
            gradual_ok += bool(rows)
        if not rows:
            none += 1
            continue
        total += 1
        found = flag[rows, j].any()
        caught += found
        r = sim["resp"][j]
        if r < 1 / 3 or r > 2 / 3:
            thirds["low" if r < 1 / 3 else "high"].append(found)
    hit = flag & y[test]
    n = flag.sum()
    return {"caught": caught / total if total else np.nan, "stops": total, "no_review": none,
            "gradual": gradual, "gradual_on_target": gradual_ok,
            "caught_low_resp": np.mean(thirds["low"]) if thirds["low"] else np.nan,
            "caught_high_resp": np.mean(thirds["high"]) if thirds["high"] else np.nan,
            "false_per_month": (n - hit.sum()) / len(test), "precision": hit.sum() / max(n, 1)}


def run_once(cfg, seed, sudden_rate, shuffle=False):
    """One replication: every information set on the same simulated history."""
    sim = model.simulate(cfg, seed, sudden_rate)
    rec = records.observe(cfg, sim, seed, shuffle)
    y, ok, M = outcomes(sim), rec["eligible"], cfg["n_months"]
    hid = records.hidden(cfg, sim)
    designs = {k: np.stack([rec[c] for c in cols], -1) for k, cols in records.COLUMNS.items()}
    designs["ceiling"] = np.stack(list(hid.values()), -1)
    rows = []
    for name, F in designs.items():
        test, s = scores(F, y, ok, M)
        flag = select(s, ok[test], cfg["reviews_per_month"], np.random.default_rng([seed, 1]))
        rows.append({"set": name, **measure(sim, flag, test, ok, y)})
    rng = np.random.default_rng([seed, 2])
    flag = select(np.zeros((len(test), cfg["n_sites"])), ok[test], cfg["reviews_per_month"], rng)
    rows.append({"set": "random", **measure(sim, flag, test, ok, y)})
    extra = {"seed": seed, "eligible_share": ok[test].mean(), "all_stops": int(sim["stop"].sum()),
             "sudden_stops": int(sim["sudden_stop"].sum())}
    return [{**r, **extra} for r in rows]
