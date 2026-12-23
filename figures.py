"""Draw the README figures from the saved results. Run: python figures.py"""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src import model, records  # noqa: E402

GREY, BLUE, ORANGE = "#6B6B6B", "#0072B2", "#B35900"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def load(name):
    with open(ROOT / "results" / name / "replications.csv") as f:
        return list(csv.DictReader(f))


def values(rows, level, which, column="caught", scenario=None):
    v = [float(r[column]) for r in rows if r["level"] == level and r["set"] == which
         and (scenario is None or r["scenario"] == scenario)]
    return 100 * np.array(v)


def summary(v):
    v = v[~np.isnan(v)]
    return v.mean(), 1.96 * v.std(ddof=1) / np.sqrt(len(v))


def example_site():
    """First simulated site that stops after 13 to 15 weeks and met both targets at every earlier month end."""
    cfg = model.load_config()
    for seed in range(1, 20):
        s = model.simulate(cfg, seed)
        rec = records.observe(cfg, s, seed)
        for t, j in zip(*np.nonzero(s["stop"])):
            k = t
            while k > 0 and s["active"][k - 1, j]:
                k -= 1
            before = (s["ends"] < t) & (s["ends"] >= k - 9)
            if 13 <= t - k <= 15 and k > 20 and not s["stop"][k:t, j].any() and rec["eligible"][before, j].all():
                return s, rec, k, t, j
    raise RuntimeError("no example found")


def fig_mechanism():
    s, rec, k, t, j = example_site()
    wk = np.arange(k - 8, t + 3)
    x = wk - k
    fig, ax = plt.subplots(3, 1, figsize=(6, 5.2), sharex=True, layout="constrained")
    m = np.nonzero((s["ends"] >= wk[0]) & (s["ends"] <= wk[-1]))[0]
    ax[0].plot(s["ends"][m] - k, 100 * rec["otd"][m, j], "o-", color=GREY)
    ax[0].axhline(95, color=GREY, ls=":", lw=1)
    ax[0].text(x[0], 95.4, "target", color=GREY, fontsize=8)
    ax[0].set(ylabel="On-time\ndelivery (%)", title="Scorecard, by month")
    ax[1].plot(x, 100 * s["fpy"][wk, j], "s-", color=BLUE, ms=3)
    ax[1].set(ylabel="First-pass\nyield (%)", title="Production record, by week")
    ax[2].plot(x, s["stock"][wk, j], "^-", color=ORANGE, ms=3)
    ax[2].set(ylabel="Finished stock\n(days)", title="Hidden from the customer, by week", ylim=(-0.3, 5.6),
              xlabel="Weeks since the internal disruption started")
    for a in ax:
        a.axvspan(0, t - k, color="#F2F2F2", zorder=0)
        a.axvline(t - k, color="black", lw=1)
        a.margins(y=0.15)
    ax[2].text(t - k - 0.3, 4.9, "line stops", ha="right", fontsize=8)
    return fig


def fig_early_warning():
    rows = load("grid")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), sharey=True, layout="constrained")
    panels = [("effect 0.5", "Slow (0.5x effect)"), ("effect 1.0", "Base (1x effect)"), ("effect 1.5", "Fast (1.5x effect)")]
    for ax, (key, name) in zip(axes, panels):
        for k, c, mk, ls, lab in (("A", GREY, "o", "--", "A: scorecard only"), ("B", BLUE, "s", "-", "B: A + production records")):
            ms = [summary(values(rows, f"delay {d}", k, scenario=key)) for d in (0, 1, 2)]
            ax.errorbar((0, 1, 2), [a for a, _ in ms], [h for _, h in ms], color=c, marker=mk, ls=ls, capsize=3, label=lab)
        ax.set(xticks=(0, 1, 2), xlim=(-0.25, 2.25), ylim=(0, 85), title=name)
        ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    axes[0].set_ylabel("Stoppages flagged at least\n30 days ahead (%)")
    axes[1].set_xlabel("Reporting delay (months)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    return fig


ORDER = [("base", "Base case"), ("weak (0.5x)", "Disruption effect: weak"), ("strong (1.5x)", "Disruption effect: strong"),
         ("0 months", "Reporting delay: none"), ("2 months", "Reporting delay: 2 months"),
         ("10%", "Sudden stoppages: 10%"), ("50%", "Sudden stoppages: 50%"),
         ("5", "Reviews per month: 5"), ("20", "Reviews per month: 20"),
         ("strong", "Responsive sites recover much faster"), ("also sooner, fewer gaps", "Responsive sites also report sooner"),
         ("none", "Check: no trace in the records"), ("B and C records swapped between sites", "Check: records swapped")]


def fig_gains():
    rows = load("scenarios")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.4), sharey=True, layout="constrained")
    y = np.arange(len(ORDER))[::-1]
    for ax, hi, lo, c, mk, title in ((axes[0], "B", "A", BLUE, "s", "Production records (B minus A)"),
                                     (axes[1], "C", "B", ORANGE, "D", "Behavioral records (C minus B)")):
        for yi, (level, _) in zip(y, ORDER):
            sc = "Effect of internal disruption" if level == "none" else None
            m, h = summary(values(rows, level, hi, scenario=sc) - values(rows, level, lo, scenario=sc))
            ax.errorbar(m, yi, xerr=h, color=c, marker=mk, ms=4, capsize=2)
        ax.axvline(0, color="black", lw=0.8)
        ax.set(title=title, xlim=(-8, 62), yticks=y, yticklabels=[n for _, n in ORDER])
        ax.grid(axis="x", color="#E5E5E5", lw=0.6)
    fig.supxlabel("Extra stoppages flagged at least 30 days ahead (percentage points)", fontsize=9)
    return fig


def fig_responsiveness():
    rows = load("scenarios")
    fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
    cases = [("base", "Responsive suppliers\nonly recover faster"), ("also sooner, fewer gaps", "They also report sooner\nand leave fewer gaps")]
    for col, dx, c, mk, lab in (("caught_low_resp", -0.1, GREY, "o", "Least responsive third"),
                                ("caught_high_resp", 0.1, BLUE, "s", "Most responsive third")):
        ms = [summary(values(rows, lv, "B", col)) for lv, _ in cases]
        ax.errorbar(np.arange(2) + dx, [a for a, _ in ms], [h for _, h in ms], color=c, marker=mk, ls="", capsize=3, label=lab)
        for i, (a, _) in enumerate(ms):
            ax.annotate(f"{a:.0f}%", (i + dx, a), xytext=(9 if dx > 0 else -9, 0), textcoords="offset points",
                        ha="left" if dx > 0 else "right", va="center", fontsize=8)
    ax.set(xticks=(0, 1), xticklabels=[n for _, n in cases], xlim=(-0.5, 1.5), ylim=(0, 100),
           ylabel="Stoppages flagged at least\n30 days ahead with B (%)")
    ax.set_yticks((0, 20, 40, 60, 80))
    ax.grid(axis="y", color="#E5E5E5", lw=0.6)
    ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=8)
    return fig


def fig_summary():
    """The headline result: what each type of information catches in time."""
    rows = load("scenarios")
    bars = [("Scorecard only", "base", "A", GREY), ("+ production records, 2 months late", "2 months", "B", BLUE),
            ("+ production records, 1 month late", "base", "B", BLUE), ("+ production records, no delay", "0 months", "B", BLUE),
            ("+ production records, 1 month late,\nand a behavior score", "base", "C", ORANGE)]
    fig, ax = plt.subplots(figsize=(6.5, 2.9), layout="constrained")
    for y, (name, level, which, color) in zip(range(len(bars))[::-1], bars):
        m, h = summary(values(rows, level, which))
        ax.barh(y, m, xerr=h, color=color, height=0.62, error_kw={"ecolor": "black", "capsize": 2, "lw": 0.8})
        ax.text(m + h + 1.5, y, f"{m:.0f}%", va="center", fontsize=10)
    ax.set(yticks=range(len(bars)), yticklabels=[b[0] for b in bars][::-1], xlim=(0, 80),
           xlabel="Line stoppages spotted at least 30 days ahead (%)")
    ax.tick_params(axis="y", length=0)
    return fig


FIGURES = {"fig0_summary": fig_summary, "fig1_mechanism": fig_mechanism, "fig2_reporting_delay": fig_early_warning,
           "fig3_gains": fig_gains, "fig4_responsiveness": fig_responsiveness}

if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    for name, make in FIGURES.items():
        fig = make()
        fig.savefig(ROOT / "figures" / f"{name}.png", dpi=200)
        plt.close(fig)
        print("saved", name)
