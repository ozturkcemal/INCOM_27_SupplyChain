"""Run the scenarios. Examples:
python run.py --reps 100 --out results/scenarios
python run.py --reps 100 --out results/grid --grid
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import experiments  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=100)
    p.add_argument("--out", default="results/scenarios")
    p.add_argument("--config", default=None)
    p.add_argument("--grid", action="store_true", help="run disruption effect by reporting delay instead")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = experiments.run(a.reps, a.config, experiments.GRID if a.grid else experiments.SCENARIOS)
    with open(out / "replications.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, rows[0])
        wr.writeheader()
        wr.writerows(rows)
    by = {}
    for r in rows:
        by.setdefault((r["scenario"], r["level"]), {}).setdefault(r["set"], []).append(r)
    fields = ["scenario", "level", "stops_per_run", "sudden_share", "no_review_share",
              "random", "A", "B", "C", "ceiling",
              "B_minus_A", "B_minus_A_low", "B_minus_A_high", "C_minus_B", "C_minus_B_low", "C_minus_B_high",
              "on_target_before_gradual_stop", "B_low_resp", "B_high_resp", "C_low_resp", "C_high_resp",
              "Ccomb_minus_B", "Ccomb_minus_B_low", "Ccomb_minus_B_high",
              "false_A", "false_B", "false_C", "precision_A", "precision_B", "precision_C"]
    with open(out / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fields)
        wr.writeheader()
        for (g, l), s in by.items():
            col = lambda k, v: experiments.np.array([r[v] for r in s[k]], float)
            row = {"scenario": g, "level": l, "stops_per_run": col("A", "stops").mean(),
                   "sudden_share": col("A", "sudden_stops").sum() / max(col("A", "all_stops").sum(), 1),
                   "no_review_share": col("A", "no_review").sum() / max((col("A", "no_review") + col("A", "stops")).sum(), 1)}
            for k in ("random", "A", "B", "C", "ceiling"):
                row[k] = experiments.np.nanmean(col(k, "caught"))
            for hi, lo in (("B", "A"), ("C", "B")):
                m, a_, b_ = experiments.interval(col(hi, "caught") - col(lo, "caught"))
                row.update({f"{hi}_minus_{lo}": m, f"{hi}_minus_{lo}_low": a_, f"{hi}_minus_{lo}_high": b_})
            m, a_, b_ = experiments.interval(col("C_combined", "caught") - col("B", "caught"))
            row.update({"Ccomb_minus_B": m, "Ccomb_minus_B_low": a_, "Ccomb_minus_B_high": b_})
            row["on_target_before_gradual_stop"] = col("A", "gradual_on_target").sum() / max(col("A", "gradual").sum(), 1)
            for k in "BC":
                for t in ("low", "high"):
                    row[f"{k}_{t}_resp"] = experiments.np.nanmean(col(k, f"caught_{t}_resp"))
            for k in "ABC":
                row[f"false_{k}"], row[f"precision_{k}"] = col(k, "false_per_month").mean(), col(k, "precision").mean()
            wr.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
    print(f"Finished. Results saved in {out}")


if __name__ == "__main__":
    main()
