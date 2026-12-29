# Can we spot a supplier problem before the line stops?

Simulation for the INCOM 2027 paper *Beyond supplier scorecards: towards an integrated framework for early supplier risk identification in the automotive industry* (Mert Yigit and Cemalettin Ozturk).

## The problem

A supplier can meet its quality and delivery targets while a problem grows inside its plant. More parts fail the first test, so it retests more, runs short of test capacity and ships from stock. The customer sees nothing until the stock runs out and the line stops.

![A supplier problem over time](figures/fig1_mechanism.png)

*One simulated supplier. Delivery looks fine (top) while first-pass yield falls (middle) and stock runs out (bottom).*

## The question

A customer has 200 supplier sites and can review only 10 a month. **Which information helps its engineers pick the right sites at least 30 days before the line stops?** We compare:

1. the **scorecard** only (defects, delivery and a rating that includes an audit score)
2. the scorecard plus **operational and issue-handling records** (first-pass yield, downtime, process changes, issues, age of open actions), called "production records" in the figures
3. both of these plus a **behavior score** (one combined measure of how well the supplier responds to issues)

## What we found

![Main result](figures/fig0_summary.png)

1. **The scorecard alone spots few problems in time:** 13%.
2. **Operational and issue-handling records triple that to 39%, but only if they arrive quickly.** With no delay they reach 68%. Two months late, they show no clear gain in this base case.
3. **The behavior score shows no clear additional benefit, but reporting speed does matter.** When responsive suppliers report sooner with fewer missing records, and others later with more, we spot 66% of stoppages at the most responsive suppliers and only 13% at the least responsive.

## What it means for the paper

- It supports the main argument: meeting targets does not mean there is no risk, and operational and issue-handling records can show it earlier.
- It adds a practical message: **agree on how fast suppliers share data before asking for more data.**
- It changes one point: put supplier behavior into the agreement, for example as a reporting deadline, rather than into another score.

## Please keep in mind

- The data are simulated. The percentages follow from our assumptions, not from company data.
- About 8 of 10 reviewed sites do not stop within three months. A flag is a reason to look, not a prediction.
- The behavior result assumes that responsive suppliers report up to two months sooner than unresponsive ones. This still has to be checked in practice.
- The behavior score is one combined measure. It does not test transparency, responsiveness, ownership and accountability separately.
- A line stoppage means that the supplier cannot meet weekly demand. We assume no downstream stock or alternative supply.
- The views, assumptions and conclusions are those of the authors and do not represent the official positions of their employers.

## Main assumptions

| Assumption | Value |
| --- | --- |
| First-pass yield at the final functional test (first attempts), normal and with a problem | 97% and 85% |
| Equipment downtime, normal and with a problem | 5% and 12% |
| Spare test capacity | 8% |
| Finished stock | 5 working days |
| Time from the start of a problem to a line stoppage | about 14 weeks (a result of the values above) |
| Stoppages that come without any warning | 30% |

All values are in `config/base.json`. The full design, all scenarios and the link to each section of the paper are in [DETAILS.md](DETAILS.md).

## Run it

```
pip install -r requirements.txt
python tests/test_model.py
python run.py --reps 100 --out results/scenarios
python run.py --reps 100 --out results/grid --grid
python figures.py
```
