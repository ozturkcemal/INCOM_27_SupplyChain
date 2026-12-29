# Technical details

Start with the [README](README.md) for the short version. This file holds the full design, all scenarios and the limits.

Simulation for the INCOM 2027 paper *Beyond supplier scorecards: towards an integrated framework for early supplier risk identification in the automotive industry* (Mert Yigit and Cemalettin Ozturk).

**What this is.** A synthetic-data study that runs the comparison proposed in Section 3.3 of the paper. All values are modelling assumptions, not company data, and are to be reviewed against practice before submission. The results show what follows from these assumptions. They do not show that the framework works at a real supplier.

## Main findings

1. **A site can meet its targets while a stoppage builds up.** In the base case, 88% of the gradual stoppages were preceded by a month-end review, at least 30 days earlier, at which the site met both customer targets.
2. **Operational and issue-handling records (set B, "production records" for short) help, if they arrive in time.** With a one-month reporting delay, adding them raises the share of stoppages flagged at least 30 days ahead from 13% to 39%. With no delay it reaches 68%. With a two-month delay there is no clear gain in the base case. The gain belongs to set B as a whole and cannot be assigned to yield or downtime alone.
3. **A behavioral score shows no clear additional benefit,** in any scenario tested. It is one combined measure and does not test the four behavioral dimensions separately.
4. **Behavior matters through timing.** If responsive suppliers also report sooner and leave fewer gaps, production records flag 66% of stoppages at the most responsive third of sites and 13% at the least responsive third.
5. **Most flags are still false alarms.** About 8 of 10 monthly reviews find a site that does not stop in the next three months.

## Question

Under what conditions do production records (B) and behavioral records (C) help engineers flag more customer line stoppages at least 30 days ahead than the scorecard alone (A), when only a fixed number of sites can be reviewed each month?

| Set | Records |
| --- | --- |
| A | Scorecard rating (40% defects, 40% delivery, 20% audit score), customer defects (current and six-month average), on-time delivery |
| B | A plus first-pass yield and downtime (level and change), open process changes, age of corrective actions, issue count, missing-record flag |
| C | B plus the share of issue responses in the last 12 months that met the agreed requirements, with unrated sites marked separately. It uses the full issue history, without the 10% missing records, and arrives with the same delay as B |

## Design choices

### How a stoppage develops

Stoppages are not written into the data. They emerge from capacity and stock, week by week (`src/model.py`):

1. An **internal disruption** starts at random. It is a problem inside the supplier's plant, such as a failing test fixture, that the customer has not yet felt.
2. First-pass yield falls and downtime rises, so each good unit needs more test hours.
3. When capacity falls below demand, the site ships from finished stock. The scorecard still looks normal.
4. When stock runs out, deliveries fail and the customer line stops. We assume no downstream stock or alternative supply.
5. Some stoppages are sudden, with no earlier sign in any record.

![One simulated site](figures/fig1_mechanism.png)

*Figure 1. One simulated site. On-time delivery stays above target while first-pass yield falls and stock runs down. The shaded period runs from the start of the internal disruption to the line stoppage.*

### Values used

| Parameter | Value | Reason |
| --- | --- | --- |
| Supplier sites | 200 | Portfolio large enough for a monthly selection problem |
| History | 60 months | Leaves 18 review months for testing after training |
| Reviews per month | 10 | 5% of sites, so review capacity is limited |
| First-pass yield, stable to disrupted | 97% to 85% | Clear loss that retesting can hide from the customer |
| Unplanned downtime, stable to disrupted | 5% to 12% | Failures also take equipment out of use |
| Spare test capacity when stable | 8% | Absorbs small problems, not a full disruption |
| Finished stock | 5 working days | Delays the effect on the customer |
| New internal disruptions per site per month | 1% | About one per site every eight years |
| Average length of a disruption | 6 months | Long enough to exhaust the stock |
| Reporting delay | 1 month | Records are available at the next monthly review |
| Missing records | 10% | The last available value is carried forward and flagged |
| Sudden stoppages | 30% of stoppages in the base case | Not every stoppage gives a warning |

### Modelling choices

- **Build-up.** A disruption builds up over 8 weeks and fades over 4. In the base case the line then stops a median of 14 weeks after the start.
- **Retesting.** Each failed unit is retested once and then passes.
- **The scorecard is informative.** Weaker suppliers have both more customer defects and more disruptions, so A is a fair comparator.
- **Other records.** Open process changes, issues and the age of corrective actions rise during a disruption.
- **Responsiveness.** Each site has a hidden level. Responsive sites close actions sooner, meet more response requirements and recover faster.
- **Two cases for reporting.** In the base case responsiveness does not affect reporting. In the second case the most responsive third reports one month sooner, the least responsive third one month later, and gaps shrink with responsiveness. The average delay and gap rate stay about the same.
- **Eligible sites.** A site can be flagged only if it met both customer targets that month (at most 50 defective parts per million, at least 95% on time) and has no ongoing stoppage.
- **Reviews do not change what happens next,** as in a retrospective study.

### Comparison

- **One method for every set.** The same regularized logistic regression is used for A, B and C, so differences come from the records and not from the method.
- **No look-ahead.** Records enter only once reported. All training outcomes are known before testing starts.
- **Main measure.** Share of stoppages flagged at least once, at least 30 days ahead, among stoppages with an eligible review in that window.
- **Reference points.** Random selection, and a ceiling that sees the hidden state.
- **Uncertainty.** 100 replications per scenario with the same random numbers for every set. Intervals are 95% intervals of the mean across replications.
- **Built-in checks.** B should gain nothing when disruptions leave no trace in the records, or when supplier records are swapped between sites.

## Results

Base case, share of stoppages flagged at least 30 days ahead:

| Random | A | B | C | Ceiling |
| --- | --- | --- | --- | --- |
| 9% | 13% | 39% | 39% | 73% |

### Speed of reporting decides whether production records help

![Reporting delay](figures/fig2_reporting_delay.png)

*Figure 2. Share of stoppages flagged at least 30 days ahead, by reporting delay and by how strongly a disruption affects yield and downtime. Bars are 95% intervals.*

| Disruption | Median weeks to stoppage | B, no delay | B, 1 month | B, 2 months | A |
| --- | --- | --- | --- | --- | --- |
| Slow (0.5x effect) | 46 | 47% | 47% | 46% | 9% |
| Base (1x effect) | 14 | 68% | 39% | 13% | 13% |
| Fast (1.5x effect) | 9 | 44% | 12% | 12% | 14% |

The usable warning time is the time to stoppage, minus the reporting delay, minus the 30 days needed to act. When little of it is left, B performs like the scorecard. Stronger disruptions are therefore harder to catch, not easier, because stock runs out sooner. For slow disruptions the delay hardly matters.

### Production records help in most scenarios, a behavioral score in none

![Gains by scenario](figures/fig3_gains.png)

*Figure 3. Extra stoppages flagged at least 30 days ahead when records are added. Left: production records. Right: behavioral score. Bars are 95% intervals.*

- **B minus A** is 27 percentage points in the base case (95% interval 24 to 29). It is 20 points when half of the stoppages are sudden, 24 with 5 reviews a month and 25 with 20.
- **C minus B** is 0.2 points in the base case (-0.4 to 0.9) and at most 0.6 points in size in every scenario.
- **Both checks behave as intended.** B gains nothing when disruptions leave no trace, and slightly loses when records are swapped.

### Behavior matters through when records arrive

![Responsiveness](figures/fig4_responsiveness.png)

*Figure 4. Share of stoppages flagged at least 30 days ahead with set B, for the least and most responsive thirds of sites. Bars are 95% intervals.*

| Case | B, least responsive third | B, most responsive third | C minus B, all sites |
| --- | --- | --- | --- |
| Responsive suppliers only recover faster | 42% | 38% | 0.2 points (-0.4 to 0.9) |
| They also report sooner and leave fewer gaps | 13% | 66% | 0.5 points (-0.3 to 1.3) |

When responsive suppliers report sooner, their problems become visible in time. The score itself still shows no clear additional benefit, because the benefit has already arrived with the earlier production records. Letting the model combine the score with the production signals (`C_combined`) does not change this: the difference from B stays within one point in every scenario, with no consistent sign.

The size of the gap in Figure 4 follows from the assumed difference of up to two months in reporting. The result is what such a difference would cost, not evidence that it exists.

## What this supports in the paper

| Section | Claim | What the simulation says |
| --- | --- | --- |
| 1.1 | A supplier can meet customer targets while its operations come under pressure | **Supports.** The mechanism produces this pattern, and it precedes 88% of gradual stoppages |
| 1.2 | The test of a record is whether it changes which sites get attention in time | **Supports.** Production records do, when they arrive in time |
| 2.1 | Keep the rating and add a parallel review | **Supports.** The rating alone finds 13% of stoppages early |
| 2.2 | Use only what was known at the review date | **Strongly supports.** One or two months of delay decide the result |
| 2.3 | Observe how a supplier handles an issue | **Qualifies.** Behavior helps if it brings records sooner. A score added to the model does not help |
| 3.3 | Compare A, B and C with the same number of reviews | **Demonstrates.** The design works and separates the value of each type of record |
| 4.1 | Share weekly production data under an agreement | **Supports.** Removing the delay raises early flagging from 39% to 68% |
| 4.2 | An assistant improves the review | **Not tested** |

**Implication for the framework.** Use transparency and responsiveness as conditions in the data-sharing agreement, such as reporting deadlines, rather than as one more score. Agree on reporting speed before asking for more data.

## Limits

- The data are synthetic. Percentages depend on the values above and must not be read as forecasts for real suppliers.
- The four behavioral criteria in Table 2 of the paper are represented by one combined score.
- Behavior could help in ways that are not modelled, for example by preventing disruptions or through direct early warnings.
- About 83% of flags in set B are not followed by a stoppage within three months. A flag is a reason to look, not a prediction of failure.
- Random selection is a reference point, not a strict minimum: a model that flags the same sites every month covers fewer sites.

The next step is the retrospective study with real records described in Section 3.3.

## Reproduce

```
pip install -r requirements.txt
python tests/test_model.py
python run.py --reps 100 --out results/scenarios
python run.py --reps 100 --out results/grid --grid
python figures.py
```

Seeds are fixed, so the same settings give the same results. The two runs take a few minutes on a laptop.

| Path | Content |
| --- | --- |
| `config/base.json` | All values. Edit here to change an assumption |
| `src/model.py` | Weekly site model |
| `src/records.py` | What reviewers can see, and when |
| `src/evaluate.py` | Model fitting, selection and measures |
| `src/experiments.py` | Scenarios |
| `tests/test_model.py` | Nine checks, including no use of future information |
| `results/` | One row per replication, and summaries |
