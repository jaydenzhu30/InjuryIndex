# Modelling decisions

A running log of every judgment call in the project and why it was made.
Useful for the README, for interviews, and for the website's "How it works" page.

## Data cleaning (Stage 1)

- **Join on `personId`, never on names.** 6,272 player IDs share only 5,977 full names,
  so about 300 players share a name with someone else.
- **Game types kept:** Regular Season, Playoffs, Play-in Tournament, NBA Cup.
  - Dropped All-Star games (exhibitions, not played at normal intensity).
  - Dropped preseason (limited minutes for starters, patchy injury reporting).
    The "Pre Season" spelling was also broken rows (no date or team) and caused all
    215 duplicate player-games.
- **Only games actually played** (minutes > 0). DNPs aren't games the player was exposed to.
- **Injury names matched to IDs** using name + team + season first, then looser rules.
  Each match stores its `match_method` so results can be re-checked on strict matches only.
  About 98.5% of injury records since 2010 match.

## The target (Stage 2)

**What the model predicts:** the probability that a player who plays tonight
**starts a new injury absence within the next 7 days**.

- **Injury = missed at least 1 game** because of injury or illness (the team acted on it).
- **Not injuries (excluded):** rest, "Injury Management" (resting a known injury),
  return-to-competition reconditioning, G League assignments, personal reasons,
  suspensions, and COVID health and safety protocols.
- **New vs ongoing:** a missed game is a *new* injury only if the player has played
  at least **3 games** since their previous injury absence. Otherwise it's the same
  injury flaring up, so one injury isn't counted several times.
- **Missing data is not "no injury".** Games whose 7-day window runs past the end of
  the injury data are left unlabelled, not labelled 0.

### Why a 7-day window (and not "next game")

- **More positive examples.** "Next game" gives very few injuries to learn from,
  which makes the estimates noisy. 7 days gives about 3 to 4 times as many.
- **Fairer between players.** The next game can be 1 day or 5 days away depending on the
  schedule. 7 days is the same length of time for everyone.
- **Still useful.** "Chance of missing time through injury this week" is easy for fans
  to understand, and it lines up with how teams plan their week.
- **The cost:** it's less precise about tonight's game specifically.

> **TODO (website):** add a short "What does this % mean?" note on the site that explains
> the 7-day window using the points above.

## Validation (Stage 4)

- **Walk-forward testing by season.** For each test season from 2019 to 2025, train on
  every earlier season and predict that one. This mimics real use (only ever predicting
  unseen seasons) and gives 7 scores, showing whether the model holds up across eras.
  No random shuffling: neighbouring games are near-identical, so a random split leaks.
- **Training data starts in 2010**, where injury records are reasonably complete.
- **Recency weighting is tested, not assumed.** Older seasons can be down-weighted
  with a half-life; the half-life is chosen by walk-forward results.
- **Main metric: log loss** (lower is better). The site shows a % and the Stage 8 market
  prices from it, so the size of the probability must be right, not just the ranking.
  Log loss also punishes confident wrong predictions hardest. AUC (ranking) and Brier
  score are reported alongside.
- **Baselines every model must beat:** base rate, last season's rate, and an
  injury-history-only logistic regression.

## Models (Stage 5)

**Label fix first.** A game is only labelled if the player's team has another game within
7 days. With no game left to miss (season over, knocked out, long break), "no injury"
says nothing about risk. This is the at-risk set idea.

**Playoffs excluded.** Playoff games had a far lower label rate (1.9% vs 6.9%), and the
label fix barely changed that. The cause is the data: IL moves in the transaction logs
almost stop after April, so playoff injuries are mostly unrecorded. The model covers
the regular season (including NBA Cup games).

**No data snooping.** The recency half-life and the boosting settings are chosen on
validation seasons 2016-2018. Test seasons 2019-2025 are only scored once, after every
choice is made.

Test seasons 2019-2025, average (lower log loss is better):

| Model | Log loss | AUC |
|---|---|---|
| Base rate | 0.2762 | 0.500 |
| Injury history only | 0.2677 | 0.633 |
| Logistic regression, no recency weighting | 0.2664 | 0.659 |
| **Logistic regression, half-life 0.5 seasons** | **0.2635** | **0.664** |
| Gradient boosting (tuned on validation seasons) | 0.2633 | 0.664 |

- **Recency weighting helps**, and a short half-life (0.5 to 1 season) is best.
- **Logistic regression and tuned boosting tie.** Untuned, boosting was worse; tuned
  toward small trees, it matches but doesn't beat the simpler model.
- **Ablation (log loss worse by, when a group is removed):** injury history +0.0068,
  workload +0.0009, schedule +0.0003, player +0.0002, home/away +0.0000.
  Before the playoff fix, "context" looked useful (+0.0027): it was learning the
  playoff data artifact, not anything real.
- **Chosen model: logistic regression** (half-life 0.5 seasons). It ties boosting on
  accuracy, and every feature's effect can be explained on the site and in interviews.
- **The improvement is real.** Best model vs injury-history baseline: log loss better by
  0.0048, 95% cluster-bootstrap interval [0.0035, 0.0061] (resampling players, not games).

## Calibration (Stage 6)

Goal: when the model says 8%, it should happen about 8% of the time. Two fixes,
both walk-forward (nothing is fitted on the season being scored):

1. **Shape: Platt scaling**, fitted each season on earlier seasons' out-of-sample
   predictions. Pulls the overconfident extremes back in (top 10% of games:
   predicted 22.4% vs actual 19.1% before; 20.5% vs 19.0% after).
2. **Level: in-season Bayesian updating.** As a season goes on, blend the model's
   rate with the rate observed so far:
   `corrected = (injuries so far + k * model rate) / (games so far + k)`.
   Only games whose 7-day window has closed are used. k = 1000 games, chosen on
   validation seasons 2016-2018.

Test seasons 2019-2025, average:

| Version | Log loss | Brier |
|---|---|---|
| Raw model | 0.26354 | 0.07066 |
| + shape fix | 0.26322 | 0.07055 |
| + shape fix + in-season update | **0.26294** | **0.07049** |

The season-level error shrinks a lot (e.g. 2022: predicted 9.9% vs actual 8.6% before,
8.8% after; 2025: 8.3% vs 5.5% before, 6.7% after). AUC dips slightly (0.664 to 0.659)
because the level shift changes during a season; ranking within a single day is unchanged.

## Live pipeline (Stage 7)

- **Daily GitHub Actions job** (`.github/workflows/daily-update.yml`): downloads the
  newest game logs from Kaggle and the official NBA injury reports (via `nbainjuries`),
  rebuilds the dataset, refits and calibrates the model, runs the tests, exports
  `site/data/players.json` and commits it. Netlify republishes on every commit.
- **The model is refitted every day** with the same settings (half-life 0.5, k = 1000).
  Settings are only re-chosen when the validation process is re-run by hand.
- **Since Jan 2025, injuries come only from the official injury report**, as in the 2025
  test season, so the live data matches what the model was evaluated on.
- If a day's report is missing (no games, a format change), that day is skipped and
  logged. A change in the NBA's report format would need `nbainjuries` to be updated.

## Planned add-on (Stage 8): mock injury-prop market

- Price props such as "misses at least 1 game in the next 10" and
  "over/under games missed this season" from the model's probabilities
  (needs a second model for how long absences last, built from placed/activated dates).
- Market making: quote bid/ask around fair value, wider when the model is less certain;
  simulate counterparties; track P&L, inventory and adverse selection; backtest on
  unseen seasons.
- Fantasy insights: expected games available, risk-adjusted player value.
- Depends on calibrated probabilities (Stage 6): mispriced probabilities lose money.

## Known limitations

- **Label noise:** some load management is reported as a minor injury ("sore knee")
  and can't be filtered out.
- **Coverage:** injury transaction logs run to Jan 2025, the official injury report
  runs Oct 2024 to Dec 2025, and game logs run to Apr 2026. Games after the injury
  data ends can't be labelled.
