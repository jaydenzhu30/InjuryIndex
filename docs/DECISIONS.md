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

## Models (Stage 5) - first results

Walk-forward, test seasons 2019-2025, average log loss (lower is better):

| Model | Log loss | AUC |
|---|---|---|
| Base rate (all seasons) | 0.2705 | 0.500 |
| Injury history only | 0.2571 | 0.628 |
| Logistic regression, all features, no recency weighting | 0.2527 | 0.670 |
| **Logistic regression, all features, half-life 1 season** | **0.2502** | **0.677** |
| Gradient boosting, half-life 1 season | 0.2525 | 0.672 |

- **Recency weighting helps**, and a half-life of about 1 season works best
  (0.5 is no better). Recent seasons matter most for the overall injury level.
- **The simpler model wins.** Gradient boosting did worse than logistic regression,
  so the extra flexibility mostly fits noise here.
- **Ablation (log loss worse by, when a group is removed):** injury history +0.0068,
  context +0.0027, workload +0.0008, schedule +0.0002, player +0.0002.
- **The improvement is real.** Best model vs injury-history baseline: log loss better by
  0.0074, 95% cluster-bootstrap interval [0.0061, 0.0087] (resampling players, not games).
- **To investigate:** playoff games have a much lower label rate (1.7% vs 6.8%).
  Part of this may be a data artifact (eliminated teams stop appearing in injury data)
  rather than real physiology.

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
