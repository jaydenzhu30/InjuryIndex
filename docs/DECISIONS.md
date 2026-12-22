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

## Known limitations

- **Label noise:** some load management is reported as a minor injury ("sore knee")
  and can't be filtered out.
- **Coverage:** injury transaction logs run to Jan 2025, the official injury report
  runs Oct 2024 to Dec 2025, and game logs run to Apr 2026. Games after the injury
  data ends can't be labelled.
