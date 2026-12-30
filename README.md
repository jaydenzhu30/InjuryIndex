# InjuryIndex

**Calibrated NBA injury probabilities, and a market maker that quotes on them.**

Live at **[injuryindex.app](https://injuryindex.app)**. The data, model and prices update every day by themselves.

InjuryIndex estimates, for every active NBA player, the probability that they **start a new injury
absence within the next 7 days**. Those probabilities then serve as fair value for a play-money
prop market: binary contracts quoted with a bid/ask spread, priced over a whole season by Monte Carlo
simulation, and settled automatically against the official NBA injury report.

The project is built like a small trading desk:

- **Signal:** a forecasting model, tested only on seasons it never saw.
- **Calibration:** checks that the probabilities mean what they say. If they don't, a market maker loses money.
- **Pricing:** turns one probability into prices for longer-dated and path-dependent contracts.
- **Execution:** spreads sized from a backtest against informed flow.
- **Production:** a daily job with tests, versioned outputs and automatic settlement.

---

## Results at a glance

**Forecasting, out of sample.** Walk-forward on 7 test seasons (2019–2025). Each season is predicted
by a model trained only on earlier seasons.

| Model | Log loss ↓ | AUC ↑ |
|---|---|---|
| Base rate (everyone gets the league average) | 0.2762 | 0.500 |
| Injury history only | 0.2677 | 0.633 |
| Gradient boosting (tuned) | 0.2633 | 0.664 |
| **Logistic regression + calibration (live model)** | **0.2629** | 0.659 |

- **The edge over the injury-history baseline is real:** log loss improves by 0.0048, with a 95%
  cluster bootstrap interval of [0.0035, 0.0061]. The bootstrap resamples *players*, not games,
  because games by the same player are correlated.
- **Calibration:** in the top risk decile, the raw model predicted 22.4% against 19.1% observed.
  After Platt scaling it predicts 20.5% against 19.0%.

**Market making, backtest.** A simulated quoting desk faces a mix of noise traders, informed traders
and a rival market maker, and is scored on season P&L by half-spread:

| Half-spread | P&L | Sharpe |
|---|---|---|
| 0.5¢ | −464 | – |
| 1¢ | −7 | – |
| 2¢ | +366 | 2.2 |
| 3¢ | +360 | 3.1 |
| 4¢ | +234 | 3.1 |

Tight quotes get picked off by informed flow (adverse selection), and wide quotes lose volume to the
rival. The live market uses a **2¢ base half-spread**, plus 1¢ where the backtests show the model is
least reliable.

---

## How it works

```mermaid
flowchart LR
    A[Kaggle box scores] --> C[Clean + join on personId]
    B[Official NBA injury report PDFs] --> C
    C --> D[Labels: new absence within 7 days]
    D --> E[Features: workload, schedule, history, age]
    E --> F[Logistic regression, recency-weighted]
    F --> G[Platt scaling + in-season Bayesian update]
    G --> H[players.json: board on the website]
    G --> I[Season Monte Carlo + Kaplan-Meier durations]
    I --> J[Quote: bid / ask around fair value]
    J --> K[(Supabase: markets, positions, trades)]
    K --> L[Daily settlement against the injury report]
```

### 1. Data (`data.py`, `injuries.py`, `update_data.py`, `build_dataset.py`)
- **Sources:** game logs come from a Kaggle dataset. Injuries come from NBA transaction logs and, since 2025, the
  official league injury report, which is parsed from PDFs twice a day.
- **Joins use `personId`, never names.** About 300 players share a name with someone else.
- **Records kept:** only games actually played, with preseason and All-Star games removed.
- **Reason filter:** only "Injury/Illness" counts. Rest, injury management, G League assignments,
  suspensions and health-and-safety protocols are excluded.

### 2. Target and features (`labels.py`, `features.py`)
- **Target:** a game is labelled 1 if the player starts a **new** injury absence within 7 days.
  "New" means the player has played at least 3 games since the last absence, so one injury isn't counted several times.
- **Unlabelled games:** games whose 7-day window runs past the end of the data are left unlabelled, not set to 0.
  So are games where the team has no game left to miss.
- **Features:** minutes load (3/7/15-game averages, acute:chronic workload ratio), rest and
  back-to-backs, age, career games, and injury history (last 365 days, career, time since last absence).
- **No leakage:** every feature uses only information available before tip-off. Unit tests check that
  changing tonight's game cannot change tonight's inputs.

### 3. Model and validation (`models.py`, `evaluate.py`)
- **Walk-forward by season.** Neighbouring games are almost identical, so a random split would leak.
- **Settings:** hyperparameters (the recency half-life and boosting settings) are chosen on 2016–18 validation seasons.
  The 2019–25 test seasons are scored **once**, at the end.
- **Logistic regression ties gradient boosting** and was chosen because every coefficient can be explained.
- **Recency weighting:** older seasons are down-weighted with a 0.5-season half-life, because the league changes.

### 4. Calibration (`calibrate.py`)
- **Shape:** Platt scaling, fitted each season on earlier seasons' out-of-sample predictions.
- **Level:** an in-season Bayesian update that shrinks the model's base rate toward what's been observed so far:
  `p = (injuries so far + k · model rate) / (games so far + k)`, with k = 1,000 picked on validation.
- **Why this matters:** price = probability, so a 2-point bias at the top of the book is a 2¢
  mispricing that informed traders would collect.

### 5. Pricing (`durations.py`, `season_sim.py`, `lines.py`)
- **Contracts**, each paying 100 if it settles Yes:
  - **Injured in next 7 days:** Yes only, offered on the 15 highest-risk healthy players.
  - **Games missed, rest of season:** Over/Under x.5, main line plus one alternate either side.
  - **New injuries, rest of season:** Over/Under x.5.
- **Absence lengths:** Kaplan-Meier with right-censoring, fitted on 9,579 absences since 2010
  (median 3 games, P(> 10 games) = 0.20). Earlier seasons are down-weighted and the current season is up-weighted.
  A Cox proportional-hazards model, written from scratch with scipy, was tested and *not* adopted. It found real
  effects (minutes, recent injuries) but didn't improve out-of-sample Brier score.
- **Monte Carlo:** each player's remaining season is simulated 5,000 times. A per-game hazard
  `h = 1 − (1 − p₇)^(1/3.5)` triggers injuries, and each absence draws its length from the KM curve.
  The main line is the x.5 whose Over probability is nearest 50%.
- **Backtest:** on 2019–24, using nested walk-forward tuning, the season Brier score is 0.194.
- **Coverage:** season markets are limited to the top 80 players by minutes, and alternate lines are kept only where
  Over is 20–80% likely. The simulator's tails were overconfident in the backtest, so far-out lines
  would be the easiest money on the board.

### 6. Quoting (`market.py`)
```python
def quote(fair, inventory, half_spread=0.02, skew=0.0):
    mid = fair - skew * inventory          # lean away from inventory
    bid, ask = mid - half_spread, mid + half_spread
    return max(0.001, bid), min(0.999, ask)
```
Inventory skew is built in but set to 0 live. With play money and position limits, the desk carries risk
instead of hedging it.

### 7. Production (`.github/workflows/daily-update.yml`, `export.py`, `publish_markets.py`, `supabase/schema.sql`)
- **Daily job (GitHub Actions):** download → rebuild → refit and calibrate → run tests → export JSON → commit.
  The site redeploys on Cloudflare from that commit.
- **Market step:** opens the day's markets in Postgres (Supabase), closes the previous day's, and settles
  7-day contracts once the injury data covers the whole window. Season contracts settle at season end.
- **Ledger security:**
  - Row-level security means users can read their own rows and nothing else.
  - Every coin movement goes through `SECURITY DEFINER` functions (`trade`, `claim_refill`) that check
    balances, position limits (200 per side) and market status inside one transaction.
  - Settlement can only be called with the service key.
- **Logged predictions:** each day's prediction is written to `data/live/risk_log.csv` *before* the outcome is known,
  which gives an honest live track record.

---

## Known limitations

- **Label noise.** Some load management is reported as a minor injury ("left foot soreness"), so the
  target includes a little rest.
- **The top of the book is overconfident in the season simulator.** It predicted about 80% where the outcome was about 68% in the
  highest bucket. That is why spreads are wider there and alternate lines are clipped.
- **Data-source break.** Absences before 2025 come from transaction logs and run longer than those from
  the injury report, which is why older seasons are down-weighted when fitting durations.
- **The market is not live liquidity.** Counterparties in the backtest are simulated, and the live
  site is play money with a single dealer.

---

## Run it locally

```bash
pip install -r requirements-windows.txt   # or requirements-ci.txt on Linux
python src/build_dataset.py      # data/processed/model_table.pkl
python src/evaluate.py           # walk-forward results
python src/export.py             # site/data/players.json
python src/durations.py          # absence durations + Kaplan-Meier
python src/lines.py              # site/data/lines.json
pytest -q
```
Open `site/index.html` with any static server. The markets page runs read-only until
`site/config.js` has Supabase keys.

Modelling decisions and the reasons behind them are logged in [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

*Play money only. No real-money wagering, no prizes, not betting advice.*
