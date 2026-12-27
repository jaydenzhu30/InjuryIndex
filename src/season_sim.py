"""
Stage 8c: a Monte Carlo season simulator for "games missed" and "number of injuries" lines.

For one player on a given date we simulate the REST OF HIS SEASON many times:

    for each remaining team game:
        if he's healthy:  he gets injured before this game with probability h
                          (h comes from our 7-day model, converted to a per-game chance)
                          -> if injured, draw how many games he misses from the
                             Kaplan-Meier duration curve (durations.py)
        if he's out:      count the game as missed

After thousands of runs we have a full distribution of games missed and of new injuries,
so any line (over/under 4.5, alt lines, ...) is just "the share of runs above the line".

Simplifications (say these out loud in an interview):
  - his 7-day risk is held fixed for the rest of the season
  - every injury draws from the SAME duration curve (option 1: no body part or age)
  - an absence still running at the end of the season is cut off there, exactly like
    the real contract ("games missed THIS season")

BACKTEST (walk-forward): on 1 January of each season, simulate every active player,
using a duration curve built only from EARLIER seasons, then compare with what happened.

IN-SEASON SHRINKAGE (v2): a player who looks high-risk on 1 January tends to drift back
towards average over the following months, so holding his 7-day risk fixed overstates
his season. We use
        p_used = league average + SHRINK * (p_player - league average)
SHRINK = 1 is v1 (no shrinkage); SHRINK = 0 treats everyone as average.
RESULT: no shrinkage scored best on validation, so this idea was tested and dropped.

THE REAL PROBLEM: DURATIONS. Older seasons (mostly "placed on IL" records) make absences
look longer than modern injury reports do, so a curve built from all past seasons makes
every simulated injury too long. Two fixes, tested in order:
  1. RECENCY-WEIGHTED CURVE: past seasons' absences weighted 0.5 ** (age / HALF_LIFE),
     the same idea as the main model.
  2. IN-SEASON SEVERITY UPDATE: also add THIS season's absences seen before the checkpoint,
     each counting CURRENT_WEIGHT times. Absences still running on the checkpoint date are
     censored at the games missed so far (we don't know yet how long they'll last).
Both settings are chosen on the validation seasons 2016-2018, then scored on the test seasons.
  3. COX: instead of one curve for everyone, each player gets his own curve from the Cox
     model (durations.py), fitted on the same weighted data.

Run from the project folder:   python src/season_sim.py
"""

import numpy as np
import pandas as pd

from durations import COX_FEATURES, CoxDurations, kaplan_meier
from evaluate import TEST_SEASONS, VALIDATION_SEASONS, recency_weights

PREDICTIONS = "data/processed/market_predictions.pkl"
DURATIONS = "data/processed/durations.pkl"
MODEL_TABLE = "data/processed/model_table.pkl"
GAME_TYPES = ["Regular Season", "NBA Cup"]
N_SIMS = 5000
GAMES_PER_WEEK = 3.5         # typical team games in 7 days
SEED = 0
SHRINK_GRID = [1.0, 0.8, 0.6, 0.4, 0.2]
HALF_LIFE_GRID = [None, 2, 1, 0.5]
CURRENT_WEIGHT_GRID = [0, 3, 10]
LINES = [0.5, 2.5, 5.5, 10.5]   # over/under lines used to score the simulator


def per_game_hazard(p7, games_per_week=GAMES_PER_WEEK):
    """Turn a 7-day injury probability into a per-game probability h:
    surviving ~3.5 games each with chance (1 - h) = surviving the week (1 - p7)."""
    return 1 - (1 - p7) ** (1 / games_per_week)


def duration_sampler(km):
    """Sample durations from a Kaplan-Meier curve by inverse transform.
    km[k] = P(lasts more than k games). Returns a function rng, n -> durations."""
    surv = km.to_numpy()
    cdf = 1 - surv                     # P(duration <= k)
    def sample(rng, n):
        u = rng.random(n)
        k = np.searchsorted(cdf, u, side="left")   # past the curve's end: longest value
        return np.minimum(k, len(cdf))
    return sample


def simulate_player(p7, remaining_games, sample_duration, rng, n_sims=N_SIMS):
    """Distribution of (games missed, new injuries) over the rest of the season."""
    h = per_game_hazard(p7)
    missed = np.zeros(n_sims, dtype=int)
    injuries = np.zeros(n_sims, dtype=int)
    out_for = np.zeros(n_sims, dtype=int)          # games left in the current absence
    for _ in range(remaining_games):
        healthy = out_for == 0
        hit = healthy & (rng.random(n_sims) < h)
        if hit.any():
            injuries[hit] += 1
            out_for[hit] = sample_duration(rng, hit.sum())
        out = out_for > 0
        missed[out] += 1
        out_for[out] -= 1
    return missed, injuries


def checkpoint_players(preds, games, durations, season, date):
    """Active, healthy players on `date`, their latest 7-day risk, team games left,
    and what actually happened afterwards."""
    before = preds[(preds["season"] == season) & (preds["day"] < date)]
    latest = before.sort_values("day").groupby("personId").tail(1)
    latest = latest[latest["day"] >= date - pd.Timedelta(days=7)]      # played in the last week

    g = games[(games["season"] == season) & games["gameType"].isin(GAME_TYPES)]
    g = g.assign(team=g["playerteamCity"] + " " + g["playerteamName"])
    last_team = g[g["day"] < date].sort_values("day").groupby("personId")["team"].last()
    left = g[g["day"] >= date].drop_duplicates(["team", "day"]).groupby("team").size()

    d = durations[(durations["season"] == season) & (durations["onset"] >= date)]
    actual = d.groupby("personId").agg(actual_missed=("games_missed", "sum"),
                                       actual_injuries=("games_missed", "size"))
    feats = games[(games["season"] == season) & (games["day"] < date)].sort_values("day")
    feats = feats.groupby("personId")[COX_FEATURES].last()
    out = latest[["personId", "fair"]].copy()
    out = out.join(feats, on="personId")
    out["remaining"] = out["personId"].map(last_team).map(left).fillna(0).astype(int)
    out = out.join(actual, on="personId").fillna({"actual_missed": 0, "actual_injuries": 0})
    return out[out["remaining"] > 0]


def duration_model(durations, games, season, date, half_life=None, current_weight=0, cox=False):
    """Returns a function: player features -> duration sampler for simulating from `date`.
    Built from earlier seasons (recency-weighted) plus, optionally, this season's absences
    that began before `date`. Kaplan-Meier (same curve for all) or Cox (per player)."""
    past = durations[durations["season"] < season]
    d, c = past["games_missed"].to_numpy(), past["censored"].to_numpy()
    w = recency_weights(past["season"], season, half_life)
    feats = past[COX_FEATURES]
    if current_weight:
        cur = durations[(durations["season"] == season) & (durations["onset"] < date)]
        g = games[(games["season"] == season) & games["gameType"].isin(GAME_TYPES)]
        g = g.assign(team=g["playerteamCity"] + " " + g["playerteamName"])
        team_days = {t: np.sort(x["day"].unique()) for t, x in g.groupby("team")}
        elapsed = np.array([np.sum((team_days.get(t, np.array([], "datetime64[ns]")) >= np.datetime64(o))
                                   & (team_days.get(t, np.array([], "datetime64[ns]")) < np.datetime64(date)))
                            for t, o in zip(cur["team"], cur["onset"])])
        ended = (~cur["censored"].to_numpy()) & (cur["games_missed"].to_numpy() < elapsed)
        cur_d = np.where(ended, cur["games_missed"].to_numpy(), elapsed)
        d = np.concatenate([d, cur_d])
        c = np.concatenate([c, ~ended])
        w = np.concatenate([w, np.full(len(cur_d), float(current_weight))])
        feats = pd.concat([feats, cur[COX_FEATURES]], ignore_index=True)
    if not cox:
        sampler = duration_sampler(kaplan_meier(d, c, w))
        return lambda x: sampler
    data = feats.reset_index(drop=True).assign(games_missed=d, censored=c)
    model = CoxDurations().fit(data, w)
    return lambda x: duration_sampler(model.curve(x))


def backtest(preds, games, durations, seasons, shrink=1.0, half_life=None, current_weight=0,
             cox=False, seed=SEED, n_sims=2000):
    """Simulate every healthy player from 1 January of each season; one row per player."""
    rng = np.random.default_rng(seed)
    rows = []
    data_end = durations["onset"].max()
    for season in seasons:
        date = pd.Timestamp(f"{season + 1}-01-01")
        if date > data_end:                      # no injury data after the checkpoint yet
            continue
        sampler_for = duration_model(durations, games, season, date,   # walk-forward
                                     half_life, current_weight, cox)
        players = checkpoint_players(preds, games, durations, season, date)
        league = players["fair"].mean()
        for r in players.itertuples():
            p = league + shrink * (r.fair - league)
            sampler = sampler_for({f: getattr(r, f) for f in COX_FEATURES})
            missed, inj = simulate_player(p, r.remaining, sampler, rng, n_sims=n_sims)
            row = {"season": season, "personId": r.personId, "p7": r.fair,
                   "pred_mean_missed": missed.mean(), "actual_missed": r.actual_missed,
                   "pred_mean_injuries": inj.mean(), "actual_injuries": r.actual_injuries}
            for line in LINES:
                row[f"p_over_{line}"] = (missed > line).mean()
                row[f"over_{line}"] = int(r.actual_missed > line)
            rows.append(row)
    return pd.DataFrame(rows)


def brier(bt):
    """Average Brier score over all the lines (lower is better)."""
    return np.mean([((bt[f"p_over_{l}"] - bt[f"over_{l}"]) ** 2).mean() for l in LINES])


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    preds = pd.read_pickle(PREDICTIONS)
    durations = pd.read_pickle(DURATIONS)
    games = pd.read_pickle(MODEL_TABLE)[["personId", "season", "day", "gameType",
                                         "playerteamCity", "playerteamName"] + COX_FEATURES]

    def val(**kw):
        return brier(backtest(preds, games, durations, VALIDATION_SEASONS, **kw))

    print("Choosing settings on validation seasons 2016-2018 (average Brier over lines, lower = better)")
    print(" Risk shrinkage (tested and dropped):")
    for k in SHRINK_GRID:
        print(f"   SHRINK = {k}: {val(shrink=k):.4f}")

    print(" 1. Recency-weighted duration curve:")
    hl_scores = {hl: val(half_life=hl) for hl in HALF_LIFE_GRID}
    for hl, b in hl_scores.items():
        print(f"   HALF_LIFE = {str(hl):>4}: {b:.4f}")
    best_hl = min(hl_scores, key=hl_scores.get)
    print(f"   -> chosen HALF_LIFE = {best_hl}")

    print(" 2. Plus this season's absences so far:")
    cw_scores = {cw: val(half_life=best_hl, current_weight=cw) for cw in CURRENT_WEIGHT_GRID}
    for cw, b in cw_scores.items():
        print(f"   CURRENT_WEIGHT = {cw:>2}: {b:.4f}")
    best_cw = min(cw_scores, key=cw_scores.get)
    print(f"   -> chosen CURRENT_WEIGHT = {best_cw}\n")

    # The validation seasons are BEFORE the change in data source (around 2018-19), so they
    # can't see the problem. Nested walk-forward fixes that without peeking: for each test
    # season, choose the settings that did best on the PREVIOUS season, then apply them.
    def nested_walk_forward(cox):
        combos = [(hl, cw) for hl in HALF_LIFE_GRID for cw in CURRENT_WEIGHT_GRID]
        out = []
        print(f"Nested walk-forward ({'Cox' if cox else 'Kaplan-Meier'}): settings chosen on the previous season")
        for season in TEST_SEASONS:
            prev = {c: brier(backtest(preds, games, durations, [season - 1], half_life=c[0],
                                      current_weight=c[1], cox=cox)) for c in combos}
            hl, cw = min(prev, key=prev.get)
            bt = backtest(preds, games, durations, [season], half_life=hl, current_weight=cw, cox=cox)
            if len(bt):
                print(f"   {season}: HALF_LIFE = {hl}, CURRENT_WEIGHT = {cw}")
                out.append(bt)
        print()
        return pd.concat(out, ignore_index=True)

    nested = nested_walk_forward(cox=False)
    nested_cox = nested_walk_forward(cox=True)

    runs = {"v1: all past seasons equal": backtest(preds, games, durations, TEST_SEASONS),
            f"+ recency weights (half-life {best_hl})": backtest(preds, games, durations, TEST_SEASONS,
                                                                half_life=best_hl),
            f"+ this season so far (weight {best_cw})": backtest(preds, games, durations, TEST_SEASONS,
                                                                half_life=best_hl, current_weight=best_cw),
            "nested walk-forward": nested,
            "nested walk-forward + Cox": nested_cox}
    final = list(runs.values())[-1]
    print(f"TEST seasons 2019-2024: {len(final):,} player-seasons simulated from 1 January")
    for name, bt in runs.items():
        print(f"   {name:<42} Brier {brier(bt):.4f}   predicted games missed {bt['pred_mean_missed'].mean():.2f}"
              f"  (actual {bt['actual_missed'].mean():.2f})")

    print("\nCalibration of the 'over 2.5 games missed' line (final version), 5 groups:")
    final["group"] = pd.qcut(final["p_over_2.5"], 5, labels=False, duplicates="drop")
    t = final.groupby("group").agg(predicted=("p_over_2.5", "mean"), actual=("over_2.5", "mean"))
    print(t.round(3).T.to_string())
