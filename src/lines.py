"""
Stage 8d: today's prop lines, priced from the model.

Three markets for every current player (prices in cents = probability, with decimal odds
alongside for sportsbook readers; decimal odds = 1 / price):

  1. INJURED IN NEXT 7 DAYS (Yes only, top TOP_7D healthy players by risk)
       fair = the model's 7-day risk (site/data/players.json). Like a sportsbook "special",
       we only sell Yes, so we only quote an ask (and its decimal odds).

Players listed Out or Doubtful on the latest injury report get no lines: they're already
in an absence, and the games-missed-in-current-absence market was deliberately skipped.
  2. GAMES MISSED REST OF SEASON (Over / Under x.5)
  3. NEW INJURIES REST OF SEASON (Over / Under x.5)
       both from the Monte Carlo season simulator (season_sim.py): the main line is the
       x.5 whose Over chance is closest to 50%, plus alternate lines either side.

Quoting: Jayden's quote() from market.py around each fair price. The spread is wider where
the backtests say we're less sure:
  - 7-day risk above 20%  -> +1c  (the season backtest was overconfident at the top end)
  - season-long markets   -> +1c  (a whole season of uncertainty, not one week)

Duration curve: Kaplan-Meier on earlier seasons plus this season so far, with the settings
the nested walk-forward picked most recently (HALF_LIFE = 1, CURRENT_WEIGHT = 3). Cox was
tested and did not beat it.

Run from the project folder:   python src/lines.py      -> site/data/lines.json
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from market import quote
from season_sim import duration_model, simulate_player

PLAYERS = "site/data/players.json"
DURATIONS = "data/processed/durations.pkl"
MODEL_TABLE = "data/processed/model_table.pkl"
OUTPUT = "site/data/lines.json"
GAME_TYPES = ["Regular Season", "NBA Cup"]
SEASON_GAMES = 82
HALF_LIFE, CURRENT_WEIGHT = 1, 3
BASE_HALF_SPREAD = 0.02
N_SIMS = 5000
TOP_7D = 15
SEED = 0
# Season-long markets only on regulars: the top MARKET_PLAYERS by minutes per game over the
# last 12 months, with at least MIN_GAMES games in that time. Fewer, better-known markets.
MARKET_PLAYERS = 80
MIN_GAMES = 20
# Alternate lines: one either side of the main line, and only where Over is 20-80% likely.
# Far-out lines are where the simulator is least reliable (its tails were overconfident in
# the backtest), and cheap-looking Unders there would be the easiest money on the board.
N_ALTS = 1
ALT_RANGE = (0.20, 0.80)


def priced(fair, extra=0.0):
    """Bid/ask in cents plus decimal odds for both sides of a binary market."""
    bid, ask = quote(fair, 0, BASE_HALF_SPREAD + extra, 0.0)
    return {"fair": round(fair * 100, 1), "bid": round(bid * 100, 1), "ask": round(ask * 100, 1),
            # buying "Yes/Over" costs the ask; buying "No/Under" costs 1 - bid
            "odds_yes": round(1 / ask, 2), "odds_no": round(1 / (1 - bid), 2)}


def yes_only(fair, extra=0.0):
    """Sell-side only: the price to buy Yes, and its decimal odds."""
    bid, ask = quote(fair, 0, BASE_HALF_SPREAD + extra, 0.0)
    # bid isn't shown as a price to buy, but it's what we pay to buy a position back
    return {"fair": round(fair * 100, 1), "bid": round(bid * 100, 1), "ask": round(ask * 100, 1),
            "odds": round(1 / ask, 2)}


def over_under(samples, extra, n_alts=N_ALTS):
    """Main x.5 line (Over chance nearest 50%) and alternates either side, inside ALT_RANGE."""
    top = int(np.percentile(samples, 99)) + 1
    lines = np.arange(0.5, max(top, 1) + 0.5, 1.0)
    p_over = np.array([(samples > l).mean() for l in lines])
    main = int(np.argmin(np.abs(p_over - 0.5)))
    step = max(1, int(round(lines[main] / 5)))          # alternates spread out on bigger lines
    keep = [i for i in range(main - n_alts * step, main + n_alts * step + 1, step)
            if 0 <= i < len(lines) and (i == main or ALT_RANGE[0] <= p_over[i] <= ALT_RANGE[1])]
    return {"main": float(lines[main]),
            "lines": [{"line": float(lines[i]), **priced(float(np.clip(p_over[i], 0.001, 0.999)), extra)}
                      for i in keep]}


def remaining_games(games, season):
    g = games[(games["season"] == season) & games["gameType"].isin(GAME_TYPES)]
    g = g.assign(team=g["playerteamCity"] + " " + g["playerteamName"])
    played = g.drop_duplicates(["team", "day"]).groupby("team").size()
    return (SEASON_GAMES - played).clip(lower=0)


def regulars(games, data_end, n=MARKET_PLAYERS, min_games=MIN_GAMES):
    """personIds of the n players with the most minutes per game over the last 12 months."""
    g = games[(games["day"] > data_end - pd.Timedelta(days=365)) & games["gameType"].isin(GAME_TYPES)]
    mpg = g.groupby("personId")["minutes"].agg(["mean", "size"])
    return set(mpg[mpg["size"] >= min_games].nlargest(n, "mean").index)


def build_lines(players, sampler_for, rng, season_ids):
    """players: DataFrame with personId, name, team, p7 (7-day risk) and remaining games."""
    top = set(players.nlargest(TOP_7D, "p7")["personId"])
    out = []
    for r in players.itertuples():
        if r.personId not in top and r.personId not in season_ids:
            continue
        if r.personId not in season_ids:          # 7-day special only
            out.append({"id": int(r.personId), "name": r.name, "team": r.team, "games_left": int(r.remaining),
                        "risk_7d": round(r.p7 * 100, 1),
                        "injured_7d": yes_only(r.p7, 0.01 if r.p7 > 0.20 else 0.0),
                        "games_missed": {"main": None, "lines": []}, "new_injuries": {"main": None, "lines": []},
                        "expected_games_missed": None})
            continue
        missed, injuries = simulate_player(r.p7, int(r.remaining), sampler_for({}), rng, n_sims=N_SIMS)
        out.append({
            "id": int(r.personId), "name": r.name, "team": r.team, "games_left": int(r.remaining),
            "risk_7d": round(r.p7 * 100, 1),
            "injured_7d": yes_only(r.p7, 0.01 if r.p7 > 0.20 else 0.0) if r.personId in top else None,
            "games_missed": over_under(missed, 0.01),
            "new_injuries": over_under(injuries, 0.01),
            "expected_games_missed": round(float(missed.mean()), 1),
        })
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    site = json.load(open(PLAYERS))
    games = pd.read_pickle(MODEL_TABLE)
    durations = pd.read_pickle(DURATIONS)
    season = int(games["season"].max())
    today = pd.Timestamp(site["data_through"]) + pd.Timedelta(days=1)

    left = remaining_games(games, season)
    players = pd.DataFrame([{"personId": p["id"], "name": p["name"], "team": p["team"],
                             "p7": p["risk"] / 100, "remaining": left.get(p["team"], 0)}
                            for p in site["players"]
                            if not (p.get("status") or {}).get("status") in ("Out", "Doubtful")])
    players = players[players["remaining"] > 0]
    sampler_for = duration_model(durations, games, season, today, HALF_LIFE, CURRENT_WEIGHT)

    season_ids = regulars(games, pd.Timestamp(site["data_through"]))
    lines = build_lines(players, sampler_for, rng, season_ids)
    out = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "data_through": site["data_through"],
           "season": site["season"], "half_spread_cents": BASE_HALF_SPREAD * 100, "players": lines}
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(out, f, indent=1)

    print(f"Priced {len(lines)} players -> {OUTPUT}\n")
    for p in sorted([p for p in lines if p["games_missed"]["lines"]], key=lambda p: -p["risk_7d"])[:8]:
        gm, ni, y = p["games_missed"], p["new_injuries"], p["injured_7d"]
        main_gm = next(l for l in gm["lines"] if l["line"] == gm["main"])
        yes = f"7-day Yes {y['ask']}c ({y['odds']})" if y else "7-day: not offered"
        print(f"{p['name']:<24} {yes:<24} games missed o/u {gm['main']:>4}: "
              f"over {main_gm['ask']}c ({main_gm['odds_yes']})   injuries o/u {ni['main']}")
