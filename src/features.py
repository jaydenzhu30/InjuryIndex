"""
Stage 3: point-in-time features.

THE GOLDEN RULE: every feature for a game may only use information that was
known BEFORE tip-off of that game. Breaking it is called look-ahead bias (leakage).

In practice that means:
  - rolling windows over a player's past games always use .shift(1), so the
    current game is excluded;
  - time windows ("last 7 days") use closed="left", so today is excluded;
  - injury history only counts injuries dated strictly before the game day.

tests/test_features.py checks these rules on small hand-made examples.
"""

import numpy as np
import pandas as pd

from injuries import name_key

PLAYERS_FILE = "data/raw/NBA_PLAYERS.csv"


# ─── Schedule ────────────────────────────────────────────────────────────────

def add_days_rest(games):
    """Add `days_rest` and `is_b2b` to the games table.

    TODO (Jayden): write this function.

    days_rest = number of days between this game and the SAME player's previous game.
      - e.g. played Monday, then Wednesday  -> days_rest = 2
      - a player's first game ever has no previous game -> leave it as NaN
      - cap it at 10, so a long break (off-season, injury) doesn't dominate: .clip(upper=10)
    is_b2b = 1 if days_rest == 1 (back-to-back), else 0

    Hints:
      - the table is sorted by personId then date, and has a `day` column (date with no time)
      - games.groupby("personId")["day"].diff() gives the gap to the previous row
        of the same player, as a "timedelta"
      - .dt.days turns a timedelta into a plain number of days
    Run `pytest` to check your answer against tests/test_features.py.
    """
    gaps = games.groupby("personId")["day"].diff()
    games["days_rest"] = (gaps / pd.Timedelta(days=1)).clip(upper=10)
    games["is_b2b"] = (games["days_rest"] == 1).astype(int)    
    return games 

def add_games_last_7d(games):
    """Games played in the 7 days before this game (today not counted)."""
    rolled = (
        games.set_index("day")
        .groupby("personId")["minutes"]
        .rolling("7D", closed="left")
        .count()
    )
    games["games_last_7d"] = rolled.fillna(0).values  # no games in window -> 0, not NaN
    return games


# ─── Workload ────────────────────────────────────────────────────────────────

def add_workload(games):
    """Recent minutes, by games and by calendar days.

    mins_avg_3/7/15 : average minutes over the previous 3/7/15 games
    mins_7d, mins_28d: total minutes in the previous 7 / 28 days
    acwr            : acute:chronic workload ratio = (last 7 days per day) / (last 28 days per day).
                      Above 1 means the player is doing more than he's used to,
                      which sports science links to injury.
    """
    by_player = games.groupby("personId")["minutes"]
    for n in (3, 7, 15):
        games[f"mins_avg_{n}"] = by_player.transform(
            lambda m: m.shift(1).rolling(n, min_periods=1).mean()
        )

    for days in (7, 28):
        rolled = (
            games.set_index("day")
            .groupby("personId")["minutes"]
            .rolling(f"{days}D", closed="left")
            .sum()
        )
        games[f"mins_{days}d"] = rolled.fillna(0).values

    chronic = games["mins_28d"] / 28
    games["acwr"] = (games["mins_7d"] / 7) / chronic.where(chronic > 0)
    return games


# ─── Player ──────────────────────────────────────────────────────────────────

def load_birthdays(games):
    """Match NBA_PLAYERS.csv (names only) to personId and return personId -> birthday.

    A match needs the same name AND the player's first season in the game logs
    within a couple of years of the "Debut" year in NBA_PLAYERS.csv.
    """
    players = pd.read_csv(PLAYERS_FILE)
    players["name_key"] = players["Name"].map(name_key)
    players["birthday"] = pd.to_datetime(players["Birthday"], format="%B %d, %Y", errors="coerce")
    players = players.dropna(subset=["birthday", "Debut"])

    first = games.groupby("personId").agg(first_season=("season", "min"),
                                          firstName=("firstName", "first"),
                                          lastName=("lastName", "first"))
    first["name_key"] = (first["firstName"] + " " + first["lastName"]).map(name_key)
    cand = first.reset_index().merge(players[["name_key", "Debut", "birthday"]], on="name_key")
    cand = cand[(cand["Debut"] - cand["first_season"]).between(-1, 2)]
    # keep only players with exactly one candidate birthday
    counts = cand.groupby("personId")["birthday"].nunique()
    cand = cand[cand["personId"].isin(counts[counts == 1].index)]
    return cand.groupby("personId")["birthday"].first()


def add_player_info(games):
    """age on the game date (NOT today's age) and career games played before this one."""
    birthdays = load_birthdays(games)
    born = games["personId"].map(birthdays)
    games["age"] = (games["day"] - born).dt.days / 365.25
    games["career_games"] = games.groupby("personId").cumcount()  # 0 for a debut
    return games


# ─── Injury history ──────────────────────────────────────────────────────────

def add_injury_history(games, absences, onsets):
    """Features from injuries dated strictly BEFORE the game day.

    injuries_365d          : new injuries in the previous 365 days
    injuries_career        : new injuries ever, before this game
    days_since_injury      : days since the most recent new injury (NaN if none)
    games_since_absence    : games played since the most recent injury absence
                             (small = just came back)
    """
    games["injuries_365d"] = 0
    games["injuries_career"] = 0
    games["days_since_injury"] = np.nan
    games["games_since_absence"] = np.nan

    onset_by = onsets.groupby("personId")["onset"].apply(np.sort)
    absence_by = absences.groupby("personId")["date"].apply(np.sort)
    year = np.timedelta64(365, "D")

    for pid, idx in games.groupby("personId").groups.items():
        days = games.loc[idx, "day"].values
        if pid in onset_by.index:
            ons = onset_by[pid]
            before = np.searchsorted(ons, days, side="left")        # onsets < today
            year_ago = np.searchsorted(ons, days - year, side="left")
            games.loc[idx, "injuries_career"] = before
            games.loc[idx, "injuries_365d"] = before - year_ago
            last = np.where(before > 0, ons[np.maximum(before - 1, 0)], np.datetime64("NaT"))
            games.loc[idx, "days_since_injury"] = (days - last) / np.timedelta64(1, "D")
        if pid in absence_by.index:
            ab = absence_by[pid]
            k = np.searchsorted(ab, days, side="left")              # absences < today
            has = k > 0
            last_abs = ab[np.maximum(k - 1, 0)]
            # games this player played on or after the last absence day, before today
            games_before_today = np.arange(len(days))
            games_before_abs = np.searchsorted(days, last_abs, side="left")
            gsa = (games_before_today - games_before_abs).astype(float)
            gsa[~has] = np.nan
            games.loc[idx, "games_since_absence"] = gsa
    return games


# ─── Context ─────────────────────────────────────────────────────────────────

def add_context(games):
    games["is_playoffs"] = games["gameType"].isin(["Playoffs", "Play-in Tournament"]).astype(int)
    games["home"] = games["home"].astype(int)
    return games


FEATURES = [
    # schedule
    "days_rest", "is_b2b", "games_last_7d",
    # workload
    "mins_avg_3", "mins_avg_7", "mins_avg_15", "mins_7d", "mins_28d", "acwr",
    # player
    "age", "career_games",
    # injury history
    "injuries_365d", "injuries_career", "days_since_injury", "games_since_absence",
    # context
    "is_playoffs", "home", "season",
]


def add_all_features(games, absences, onsets):
    games = games.sort_values(["personId", "date"]).reset_index(drop=True)
    games = add_days_rest(games)
    games = add_games_last_7d(games)
    games = add_workload(games)
    games = add_player_info(games)
    games = add_injury_history(games, absences, onsets)
    games = add_context(games)
    return games
