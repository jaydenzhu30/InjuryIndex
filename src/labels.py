"""
Stage 2: building the target the model learns to predict.

For every game a player played, the label `injury_next_7d` answers:
"Did this player START A NEW injury absence within the 7 days after this game?"
  1   = yes
  0   = no
  NaN = we can't tell: either the injury data doesn't cover the whole window, or the
        player's team has NO game in the next 7 days (end of season, knocked out of
        the playoffs, a long break), so there was no game he could have missed

See docs/DECISIONS.md for why each rule below was chosen.
"""

import numpy as np
import pandas as pd

from data import load_games
from injuries import build_roster, load_injury_report, load_transactions

WINDOW_DAYS = 7          # how far ahead we look for a new injury
MIN_GAMES_BETWEEN = 3    # games played since last absence for a miss to count as NEW

# Transaction notes that mean "not an injury".
NOT_INJURY_NOTES = r"placed on il for rest|personal|suspen|health and safety|protocol"
# Injury-report wording that means a known injury is being rested, not a new one.
NOT_INJURY_REPORT = r"Injury Management"


def injury_absence_dates(transactions, report):
    """One row per (player, date) on which the player was out injured.

    Two sources:
    - transaction logs: the date a player was "placed on IL" (excluding rest etc.)
    - injury report:    every game a player was listed "Out" for Injury/Illness
    """
    tx = transactions[
        (transactions["event"] == "placed")
        & transactions["personId"].notna()
        & ~transactions["notes"].str.lower().str.contains(NOT_INJURY_NOTES)
    ][["personId", "date"]]

    rp = report[
        (report["status"] == "Out")
        & (report["reason_category"] == "Injury/Illness")
        & ~report["reason_detail"].str.contains(NOT_INJURY_REPORT)
        & report["personId"].notna()
    ][["personId", "date"]]

    absences = pd.concat([tx, rp])
    absences["date"] = absences["date"].dt.normalize()  # whole days, no times
    return absences.drop_duplicates().sort_values(["personId", "date"]).reset_index(drop=True)


def new_injury_onsets(absences, games):
    """Keep only absence dates that start a NEW injury.

    An absence is new if the player played at least MIN_GAMES_BETWEEN games since
    their previous absence date (or it's their first ever absence).
    """
    game_days = games.groupby("personId")["day"].apply(np.sort)
    onsets = []
    for pid, group in absences.groupby("personId"):
        played = game_days.get(pid, np.array([], dtype="datetime64[ns]"))
        dates = group["date"].values
        # games played on or before each absence date
        games_before = np.searchsorted(played, dates, side="left")
        games_since_prev = np.diff(games_before, prepend=-10**9)  # first absence: always new
        new = dates[games_since_prev >= MIN_GAMES_BETWEEN]
        onsets.append(pd.DataFrame({"personId": pid, "onset": new}))
    return pd.concat(onsets, ignore_index=True)


def team_plays_within_window(games):
    """True for games where the player's team has another game within 7 days.

    Only those games are "at risk": you can only miss a game through injury if
    there is a game to miss. Without this, every team's last game of the season
    (and every game of a team about to be knocked out) would count as "no injury"
    just because the season ended.
    """
    team = games["playerteamCity"] + " " + games["playerteamName"]
    team_days = pd.DataFrame({"team": team, "day": games["day"]}).drop_duplicates()
    team_days = team_days.sort_values(["team", "day"])
    team_days["next_team_game"] = team_days.groupby("team")["day"].shift(-1)
    nxt = pd.DataFrame({"team": team, "day": games["day"]}).merge(
        team_days, on=["team", "day"], how="left")["next_team_game"]
    return (nxt <= games["day"].values + pd.Timedelta(days=WINDOW_DAYS)).values


def add_labels(games, onsets, data_end):
    """Add `injury_next_7d` to the games table.

    A game on day g is labelled 1 if a new injury onset falls in (g, g + 7 days].
    Games whose window ends after `data_end` (last day we have injury data) get NaN,
    and so do games where the team has no game in the window (nothing to miss).
    """
    games = games.copy()
    games["injury_next_7d"] = 0.0
    window = np.timedelta64(WINDOW_DAYS, "D")
    onset_by_player = onsets.groupby("personId")["onset"].apply(np.sort)

    for pid, idx in games.groupby("personId").groups.items():
        if pid not in onset_by_player.index:
            continue
        ons = onset_by_player[pid]
        days = games.loc[idx, "day"].values
        nxt = np.searchsorted(ons, days, side="right")  # first onset strictly after the game
        has_next = nxt < len(ons)
        hit = np.zeros(len(days), dtype=bool)
        hit[has_next] = ons[nxt[has_next]] <= days[has_next] + window
        games.loc[idx, "injury_next_7d"] = hit.astype(float)

    games.loc[games["day"] + pd.Timedelta(days=WINDOW_DAYS) > data_end, "injury_next_7d"] = np.nan
    games.loc[~team_plays_within_window(games), "injury_next_7d"] = np.nan
    return games


def build_labelled_games():
    games = load_games()
    games["day"] = games["date"].dt.normalize()
    roster = build_roster(games)
    transactions = load_transactions(roster)
    report = load_injury_report(roster)

    absences = injury_absence_dates(transactions, report)
    onsets = new_injury_onsets(absences, games)
    data_end = report["date"].max().normalize()
    print(f"Injury absence dates: {len(absences):,}  ->  new injuries: {len(onsets):,}")
    print(f"Injury data ends {data_end.date()}; later games are unlabelled")
    games = add_labels(games, onsets, data_end)
    # absences and onsets are returned too: the injury-history features need them
    return games, absences, onsets


if __name__ == "__main__":
    games, absences, onsets = build_labelled_games()
    labelled = games[games["injury_next_7d"].notna()]
    print(f"\nLabelled games: {len(labelled):,}  (unlabelled: {games['injury_next_7d'].isna().sum():,})")
    print("Positive rate by season (% of games followed by a new injury within 7 days):")
    rate = labelled[labelled["season"] >= 2005].groupby("season")["injury_next_7d"].mean() * 100
    print(rate.round(2).to_string())
