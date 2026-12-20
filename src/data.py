"""
Loading and cleaning the raw data.

Each function here takes a raw CSV and returns a clean pandas DataFrame.
Every later stage (features, model, website export) builds on these tables,
so the cleaning decisions are written out next to the code that makes them.
"""

import pandas as pd

GAMES_PATH = "data/raw/PlayerStatistics.csv"

# The NBA Cup shows up under several spellings, so map them all to one name.
GAME_TYPE_FIXES = {
    "NBA Emirates Cup": "NBA Cup",
    "Emirates NBA Cup": "NBA Cup",
    "in-season-knockout": "NBA Cup",
}

# Competitive games only. Dropped, and why:
#   - Preseason / "Pre Season": limited minutes for starters and patchy injury
#     reporting. "Pre Season" rows are also broken (no date/team) and are
#     copies of the "Preseason" rows, which caused all 215 duplicates.
#   - All-Star Game: exhibition, not played at normal intensity.
GAME_TYPES_TO_KEEP = ["Regular Season", "Playoffs", "Play-in Tournament", "NBA Cup"]


def parse_minutes(value):
    """Turn a minutes value into a decimal number of minutes.

    Most rows store minutes as a number (e.g. 27.0), but some use "MM:SS"
    text (e.g. "15:13"). Anything we can't read becomes NaN (missing).
    """
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if ":" in text:
        mins, secs = text.split(":")
        return float(mins) + float(secs) / 60
    try:
        return float(text)
    except ValueError:
        return float("nan")


def season_start_year(dates):
    """NBA seasons span two calendar years. Label each game by the year the
    season started, e.g. a game on 2025-02-10 is in the 2024 season (2024-25).
    Seasons start in October, so any game from August onwards counts as the
    new season."""
    return dates.dt.year.where(dates.dt.month >= 8, dates.dt.year - 1)


def load_games(path=GAMES_PATH):
    """Load PlayerStatistics.csv and return one clean row per player per game played."""
    df = pd.read_csv(path, low_memory=False)
    n_raw = len(df)

    # 1. A row with no player ID can't be linked to anything else.
    df = df.dropna(subset=["personId"])

    # 2. One spelling per game type, then keep only competitive games.
    df["gameType"] = df["gameType"].replace(GAME_TYPE_FIXES)
    df = df[df["gameType"].isin(GAME_TYPES_TO_KEEP)]

    # 3. Safety net: after step 2 there should be no duplicates left,
    #    but drop any that remain and let validate_games() complain loudly.
    df = df.drop_duplicates(subset=["personId", "gameId"], keep="first")

    # 4. Minutes as numbers. Missing or zero minutes = did not play (DNP),
    #    so the row isn't a game the player was actually exposed to.
    df["minutes"] = df["numMinutes"].apply(parse_minutes)
    df = df[df["minutes"] > 0]

    # 5. Proper types: real dates, whole-number IDs, a season label, home as True/False.
    df["date"] = pd.to_datetime(df["gameDateTimeEst"])
    df["personId"] = df["personId"].astype(int)
    df["gameId"] = df["gameId"].astype(int)
    df["season"] = season_start_year(df["date"])
    df["home"] = df["home"].astype(bool)

    # 6. Keep only the columns we need, in a sensible order, sorted by player then time.
    columns = [
        "personId", "firstName", "lastName", "gameId", "date", "season",
        "gameType", "playerteamCity", "playerteamName",
        "opponentteamCity", "opponentteamName", "home", "minutes",
    ]
    df = df[columns].sort_values(["personId", "date"]).reset_index(drop=True)

    print(f"load_games: {n_raw:,} raw rows -> {len(df):,} clean rows")
    return df


def validate_games(df):
    """Checks that must hold for the clean table. If one fails, the code stops
    with a message, instead of quietly feeding bad data into the model."""
    assert not df.duplicated(["personId", "gameId"]).any(), "duplicate player-games"
    assert df["date"].notna().all(), "missing dates"
    assert (df["minutes"] > 0).all(), "rows with no minutes played"
    assert (df["minutes"] <= 70).all(), "impossible minutes (more than 70)"
    assert set(df["gameType"]) <= set(GAME_TYPES_TO_KEEP), "unexpected game type"
    print("validate_games: all checks passed")


if __name__ == "__main__":
    games = load_games()
    validate_games(games)
    print(games.shape)
    print(games["gameType"].value_counts())
    print("Seasons:", games["season"].min(), "to", games["season"].max())
    print(games.head())
