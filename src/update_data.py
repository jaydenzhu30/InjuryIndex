"""
Downloads the newest data. Run by the daily GitHub Actions job, or by hand:
    python src/update_data.py

1. Game logs: the latest PlayerStatistics.csv from the Kaggle dataset
   eoinamoore/historical-nba-data-and-player-box-scores (updated daily).
   Needs Kaggle credentials in the environment (KAGGLE_USERNAME and KAGGLE_KEY,
   or KAGGLE_API_TOKEN), which GitHub Actions passes in from the repo's secrets.

2. Injury reports: the official NBA injury report for every day since the last
   one we have, via the `nbainjuries` package (needs Java). Saved to
   data/live/injury_report_live.csv in the same columns as data-956Jc.csv, so
   injuries.py can read both. Only new days are downloaded each run.
"""

import os
import shutil
from datetime import date, datetime, timedelta

import pandas as pd

KAGGLE_DATASET = "eoinamoore/historical-nba-data-and-player-box-scores"
GAMES_FILE = "data/raw/PlayerStatistics.csv"
LIVE_REPORT_FILE = "data/live/injury_report_live.csv"
FIRST_LIVE_DAY = date(2025, 12, 22)   # data-956Jc.csv ends 2025-12-21
REPORT_TIME = (17, 0)                 # use each day's 5:00 PM (US Eastern) report, before most tip-offs
COLUMNS = ["PLAYER", "STATUS", "REASON", "TEAM", "GAME", "DATE"]


def update_games():
    import kagglehub
    path = kagglehub.dataset_download(KAGGLE_DATASET, path="PlayerStatistics.csv", force_download=True)
    os.makedirs(os.path.dirname(GAMES_FILE), exist_ok=True)
    shutil.copy(path, GAMES_FILE)
    latest = pd.read_csv(GAMES_FILE, usecols=["gameDateTimeEst"])["gameDateTimeEst"].max()
    print(f"Game logs updated: latest game {latest}")


def report_for_day(day):
    """One day's 5 PM injury report in our column format, or None if there isn't one
    (no games that day, All-Star break, off-season, or the NBA changed the format)."""
    from nbainjuries import injury
    stamp = datetime(day.year, day.month, day.day, *REPORT_TIME)
    try:
        raw = injury.get_reportdata(stamp, return_df=True)
    except Exception as err:          # missing report: skip the day, but say why
        print(f"  {day}: no report ({type(err).__name__})")
        return None
    if raw is None or raw.empty:
        return None
    out = pd.DataFrame({
        "PLAYER": raw["Player Name"],
        "STATUS": raw["Current Status"],
        "REASON": raw["Reason"],
        "TEAM": raw["Team"],
        "GAME": raw["Matchup"],
        # The PDF only prints the game date on the first row of each game, so
        # carry it down; any row still missing gets the report's own date.
        "DATE": (pd.to_datetime(raw["Game Date"], errors="coerce").ffill()
                 .fillna(pd.Timestamp(day)).dt.strftime("%m/%d/%Y")),
    })
    return out.dropna(subset=["PLAYER"])


def update_injury_reports(today=None):
    today = today or date.today()
    if os.path.exists(LIVE_REPORT_FILE):
        have = pd.read_csv(LIVE_REPORT_FILE)
        last = pd.to_datetime(have["DATE"], format="%m/%d/%Y").max().date()
        start = last + timedelta(days=1)
    else:
        have = pd.DataFrame(columns=COLUMNS)
        start = FIRST_LIVE_DAY

    new = []
    day = start
    while day <= today:
        if day.month not in (7, 8, 9):           # no NBA games in the off-season
            rows = report_for_day(day)
            if rows is not None:
                new.append(rows)
                print(f"  {day}: {len(rows)} rows")
        day += timedelta(days=1)

    if new:
        combined = pd.concat([have] + new, ignore_index=True).drop_duplicates()
        os.makedirs(os.path.dirname(LIVE_REPORT_FILE), exist_ok=True)
        combined.to_csv(LIVE_REPORT_FILE, index=False)
    print(f"Injury reports: {sum(len(n) for n in new):,} new rows ({start} to {today})")


if __name__ == "__main__":
    update_games()
    update_injury_reports()
