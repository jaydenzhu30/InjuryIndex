"""
Loading the injury data and linking every record to a player ID.

There are two kinds of injury data:

1. Transaction logs (two files, 1951 to Jan 2025). One row per move:
   "placed on IL with sore left knee" (player leaves the lineup) or
   "activated from IL" (player comes back). Pairs of these give absence spells.

2. The official NBA injury report (data-956Jc.csv, Oct 2024 to Dec 2025).
   One row per player per game with a status (Out, Doubtful, Questionable...)
   and a reason (Injury/Illness, G League, Rest...).

None of the files have a player ID, only names. Names are not unique
(about 300 IDs share a full name), so each record is matched to a personId
using the name AND the team AND the season, and we record how confident
each match is in a `match_method` column.
"""

import os
import unicodedata

import pandas as pd

from data import load_games, season_start_year

TRANSACTION_FILES = [
    "data/raw/NBA Player Injury Stats(1951 - 2023).csv",
    "data/raw/injury_data.csv",
]
REPORT_FILE = "data/raw/data-956Jc.csv"
# Newer injury reports, downloaded daily by src/update_data.py (same columns as REPORT_FILE).
LIVE_REPORT_FILE = "data/live/injury_report_live.csv"

# Team nicknames in the transaction logs that are spelled differently in the game logs.
TEAM_FIXES = {"Blazers": "Trail Blazers", "Cavailers": "Cavaliers", "Sonics": "SuperSonics"}


# ─── Names ───────────────────────────────────────────────────────────────────

def name_key(name):
    """Simplify a name so different spellings of the same name match.

    "Luka Dončić" -> "luka doncic", "P.J. Tucker" -> "pj tucker",
    "Gary Trent Jr." -> "gary trent", "John Green (a)" -> "john green"
    """
    if pd.isna(name):
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))  # drop accents
    s = s.lower()
    s = pd.Series([s]).str.replace(r"\(.*?\)", " ", regex=True)[0]  # drop "(a)", "(Leon)"
    s = "".join(ch for ch in s if ch.isalpha() or ch == " ")  # drop . ' - etc.
    words = [w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv"}]
    return " ".join(words)


def flip_last_first(name):
    """The injury report writes "Achiuwa, Precious"; turn it into "Precious Achiuwa"."""
    if pd.isna(name) or "," not in name:
        return name
    last, first = name.split(",", 1)
    return f"{first.strip()} {last.strip()}"


# ─── Matching names to personId ──────────────────────────────────────────────

def build_roster(games):
    """Every (player, name, team, season) combination seen in the game logs."""
    roster = games[["personId", "firstName", "lastName", "season",
                    "playerteamCity", "playerteamName"]].drop_duplicates()
    roster["name_key"] = (roster["firstName"] + " " + roster["lastName"]).map(name_key)
    roster["team_nick"] = roster["playerteamName"]
    roster["team_full"] = roster["playerteamCity"] + " " + roster["playerteamName"]
    return roster


def match_to_person_id(records, roster, team_col):
    """Add `personId` and `match_method` to `records`.

    `records` needs columns: rec_id, name_keys (a list of possible names),
    season, and `team_col` (the team, in the same format as roster[team_col]).

    Tries the strictest rule first and only falls back if it doesn't give
    exactly one player:
      1. same name + same team + same season
      2. same name + same season (any team)
      3. same name + season within 1 year (e.g. hurt all season, no games)
      4. same name, any season, but only one player has ever had that name
    Records that still match 0 or 2+ players are left unmatched (personId NaN).
    """
    # One row per (record, possible name), because of aliases like "A / B".
    long = records[["rec_id", "name_keys", "season", team_col]].explode("name_keys")
    long = long.rename(columns={"name_keys": "name_key"})
    ros = roster[["personId", "name_key", "season", team_col]].drop_duplicates()

    def unique_hits(candidates):
        """Keep only records whose candidates are exactly one personId."""
        n = candidates.groupby("rec_id")["personId"].nunique()
        ok = n[n == 1].index
        return candidates[candidates["rec_id"].isin(ok)].groupby("rec_id")["personId"].first()

    rules = [
        ("name+team+season", long.merge(ros, on=["name_key", "season", team_col])),
        ("name+season", long.merge(ros.drop(columns=team_col), on=["name_key", "season"])),
    ]

    # Rule 3: shift the roster season by -1, 0, +1 and match on that.
    near = pd.concat([ros.drop(columns=team_col).assign(season=ros["season"] + d) for d in (-1, 0, 1)])
    rules.append(("name+nearby season", long.merge(near, on=["name_key", "season"])))

    # Rule 4: names that only ever belonged to one player.
    one_person_names = ros.groupby("name_key")["personId"].nunique()
    one_person_names = one_person_names[one_person_names == 1].index
    only = ros[ros["name_key"].isin(one_person_names)][["personId", "name_key"]].drop_duplicates()
    rules.append(("unique name", long.merge(only, on="name_key")))

    records = records.copy()
    records["personId"] = pd.NA
    records["match_method"] = "unmatched"
    for method, candidates in rules:
        still_open = records["personId"].isna()
        hits = unique_hits(candidates[candidates["rec_id"].isin(records.loc[still_open, "rec_id"])])
        found = still_open & records["rec_id"].isin(hits.index)
        records.loc[found, "personId"] = records.loc[found, "rec_id"].map(hits)
        records.loc[found, "match_method"] = method

    records["personId"] = records["personId"].astype("Int64")  # whole numbers that allow missing
    return records.drop(columns=["rec_id", "name_keys"])


# ─── Loaders ─────────────────────────────────────────────────────────────────

def load_transactions(roster):
    """Both transaction logs, combined, de-duplicated and matched to personId."""
    frames = []
    for path in TRANSACTION_FILES:
        df = pd.read_csv(path)
        frames.append(df[["Date", "Team", "Acquired", "Relinquished", "Notes"]])
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates()  # the two files overlap for 2016-2023

    # "Relinquished" = player leaves the lineup (placed on IL);
    # "Acquired" = player comes back (activated from IL).
    df["event"] = df["Relinquished"].notna().map({True: "placed", False: "activated"})
    df["player_name"] = df["Relinquished"].fillna(df["Acquired"]).str.strip()
    df = df.dropna(subset=["player_name", "Date"])

    df["date"] = pd.to_datetime(df["Date"])
    df["season"] = season_start_year(df["date"])
    df["team_nick"] = df["Team"].replace(TEAM_FIXES)
    df["notes"] = df["Notes"].fillna("")
    df["name_keys"] = df["player_name"].str.split("/").map(lambda names: [name_key(n) for n in names])
    df["rec_id"] = range(len(df))

    df = df[["rec_id", "date", "season", "team_nick", "player_name", "name_keys", "event", "notes"]]
    df = match_to_person_id(df, roster, "team_nick")
    return df.sort_values(["personId", "date"]).reset_index(drop=True)


def load_injury_report(roster):
    """The official NBA injury report, matched to personId."""
    frames = [pd.read_csv(REPORT_FILE, encoding="utf-8-sig")]  # utf-8-sig removes a hidden character at the start
    if os.path.exists(LIVE_REPORT_FILE):
        frames.append(pd.read_csv(LIVE_REPORT_FILE))
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["PLAYER", "DATE", "STATUS"])
    df["player_name"] = df["PLAYER"].map(flip_last_first)
    df["date"] = pd.to_datetime(df["DATE"], format="%m/%d/%Y", errors="coerce")
    df = df.dropna(subset=["date"]).copy()   # rows with no usable date can't be placed in time
    df["season"] = season_start_year(df["date"])
    df["team_full"] = df["TEAM"]
    df["status"] = df["STATUS"]

    # "Injury/Illness - Left Hamstring; Strained" -> category "Injury/Illness",
    # detail "Left Hamstring; Strained"
    parts = df["REASON"].fillna("").str.split(" - ", n=1, expand=True)
    df["reason_category"] = parts[0].str.strip()
    df["reason_detail"] = parts[1].fillna("").str.strip()

    df["name_keys"] = df["player_name"].map(lambda n: [name_key(n)])
    df["rec_id"] = range(len(df))
    df = df[["rec_id", "date", "season", "team_full", "player_name", "name_keys",
             "status", "reason_category", "reason_detail"]]
    df = match_to_person_id(df, roster, "team_full")
    return df.sort_values(["personId", "date"]).reset_index(drop=True)


def match_report(df, label):
    """Print how many records were matched, and by which rule."""
    print(f"\n{label}: {len(df):,} records")
    print((df["match_method"].value_counts(normalize=True) * 100).round(1).to_string())


if __name__ == "__main__":
    games = load_games()
    roster = build_roster(games)

    transactions = load_transactions(roster)
    match_report(transactions, "Transactions")
    modern = transactions[transactions["season"] >= 2010]
    match_report(modern, "Transactions, 2010 onwards")

    report = load_injury_report(roster)
    match_report(report, "Injury report")

    print("\nExamples of unmatched names (modern era):")
    print(modern.loc[modern["match_method"] == "unmatched", "player_name"].value_counts().head(15).to_string())
