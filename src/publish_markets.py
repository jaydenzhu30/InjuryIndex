"""
Daily job step: publish today's prices to the play-money market (Supabase) and pay out
contracts whose result is now known.

Every market is dated by the day it opens (the day after the data ends), because the model
reprices from that day: "Over 21.5 games missed" bought on 28 Dec means games missed from
28 Dec to the end of the season. Buying it again on 5 Jan is a different contract.

  1. OPEN   today's lines from site/data/lines.json.
  2. ROLL   yesterday's markets stop trading (positions stay), untraded ones are deleted.
  3. SETTLE 7-day markets once the injury data covers their whole window:
              YES wins if the player starts a new injury absence in [opened_on, opened_on + 7).
            Season markets once the season is over:
              games missed / new injuries in absences that start on or after opened_on.

Needs two GitHub secrets: SUPABASE_URL and SUPABASE_SERVICE_KEY. Without them it prints a
note and exits cleanly, so the rest of the daily job still runs.

Run from the project folder:   python src/publish_markets.py
"""

import json
import os
from datetime import date, timedelta

import pandas as pd
import requests

LINES = "site/data/lines.json"
DURATIONS = "data/processed/durations.pkl"
WINDOW_DAYS = 7


class Supabase:
    """The few PostgREST calls we need, with the service key (bypasses row-level security)."""

    def __init__(self, url, key):
        self.base = url.rstrip("/") + "/rest/v1"
        self.headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def get(self, table, params):
        rows, start = [], 0
        while True:                                   # PostgREST pages at 1,000 rows
            r = requests.get(f"{self.base}/{table}", params=params, timeout=60,
                             headers={**self.headers, "Range": f"{start}-{start + 999}"})
            r.raise_for_status()
            rows += r.json()
            if len(r.json()) < 1000:
                return rows
            start += 1000

    def upsert(self, table, rows):
        for i in range(0, len(rows), 500):
            r = requests.post(f"{self.base}/{table}", data=json.dumps(rows[i:i + 500]), timeout=60,
                              headers={**self.headers, "Prefer": "resolution=merge-duplicates,return=minimal"})
            r.raise_for_status()

    def rpc(self, fn, args):
        r = requests.post(f"{self.base}/rpc/{fn}", headers=self.headers, data=json.dumps(args), timeout=60)
        r.raise_for_status()
        return r.json()


def opening_day(lines):
    """Markets open the day after the data ends (the same date the website uses)."""
    return date.fromisoformat(lines["data_through"][:10]) + timedelta(days=1)


def todays_markets(lines):
    day = opening_day(lines)
    season = int(lines["season"][:4])
    rows = []
    for p in lines["players"]:
        base = {"player_id": p["id"], "player_name": p["name"], "team": p["team"],
                "status": "open", "outcome": None, "opened_on": day.isoformat()}
        y = p.get("injured_7d")
        if y:
            rows.append({**base, "id": f"7d-{p['id']}-{day}", "kind": "injured_7d", "line": None,
                         "fair": y["fair"], "bid": y.get("bid", max(0.1, y["ask"] - 6)), "ask": y["ask"],
                         "allow_no": False, "settles_on": str(day + timedelta(days=WINDOW_DAYS + 1))})
        for kind, prefix in [("games_missed", "gm"), ("new_injuries", "inj")]:
            for l in p[kind]["lines"]:
                rows.append({**base, "id": f"{prefix}-{season}-{day}-{p['id']}-{l['line']}", "kind": kind,
                             "line": l["line"], "fair": l["fair"], "bid": l["bid"], "ask": l["ask"],
                             "allow_no": True, "settles_on": None})
    return rows


def settle_seven_day(db, durations, covered_through):
    """7-day markets whose whole window is inside the injury data."""
    due = db.get("markets", {"select": "id,player_id,opened_on", "kind": "eq.injured_7d", "status": "neq.settled"})
    n = 0
    for m in due:
        start = pd.Timestamp(m["opened_on"])
        end = start + pd.Timedelta(days=WINDOW_DAYS)
        if end > covered_through + pd.Timedelta(days=1):
            continue                                  # window not fully covered yet
        hit = durations[(durations["personId"] == m["player_id"])
                        & (durations["onset"] >= start) & (durations["onset"] < end)]
        db.rpc("settle_market", {"p_market": m["id"], "p_outcome": int(len(hit) > 0)})
        n += 1
    return n


def settle_season(db, durations, season):
    """Season-long markets from a season that has finished."""
    due = db.get("markets", {"select": "id,kind,player_id,line,opened_on", "status": "neq.settled",
                             "kind": "in.(games_missed,new_injuries)",
                             "or": f"(id.like.gm-{season}-*,id.like.inj-{season}-*)"})
    for m in due:
        d = durations[(durations["personId"] == m["player_id"]) & (durations["season"] == season)
                      & (durations["onset"] >= pd.Timestamp(m["opened_on"]))]
        value = d["games_missed"].sum() if m["kind"] == "games_missed" else len(d)
        db.rpc("settle_market", {"p_market": m["id"], "p_outcome": int(value > float(m["line"]))})
    return len(due)


if __name__ == "__main__":
    url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_SERVICE_KEY")
    if not url or not key:
        print("SUPABASE_URL / SUPABASE_SERVICE_KEY not set: skipping the play-money market.")
        raise SystemExit(0)
    db = Supabase(url, key)
    lines = json.load(open(LINES))
    durations = pd.read_pickle(DURATIONS)

    rows = todays_markets(lines)
    db.upsert("markets", rows)
    removed = db.rpc("roll_markets", {"p_today": str(opening_day(lines))})
    print(f"Opened {len(rows)} markets for {opening_day(lines)}; removed {removed} untraded old ones")

    covered = pd.Timestamp(lines["data_through"][:10])
    print(f"Settled {settle_seven_day(db, durations, covered)} seven-day markets")
    season = int(lines["season"][:4])
    print(f"Settled {settle_season(db, durations, season - 1)} season markets from {season - 1}")
