"""
Stage 7: turn the model into the data file the website reads (site/data/players.json).

Steps:
  1. Train the chosen model (logistic regression, recency half-life 0.5) on every
     labelled season.
  2. Calibrate it: Platt scaling fitted on out-of-sample predictions, then the
     in-season level update using this season's games whose 7-day window has closed.
  3. Score each current player's most recent game.
  4. For each player, explain the number: which features push their risk up or down
     compared with an average player (coefficient x standardised value).

Run from the project folder:   python src/export.py
"""

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from calibrate import (HALF_LIFE, add_shape_calibration, in_season_update, logit,
                       out_of_sample_predictions, sigmoid)
from evaluate import GAME_TYPES, TARGET, load_model_table, recency_weights
from injuries import build_roster, load_injury_report, load_transactions
from models import ALL_FEATURES, prepare

MODEL_TABLE = "data/processed/model_table.pkl"
OUTPUT = "site/data/players.json"
RISK_LOG = "data/live/risk_log.csv"   # every number the site has shown, one row per player per day
K = 1000                      # in-season update strength, chosen in Stage 6
MIN_GAMES_THIS_SEASON = 5

# Plain-English names for the "what's driving this" list on the site.
FEATURE_LABELS = {
    "days_rest": "days of rest", "is_b2b": "back-to-back", "games_last_7d": "games in last 7 days",
    "mins_avg_3": "minutes, last 3 games", "mins_avg_7": "minutes, last 7 games",
    "mins_avg_15": "minutes, last 15 games", "mins_7d": "minutes, last 7 days",
    "mins_28d": "minutes, last 28 days", "acwr": "workload spike (7 vs 28 days)",
    "age": "age", "career_games": "career games",
    "injuries_365d": "injuries, past year", "injuries_career": "career injuries",
    "days_since_injury": "days since last injury", "games_since_absence": "games since returning",
    "never_injured": "no injury on record", "home": "home game",
}


def fit_final_model(df):
    """Fit on every labelled season, weighting recent seasons more."""
    last = df["season"].max()
    weights = recency_weights(df["season"], last + 1, HALF_LIFE)
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(max_iter=2000))
    model.fit(prepare(df, ALL_FEATURES), df[TARGET],
              logisticregression__sample_weight=weights)
    return model


def platt_from_history(df):
    """Platt scaling fitted on all out-of-sample predictions we have."""
    oos = out_of_sample_predictions(df)
    platt = LogisticRegression(C=1e6).fit(logit(oos["raw"]).to_frame(), oos["y"])
    return platt


def contributions(model, X_row):
    """How much each feature moves this player's log-odds vs an average player."""
    imputer, scaler, lr = model.steps[0][1], model.steps[1][1], model.steps[2][1]
    z = scaler.transform(imputer.transform(X_row))[0]
    return dict(zip(X_row.columns, lr.coef_[0] * z))


def recent_injuries(person_id, transactions, report, n=5):
    tx = transactions[(transactions["personId"] == person_id) & (transactions["event"] == "placed")]
    rp = report[(report["personId"] == person_id) & (report["status"] == "Out")
                & (report["reason_category"] == "Injury/Illness")]
    rows = [(d, n_.replace("placed on IL", "").replace("with", "").strip(" ;-") or "Injury")
            for d, n_ in zip(tx["date"], tx["notes"])]
    rows += [(d, det) for d, det in zip(rp["date"], rp["reason_detail"])]
    rows.sort(key=lambda r: r[0], reverse=True)
    seen, out = set(), []
    for d, desc in rows:                      # one entry per distinct description
        key = desc.lower()[:30]
        if key in seen:
            continue
        seen.add(key)
        out.append({"date": d.strftime("%Y-%m-%d"), "desc": desc[:100]})
        if len(out) == n:
            break
    return out


def update_risk_log(latest, data_through):
    """Append today's risk for every player to the log and return the whole log.
    Keyed by (personId, game_date): a re-run on the same data replaces, never duplicates."""
    today = pd.DataFrame({
        "as_of": data_through.strftime("%Y-%m-%d"),
        "personId": latest["personId"].astype(int).values,
        "game_date": latest["date"].dt.strftime("%Y-%m-%d").values,
        "risk": (latest["risk"] * 100).round(1).values,
    })
    if os.path.exists(RISK_LOG):
        today = pd.concat([pd.read_csv(RISK_LOG), today], ignore_index=True)
    # keep the FIRST number shown for each game: later runs must not rewrite history
    log = today.drop_duplicates(["personId", "game_date"], keep="first")
    os.makedirs(os.path.dirname(RISK_LOG), exist_ok=True)
    log.to_csv(RISK_LOG, index=False)
    return log


def history_point(person_id, date, risk, mins, injured, logged):
    key = (int(person_id), date.strftime("%Y-%m-%d"))
    live = key in logged
    return {"date": key[1], "risk": float(logged[key]) if live else round(float(risk) * 100, 1),
            "live": live, "mins": round(float(mins)),
            "injured": None if pd.isna(injured) else int(injured)}


def current_status(person_id, last_game, report, data_end):
    """Latest injury-report status after the player's last game (within 3 days of the
    newest report), e.g. {"status": "Out", "date": ..., "reason": ...}, or None."""
    rp = report[(report["personId"] == person_id) & (report["date"] > last_game)
                & (report["date"] >= data_end - pd.Timedelta(days=3))
                & (report["reason_category"] == "Injury/Illness")]
    if rp.empty:
        return None
    r = rp.sort_values("date").iloc[-1]
    if r["status"] not in ("Out", "Doubtful", "Questionable"):
        return None
    return {"status": r["status"], "date": r["date"].strftime("%Y-%m-%d"),
            "reason": str(r["reason_detail"])[:60]}


def main():
    everything = pd.read_pickle(MODEL_TABLE)
    df = load_model_table()
    model = fit_final_model(df)
    platt = platt_from_history(df)

    def predict(rows):
        raw = model.predict_proba(prepare(rows, ALL_FEATURES))[:, 1]
        return platt.predict_proba(logit(raw).reshape(-1, 1))[:, 1]

    # In-season level: compare this season's closed-window games with the model.
    season = everything["season"].max()
    this_season = everything[(everything["season"] == season) & everything["gameType"].isin(GAME_TYPES)].copy()
    known = this_season[this_season[TARGET].notna()]
    shift = 0.0
    if len(known):
        model_rate = predict(known).mean()
        corrected = (known[TARGET].sum() + K * model_rate) / (len(known) + K)
        shift = float(logit(corrected) - logit(model_rate))

    # Each current player's most recent game.
    counts = this_season.groupby("personId").size()
    latest = (this_season[this_season["personId"].isin(counts[counts >= MIN_GAMES_THIS_SEASON].index)]
              .sort_values("date").groupby("personId").tail(1))
    risk = sigmoid(logit(predict(latest)) + shift)
    latest = latest.assign(risk=risk)

    roster = build_roster(everything)
    transactions, report = load_transactions(roster), load_injury_report(roster)
    league_rate = float(np.mean(risk))

    # Risk at every game this season for the chart on the site. Uses today's model and
    # today's in-season level, so it shows how the player's risk moved, not what the
    # site said on each of those days.
    season_rows = this_season[this_season["personId"].isin(latest["personId"])].sort_values("date").copy()
    season_rows["risk"] = sigmoid(logit(predict(season_rows)) + shift)

    # Record today's numbers before anything else, so the chart can show what the site
    # actually said on each day (a live track record), not just today's recalculation.
    log = update_risk_log(latest, this_season["date"].max())
    logged = {(int(r.personId), r.game_date): r.risk for r in log.itertuples()}

    players = []
    X_all = prepare(latest, ALL_FEATURES)
    for (_, row), (_, x) in zip(latest.iterrows(), X_all.iterrows()):
        contrib = contributions(model, x.to_frame().T)
        drivers = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:4]
        h = season_rows[season_rows["personId"] == row["personId"]]
        players.append({
            "id": int(row["personId"]),
            "name": f"{row['firstName']} {row['lastName']}",
            "team": f"{row['playerteamCity']} {row['playerteamName']}",
            "age": None if pd.isna(row["age"]) else round(float(row["age"]), 1),
            "risk": round(float(row["risk"]) * 100, 1),
            "percentile": None,  # filled below
            "last_game": row["date"].strftime("%Y-%m-%d"),
            "mins_avg_7": round(float(row["mins_avg_7"]), 1),
            "days_rest": None if pd.isna(row["days_rest"]) else int(row["days_rest"]),
            "injuries_365d": int(row["injuries_365d"]),
            "drivers": [{"feature": FEATURE_LABELS.get(f, f), "effect": round(float(v), 3)} for f, v in drivers],
            # one point per game: date, risk %, minutes played, and whether a new injury
            # absence began within 7 days (1 / 0, or None while that window is still open)
            # live = True: the risk the site really showed after that game (from the log);
            # live = False: recalculated with today's model (games before logging began).
            "risk_history": [history_point(row["personId"], d, r, m, y, logged)
                             for d, r, m, y in zip(h["date"], h["risk"], h["minutes"], h[TARGET])],
            "injuries": recent_injuries(row["personId"], transactions, report),
            "status": current_status(row["personId"], row["date"], report, report["date"].max()),
        })

    ranks = pd.Series([p["risk"] for p in players]).rank(pct=True)
    for p, r in zip(players, ranks):
        p["percentile"] = int(round(r * 100))
    players.sort(key=lambda p: -p["risk"])

    out = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_through": this_season["date"].max().strftime("%Y-%m-%d"),
        "season": f"{season}-{str(season + 1)[-2:]}",
        "window_days": 7,
        "league_average_risk": round(league_rate * 100, 1),
        "in_season_shift": round(shift, 3),
        "players": players,
    }
    os.makedirs("site/data", exist_ok=True)
    with open(OUTPUT, "w") as f:
        json.dump(out, f, indent=1)
    print(f"Exported {len(players)} players to {OUTPUT} (league average {out['league_average_risk']}%)")
    for p in players[:8]:
        print(f"  {p['risk']:>5.1f}%  {p['name']:<26} {p['team']}  drivers: {[d['feature'] for d in p['drivers'][:2]]}")


if __name__ == "__main__":
    main()
