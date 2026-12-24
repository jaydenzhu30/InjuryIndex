"""
Stage 6: calibration. When the model says 8%, it should happen about 8% of the time.

Two fixes, both tested with walk-forward (no peeking at the season being scored):

1. SHAPE (Platt scaling). The raw model is a little overconfident at the extremes.
   We fit   calibrated = sigmoid(a * logit(raw) + b)   on the model's out-of-sample
   predictions from PREVIOUS seasons. a < 1 pulls extreme predictions back in.

2. LEVEL (in-season Bayesian updating). Each season's overall injury rate shifts in
   ways the past can't predict. As the season goes on, we blend the model's rate
   with the rate actually observed so far, weighted by how much evidence there is:

       corrected rate = (injuries so far + k * model's rate) / (games so far + k)

   k = how many games' worth of trust the model starts with. Early in the season
   the model dominates; later the observed rate does. k is chosen on the
   validation seasons, never the test seasons.

   On any day we only use games whose 7-day window has already CLOSED, otherwise
   we'd be using injuries that haven't happened yet.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from evaluate import TARGET, TEST_SEASONS, VALIDATION_SEASONS, load_model_table, recency_weights, score
from labels import WINDOW_DAYS
from models import ALL_FEATURES, logistic

HALF_LIFE = 0.5                # chosen in Stage 5
FIRST_OOS_SEASON = 2013        # out-of-sample predictions start here (3 seasons of training)
K_GRID = [250, 1000, 4000, 16000, None]   # None = never update (model level only)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def out_of_sample_predictions(df):
    """Walk-forward predictions for every season from FIRST_OOS_SEASON on:
    each season is predicted by a model trained only on earlier seasons."""
    parts = []
    for season in range(FIRST_OOS_SEASON, max(TEST_SEASONS) + 1):
        train, test = df[df["season"] < season], df[df["season"] == season]
        p = logistic(ALL_FEATURES)(train, test, recency_weights(train["season"], season, HALF_LIFE))
        parts.append(pd.DataFrame({"season": season, "day": test["day"].values,
                                   "personId": test["personId"].values,
                                   "y": test[TARGET].values, "raw": p}))
    return pd.concat(parts, ignore_index=True)


def add_shape_calibration(oos):
    """Platt scaling, fitted for each season on all EARLIER seasons' predictions."""
    oos = oos.copy()
    oos["shape"] = oos["raw"]
    for season in sorted(oos["season"].unique())[1:]:
        past = oos[oos["season"] < season]
        platt = LogisticRegression(C=1e6).fit(logit(past["raw"]).to_frame(), past["y"])
        now = oos["season"] == season
        oos.loc[now, "shape"] = platt.predict_proba(logit(oos.loc[now, "raw"]).to_frame())[:, 1]
    return oos


def in_season_update(season_df, k, col="shape"):
    """Shift one season's predictions towards the rate observed so far.

    For a game on day d, 'known' games are those on or before d - 8 days
    (their 7-day window has closed by day d)."""
    if k is None:
        return season_df[col].to_numpy()
    daily = season_df.groupby("day").agg(n=("y", "size"), injuries=("y", "sum"), pred=(col, "sum"))
    cum = daily.cumsum()
    lag = pd.Timedelta(days=WINDOW_DAYS + 1)
    # cumulative totals of known games, as of each game day
    known = cum.reindex(daily.index - lag, method="ffill").fillna(0)
    known.index = daily.index
    n, obs, pred = known["n"], known["injuries"], known["pred"]
    model_rate = (pred / n).where(n > 0)
    corrected = (obs + k * model_rate) / (n + k)
    shift = (logit(corrected) - logit(model_rate)).fillna(0)   # no known games yet: no shift
    return sigmoid(logit(season_df[col].to_numpy()) + season_df["day"].map(shift).to_numpy())


def apply_updates(oos, k):
    out = pd.Series(index=oos.index, dtype=float)
    for season, part in oos.groupby("season"):
        out.loc[part.index] = in_season_update(part, k)
    return out


def average_score(oos, col, seasons):
    sub = oos[oos["season"].isin(seasons)]
    return pd.DataFrame([score(g["y"], g[col]) for _, g in sub.groupby("season")]).mean()


def by_season(oos, col, seasons):
    sub = oos[oos["season"].isin(seasons)]
    return sub.groupby("season").agg(predicted=(col, "mean"), actual=("y", "mean"))


if __name__ == "__main__":
    df = load_model_table()
    oos = add_shape_calibration(out_of_sample_predictions(df))

    print("Choosing k on validation seasons 2016-2018:")
    val_scores = {}
    for k in K_GRID:
        oos[f"k={k}"] = apply_updates(oos, k)
        val_scores[k] = average_score(oos, f"k={k}", VALIDATION_SEASONS)["log_loss"]
        print(f"   k = {str(k):>6}: validation log loss {val_scores[k]:.5f}")
    best_k = min(val_scores, key=val_scores.get)
    oos["final"] = oos[f"k={best_k}"]
    print(f"   -> chosen k = {best_k}")

    print("\nTEST seasons 2019-2025 (average):")
    table = {name: average_score(oos, col, TEST_SEASONS)[["log_loss", "brier", "auc"]]
             for name, col in [("raw model", "raw"), ("+ shape fix", "shape"),
                               (f"+ shape fix + in-season update (k={best_k})", "final")]}
    print(pd.DataFrame(table).T.round(5).to_string())

    print("\nPredicted vs actual injury rate by test season:")
    print(pd.concat({"raw": by_season(oos, "raw", TEST_SEASONS),
                     "final": by_season(oos, "final", TEST_SEASONS)}, axis=1).round(4).to_string())

    print("\nReliability (test seasons, final), 10 groups by predicted risk:")
    test = oos[oos["season"].isin(TEST_SEASONS)].copy()
    test["group"] = pd.qcut(test["final"], 10, labels=False)
    print(test.groupby("group").agg(predicted=("final", "mean"), actual=("y", "mean")).round(4).T.to_string())
