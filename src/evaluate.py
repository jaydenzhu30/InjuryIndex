"""
Stage 4: an honest way to test models.

WALK-FORWARD TESTING
For each test season S (2019, 2020, ... 2025):
    train on every season BEFORE S  ->  predict season S  ->  score the predictions
That's exactly how the model would be used for real: it only ever predicts
seasons it has never seen. Never shuffle games randomly between train and test:
neighbouring games are almost identical, so a random split leaks the answers.

RECENCY WEIGHTING
Older seasons can count for less than recent ones. With a half-life of H seasons,
a game H seasons older than the most recent training season counts half as much.
half_life=None means every season counts equally. Which is best is decided by the
walk-forward results, not by guessing.

Any model is a function  fit_predict(train, test, weights) -> probabilities for test,
so baselines and real models are scored by exactly the same code.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

MODEL_TABLE = "data/processed/model_table.pkl"
TARGET = "injury_next_7d"
FIRST_SEASON = 2010          # injury records are patchy before this
# Settings (recency half-life, model tuning) are CHOSEN on the validation seasons,
# and the final score is REPORTED on the test seasons. Choosing settings by looking
# at the test seasons would quietly overfit to them ("data snooping").
VALIDATION_SEASONS = range(2016, 2019)
TEST_SEASONS = range(2019, 2026)
# Playoff injuries are barely recorded in the transaction logs (IL moves almost stop
# after April), so playoff labels are unreliable. The model covers the regular season.
GAME_TYPES = ["Regular Season", "NBA Cup"]


def load_model_table(path=MODEL_TABLE):
    """Only labelled regular-season games, from seasons with decent injury coverage."""
    df = pd.read_pickle(path)
    df = df[(df["season"] >= FIRST_SEASON) & df[TARGET].notna() & df["gameType"].isin(GAME_TYPES)]
    return df.reset_index(drop=True)


def recency_weights(seasons, test_season, half_life):
    """Weight for each training row: 1 for last season, halving every `half_life` seasons."""
    if half_life is None:
        return np.ones(len(seasons))
    age = (test_season - 1) - seasons.to_numpy()      # 0 for the most recent training season
    return 0.5 ** (age / half_life)


def score(y, p):
    """The three numbers every model gets judged on.

    log_loss : how surprised the model was by what happened (lower is better).
               Punishes confident wrong predictions very hard.
    brier    : average squared gap between probability and outcome (lower is better).
    auc      : ranking only. Chance a random injured game was given a higher
               probability than a random healthy one (0.5 = coin flip, 1 = perfect).
               Says nothing about whether the probabilities are the right SIZE.
    """
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "auc": roc_auc_score(y, p),
        "mean_pred": float(np.mean(p)),
        "actual_rate": float(np.mean(y)),
    }


def walk_forward(df, fit_predict, half_life=None, test_seasons=TEST_SEASONS):
    """Score a model on each test season in turn. Returns one row per season."""
    rows = []
    for season in test_seasons:
        train = df[df["season"] < season]
        test = df[df["season"] == season]
        weights = recency_weights(train["season"], season, half_life)
        p = fit_predict(train, test, weights)
        rows.append({"season": season, "n_test": len(test), **score(test[TARGET], p)})
    return pd.DataFrame(rows).set_index("season")


# ─── Baselines: the simplest models a real model has to beat ─────────────────

def base_rate(train, test, weights):
    """Predict the (weighted) average injury rate of the training data for everyone."""
    rate = np.average(train[TARGET], weights=weights)
    return np.full(len(test), rate)


def last_season_rate(train, test, weights):
    """Predict last season's average injury rate for everyone."""
    last = train[train["season"] == train["season"].max()]
    return np.full(len(test), last[TARGET].mean())


def injury_history_only(train, test, weights):
    """Logistic regression on one feature: injuries in the past 365 days."""
    cols = ["injuries_365d"]
    model = LogisticRegression()
    model.fit(train[cols], train[TARGET], sample_weight=weights)
    return model.predict_proba(test[cols])[:, 1]


BASELINES = {
    "base rate": base_rate,
    "last season's rate": last_season_rate,
    "injury history only": injury_history_only,
}


def summarise(results):
    """Average each metric over the test seasons, one row per model."""
    return pd.DataFrame({name: r[["log_loss", "brier", "auc"]].mean() for name, r in results.items()}).T


if __name__ == "__main__":
    df = load_model_table()
    print(f"{len(df):,} labelled games, seasons {df['season'].min()}-{df['season'].max()}")

    results = {}
    for name, fn in BASELINES.items():
        results[name] = walk_forward(df, fn)
        print(f"\n{name}:")
        print(results[name].round(4).to_string())

    print("\nAverage over test seasons:")
    print(summarise(results).round(4).to_string())
