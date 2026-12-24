"""
Stage 5: the real models, compared honestly against the baselines.

Every experiment uses the same walk-forward test from evaluate.py, and is judged
mainly on LOG LOSS (lower is better), because the site shows a % and the Stage 8
market prices from it, so the size of the probability has to be right.

Experiments:
  1. Logistic regression on all features, with different recency half-lives.
  2. Gradient boosting (a more flexible ML model) with the best half-life.
  3. Ablation: drop one feature group at a time, to see which groups actually help.
  4. A bootstrap confidence interval for "does the best model really beat the
     injury-history baseline, or could it be luck?"
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import (TARGET, TEST_SEASONS, VALIDATION_SEASONS, injury_history_only,
                      load_model_table, recency_weights, walk_forward)

FEATURE_GROUPS = {
    "schedule": ["days_rest", "is_b2b", "games_last_7d"],
    "workload": ["mins_avg_3", "mins_avg_7", "mins_avg_15", "mins_7d", "mins_28d", "acwr"],
    "player": ["age", "career_games"],
    "injury history": ["injuries_365d", "injuries_career", "days_since_injury", "games_since_absence"],
    "context": ["home"],
}
# `season` is deliberately left out: a model can't learn anything about a future
# season from its number. Changes in the overall injury level are handled by
# recency weighting instead.
ALL_FEATURES = [f for group in FEATURE_GROUPS.values() for f in group]


def prepare(df, features):
    """Model inputs. Two features are NaN when a player has never been injured;
    we cap them (a 3,000-day gap means the same as a 1,000-day one) and add a
    yes/no column so the model knows 'never injured' apart from 'long ago'."""
    X = df[features].copy()
    if "days_since_injury" in features:
        X["never_injured"] = df["days_since_injury"].isna().astype(int)
        X["days_since_injury"] = df["days_since_injury"].clip(upper=1000)
    if "games_since_absence" in features:
        X["games_since_absence"] = df["games_since_absence"].clip(upper=200)
    return X


def logistic(features, C=1.0):
    """Logistic regression. The imputer fills any remaining gaps with the TRAINING
    median (fitted inside the pipeline, so test data never leaks into it), and the
    scaler puts every feature on the same scale so the coefficients are comparable."""
    def fit_predict(train, test, weights):
        model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                              LogisticRegression(C=C, max_iter=2000))
        model.fit(prepare(train, features), train[TARGET], logisticregression__sample_weight=weights)
        return model.predict_proba(prepare(test, features))[:, 1]
    return fit_predict


BOOSTING_SETTINGS = [
    # (learning rate, leaves per tree, min games per leaf, number of trees)
    (0.05, 15, 200, 300),
    (0.03, 7, 1000, 300),
    (0.03, 4, 2000, 400),
    (0.1, 31, 500, 100),
]


def boosting(features, settings=BOOSTING_SETTINGS[0]):
    """Gradient-boosted trees: many small decision trees, each fixing the last one's
    mistakes. Can learn curves and interactions a logistic regression can't.
    Handles missing values by itself. Smaller trees and bigger leaves = less
    flexible = less overfitting."""
    lr, leaves, min_leaf, n_trees = settings

    def fit_predict(train, test, weights):
        model = HistGradientBoostingClassifier(
            max_iter=n_trees, learning_rate=lr, max_leaf_nodes=leaves,
            min_samples_leaf=min_leaf, l2_regularization=1.0, random_state=0)
        model.fit(prepare(train, features), train[TARGET], sample_weight=weights)
        return model.predict_proba(prepare(test, features))[:, 1]
    return fit_predict


def pooled_predictions(df, fit_predict, half_life):
    """Every test-season prediction in one table (for the bootstrap)."""
    parts = []
    for season in TEST_SEASONS:
        train, test = df[df["season"] < season], df[df["season"] == season]
        p = fit_predict(train, test, recency_weights(train["season"], season, half_life))
        parts.append(pd.DataFrame({"personId": test["personId"].values,
                                   "y": test[TARGET].values, "p": p}))
    return pd.concat(parts, ignore_index=True)


def game_log_loss(y, p):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def bootstrap_improvement(a, b, n_boot=1000, seed=0):
    """95% interval for (log loss of b) - (log loss of a); positive = model a is better.

    Games by the same player are related, so we resample PLAYERS, not games
    (a 'cluster bootstrap'). Resampling single games would make us overconfident.
    """
    diff = game_log_loss(b["y"].values, b["p"].values) - game_log_loss(a["y"].values, a["p"].values)
    per_player = pd.DataFrame({"pid": a["personId"].values, "d": diff}).groupby("pid")["d"].agg(["sum", "count"])
    sums, counts = per_player["sum"].values, per_player["count"].values
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(sums), len(sums))
        stats.append(sums[pick].sum() / counts[pick].sum())
    return diff.mean(), np.percentile(stats, [2.5, 97.5])


def headline(results):
    return results[["log_loss", "brier", "auc"]].mean()


if __name__ == "__main__":
    df = load_model_table()
    print(f"{len(df):,} labelled regular-season games")
    val = dict(test_seasons=VALIDATION_SEASONS)

    # 1. Choose the recency half-life on the VALIDATION seasons
    print("\n1. Logistic regression: half-life chosen on validation seasons 2016-2018")
    half_lives = (None, 4, 2, 1, 0.5)
    val_scores = {hl: headline(walk_forward(df, logistic(ALL_FEATURES), hl, **val))["log_loss"]
                  for hl in half_lives}
    for hl, ll in val_scores.items():
        print(f"   half-life {str(hl):>4}: validation log loss {ll:.4f}")
    best_hl = min(val_scores, key=val_scores.get)
    print(f"   -> chosen half-life: {best_hl}")

    # 2. Tune gradient boosting on the VALIDATION seasons too (a fair rematch)
    print("\n2. Gradient boosting: settings chosen on validation seasons")
    boost_scores = {s: headline(walk_forward(df, boosting(ALL_FEATURES, s), best_hl, **val))["log_loss"]
                    for s in BOOSTING_SETTINGS}
    for s, ll in boost_scores.items():
        print(f"   {s}: validation log loss {ll:.4f}")
    best_boost = min(boost_scores, key=boost_scores.get)

    # 3. Final scores on the TEST seasons (looked at once, after all choices are made)
    candidates = {
        "base rate": (lambda tr, te, w: np.full(len(te), np.average(tr[TARGET], weights=w)), best_hl),
        "injury history only": (injury_history_only, best_hl),
        "logistic, no recency weighting": (logistic(ALL_FEATURES), None),
        f"logistic, half-life {best_hl}": (logistic(ALL_FEATURES), best_hl),
        "boosting (tuned)": (boosting(ALL_FEATURES, best_boost), best_hl),
    }
    table = {name: headline(walk_forward(df, fn, hl)) for name, (fn, hl) in candidates.items()}
    print("\n3. TEST seasons 2019-2025 (average):")
    print(pd.DataFrame(table).T.round(4).to_string())

    # 4. Ablation on the test seasons
    print("\n4. Ablation: log loss change when a group is REMOVED (positive = the group helps)")
    full = table[f"logistic, half-life {best_hl}"]["log_loss"]
    for group, cols in FEATURE_GROUPS.items():
        kept = [f for f in ALL_FEATURES if f not in cols]
        r = headline(walk_forward(df, logistic(kept), best_hl))
        print(f"   without {group:<15} {r['log_loss'] - full:+.5f}")

    # 5. Is the best model's improvement over the baseline real?
    best_name = min((k for k in table if k not in ("base rate", "injury history only")),
                    key=lambda k: table[k]["log_loss"])
    best_fn, hl = candidates[best_name]
    a = pooled_predictions(df, best_fn, hl)
    b = pooled_predictions(df, injury_history_only, best_hl)
    mean_diff, (lo, hi) = bootstrap_improvement(a, b)
    print(f"\n5. {best_name} vs injury-history baseline")
    print(f"   log loss improvement {mean_diff:.5f}, 95% interval [{lo:.5f}, {hi:.5f}]")
    print("   (interval entirely above 0 = the improvement is very unlikely to be luck)")
