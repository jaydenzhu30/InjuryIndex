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

from evaluate import (TARGET, TEST_SEASONS, injury_history_only, load_model_table,
                      recency_weights, walk_forward)

FEATURE_GROUPS = {
    "schedule": ["days_rest", "is_b2b", "games_last_7d"],
    "workload": ["mins_avg_3", "mins_avg_7", "mins_avg_15", "mins_7d", "mins_28d", "acwr"],
    "player": ["age", "career_games"],
    "injury history": ["injuries_365d", "injuries_career", "days_since_injury", "games_since_absence"],
    "context": ["is_playoffs", "home"],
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


def boosting(features):
    """Gradient-boosted trees: many small decision trees, each fixing the last one's
    mistakes. Can learn curves and interactions a logistic regression can't.
    Handles missing values by itself."""
    def fit_predict(train, test, weights):
        model = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
            min_samples_leaf=200, l2_regularization=1.0, random_state=0)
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
    table = {}

    table["injury history only (baseline)"] = headline(walk_forward(df, injury_history_only, half_life=2))

    # 1. Recency weighting: which half-life works best?
    print("1. Logistic regression, all features, different recency half-lives")
    for hl in (None, 4, 2, 1, 0.5):
        r = headline(walk_forward(df, logistic(ALL_FEATURES), half_life=hl))
        table[f"logistic, half-life {hl}"] = r
        print(f"   half-life {str(hl):>4}: log loss {r['log_loss']:.4f}  AUC {r['auc']:.3f}")
    best_hl = min((None, 4, 2, 1, 0.5), key=lambda h: table[f"logistic, half-life {h}"]["log_loss"])
    print(f"   -> best half-life: {best_hl}")

    # 2. Gradient boosting with the best half-life
    table[f"boosting, half-life {best_hl}"] = headline(walk_forward(df, boosting(ALL_FEATURES), half_life=best_hl))

    print("\nSummary (average over test seasons 2019-2025):")
    print(pd.DataFrame(table).T.round(4).to_string())

    # 3. Ablation: drop each feature group from the logistic model
    print("\n3. Ablation: log loss change when a group is REMOVED (positive = the group helps)")
    full = table[f"logistic, half-life {best_hl}"]["log_loss"]
    for group, cols in FEATURE_GROUPS.items():
        kept = [f for f in ALL_FEATURES if f not in cols]
        r = headline(walk_forward(df, logistic(kept), half_life=best_hl))
        print(f"   without {group:<15} {r['log_loss'] - full:+.5f}")

    # 4. Is the best model's improvement over the baseline real?
    best_name = min(table, key=lambda k: table[k]["log_loss"])
    best_fn = boosting(ALL_FEATURES) if best_name.startswith("boosting") else logistic(ALL_FEATURES)
    a = pooled_predictions(df, best_fn, best_hl)
    b = pooled_predictions(df, injury_history_only, best_hl)
    mean_diff, (lo, hi) = bootstrap_improvement(a, b)
    print(f"\n4. {best_name} vs injury-history baseline")
    print(f"   log loss improvement {mean_diff:.5f}, 95% interval [{lo:.5f}, {hi:.5f}]")
    print("   (interval entirely above 0 = the improvement is very unlikely to be luck)")
