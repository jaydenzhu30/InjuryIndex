"""
Runs the whole data pipeline (load -> clean -> label -> features) and saves the
result to data/processed/model_table.pkl, so later stages can load it in seconds
instead of rebuilding it every time.

Run from the project folder:   python src/build_dataset.py
"""

import os

from features import FEATURES, add_all_features
from labels import build_labelled_games

OUTPUT = "data/processed/model_table.pkl"

if __name__ == "__main__":
    games, absences, onsets = build_labelled_games()
    games = add_all_features(games, absences, onsets)
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    games.to_pickle(OUTPUT)

    print(f"\nSaved {len(games):,} rows to {OUTPUT}")
    missing = [f for f in FEATURES if f not in games.columns]
    if missing:
        print(f"Features not built yet: {missing}")
    present = [f for f in FEATURES if f in games.columns]
    print("\nFeature summary (recent seasons):")
    print(games.loc[games["season"] >= 2015, present].describe().T[["mean", "min", "max"]].round(2).to_string())
