"""
Stage 8 setup: the fair values the mock props market trades on.

The contract: "Player misses a game through injury in the next 7 days", paying $1
if yes and $0 if no. Its fair price is exactly our model's probability, so the
market needs the model's calibrated prediction for every past player-game, made
WITHOUT seeing that season (walk-forward), plus what actually happened.

This reuses Stage 6 exactly: walk-forward model -> Platt shape fix -> in-season
update with K = 1000. Result: data/processed/market_predictions.pkl with one row
per player-game:

    season, day, personId, fair (calibrated probability), y (1 = injured, 0 = not)

Run from the project folder:   python src/market_data.py     (a few minutes)
"""

import os

from calibrate import add_shape_calibration, apply_updates, out_of_sample_predictions
from evaluate import load_model_table

K = 1000                                   # chosen in Stage 6
OUTPUT = "data/processed/market_predictions.pkl"

if __name__ == "__main__":
    oos = add_shape_calibration(out_of_sample_predictions(load_model_table()))
    oos["fair"] = apply_updates(oos, K)
    out = oos[["season", "day", "personId", "fair", "y"]].dropna(subset=["y"])
    out["y"] = out["y"].astype(int)

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    out.to_pickle(OUTPUT)
    print(f"Saved {len(out):,} player-games to {OUTPUT}")
    print(out.groupby("season").agg(games=("y", "size"), avg_fair=("fair", "mean"),
                                    injury_rate=("y", "mean")).round(4).to_string())
