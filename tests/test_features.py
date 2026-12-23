"""
Tests for the features, run with:   pytest

Each test builds a tiny, hand-made table where we know the right answer,
runs a feature function on it, and checks the result. The leakage tests
check the golden rule: changing TODAY's game must not change TODAY's features.
"""

import numpy as np
import pandas as pd

from features import add_days_rest, add_games_last_7d, add_workload


def tiny_games():
    """Two players. Player 1 plays Mon 1st, Tue 2nd, Fri 5th; player 2 plays Tue 2nd, Sat 20th."""
    df = pd.DataFrame({
        "personId": [1, 1, 1, 2, 2],
        "day": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-05",
                               "2024-01-02", "2024-01-20"]),
        "minutes": [30.0, 20.0, 40.0, 10.0, 35.0],
    })
    df["date"] = df["day"]
    return df


# ─── Your function: days of rest ─────────────────────────────────────────────

def test_days_rest():
    out = add_days_rest(tiny_games())
    expected = [np.nan, 1, 3, np.nan, 10]   # player 2's 18-day gap is capped at 10
    np.testing.assert_array_equal(out["days_rest"].values, expected)


def test_back_to_back():
    out = add_days_rest(tiny_games())
    assert list(out["is_b2b"]) == [0, 1, 0, 0, 0]


# ─── Leakage checks on the other features ────────────────────────────────────

def test_workload_ignores_todays_game():
    """Changing tonight's minutes must not change tonight's workload features."""
    a = add_workload(tiny_games())
    changed = tiny_games()
    changed.loc[2, "minutes"] = 999          # player 1's last game
    b = add_workload(changed)
    cols = ["mins_avg_3", "mins_avg_7", "mins_7d", "mins_28d", "acwr"]
    pd.testing.assert_frame_equal(a.loc[[2], cols], b.loc[[2], cols])


def test_workload_values():
    out = add_workload(tiny_games())
    # player 1, game 3: previous games were 30 and 20 minutes
    assert out.loc[2, "mins_avg_3"] == 25
    assert out.loc[2, "mins_7d"] == 50
    # a debut has no history
    assert np.isnan(out.loc[0, "mins_avg_3"])


def test_games_last_7d():
    out = add_games_last_7d(tiny_games())
    assert list(out["games_last_7d"]) == [0, 1, 2, 0, 0]
