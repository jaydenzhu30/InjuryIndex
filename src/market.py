"""
Stage 8: a mock market in injury props, with us as the market maker.

THE CONTRACT
    "Player misses a game through injury in the next 7 days." Pays $1 if yes, $0 if no.
    Its fair price is our calibrated probability (data/processed/market_predictions.pkl,
    made by src/market_data.py).

ONE TRADING DAY, PER PLAYER-GAME
    1. We quote a bid (price we buy at) and an ask (price we sell at).
    2. One trader arrives and either buys at our ask, sells at our bid, or does nothing.
    3. Seven days later the contract settles at y (1 = injured, 0 = not).

    If we SELL at the ask, our P&L is  ask - y.
    If we BUY at the bid, our P&L is   y - bid.

THE TRADERS
    Noise traders (most of them): their own guess is our fair price plus random noise.
        They buy if their guess is above our ask and sell if it's below our bid. On
        average we make money from them: the spread.
    Informed traders (a few): they KNOW the outcome, like someone who has heard the team's
        injury news early. They buy whenever y = 1 and sell whenever y = 0. We always
        lose to them. This is ADVERSE SELECTION, the main risk for any market maker.

    The spread is the trade-off: wider means we earn more from each noise trader but trade
    less often, and informed traders still get us whenever the price is wrong enough.

INVENTORY
    Every contract we've sold and not yet settled is risk. Inventory = (contracts bought)
    - (contracts sold) that are still open. Selling lots of contracts on the same week is
    a big bet that injuries stay rare. A quoting rule can lean its prices to push the
    inventory back towards zero.

Run from the project folder:   python src/market.py
"""

from collections import deque

import numpy as np
import pandas as pd

from evaluate import TEST_SEASONS

PREDICTIONS = "data/processed/market_predictions.pkl"
SETTLE_DAYS = 7

# Simulation settings (the "market", not our decisions)
INFORMED_SHARE = 0.05      # share of traders who know the outcome
NOISE_SD = 0.05            # how far a noise trader's guess strays from fair, in probability
SEED = 0

# The rival market maker. It quotes a fixed half-spread around ITS OWN estimate of fair,
# which is ours plus some error (a different, slightly worse model). Every trader goes to
# whoever offers the better price; a tie is split 50/50. Set RIVAL = False to switch it off.
RIVAL = True
RIVAL_HALF_SPREAD = 0.02
RIVAL_SD = 0.02            # how far the rival's estimate strays from our fair price


# --------------------------------------------------------------------------------------
# YOUR PART (Jayden): the quoting rule.
#
# Given the fair price and our current inventory, return (bid, ask).
#   - half_spread: how far each side sits from fair when inventory is zero
#   - skew: how much to shift BOTH prices per contract of inventory.
#       If we are short (inventory < 0), we want people to SELL to us, so we should
#       raise our prices; if long, lower them.
# Keep both prices inside [0.001, 0.999] and make sure bid < ask.
# --------------------------------------------------------------------------------------
def quote(fair, inventory, half_spread=0.02, skew=0.0):
    mid = fair - skew * inventory
    bid = mid - half_spread
    ask = mid + half_spread
    bid = max(0.001,bid)
    ask = min(0.999,ask)
    return bid, ask


# --------------------------------------------------------------------------------------
# The simulator (plumbing)
# --------------------------------------------------------------------------------------
def simulate(df, quote_fn, informed_share=INFORMED_SHARE, noise_sd=NOISE_SD, seed=SEED, rival=RIVAL):
    """Run the market over df (rows sorted by day) and return one row per trade."""
    rng = np.random.default_rng(seed)
    df = df.sort_values("day").reset_index(drop=True)
    informed = rng.random(len(df)) < informed_share
    guess = np.clip(df["fair"].to_numpy() + rng.normal(0, noise_sd, len(df)), 0, 1)
    coin = rng.random(len(df)) < 0.5                       # who wins a tie with the rival
    rival_mid = np.clip(df["fair"].to_numpy() + rng.normal(0, RIVAL_SD, len(df)), 0.001, 0.999)
    rival_bid = np.where(rival, np.maximum(0.001, rival_mid - RIVAL_HALF_SPREAD), -np.inf)
    rival_ask = np.where(rival, np.minimum(0.999, rival_mid + RIVAL_HALF_SPREAD), np.inf)

    open_positions = deque()            # (settle_day, contracts) still at risk
    inventory = 0
    trades = []
    for i, row in enumerate(df.itertuples()):
        while open_positions and open_positions[0][0] <= row.day:   # settle expired contracts
            inventory -= open_positions.popleft()[1]

        bid, ask = quote_fn(row.fair, inventory)
        best_ask, best_bid = min(ask, rival_ask[i]), max(bid, rival_bid[i])
        if informed[i]:
            side = "buy" if row.y == 1 else "sell"                  # buy = trader buys
        elif guess[i] > best_ask:
            side = "buy"
        elif guess[i] < best_bid:
            side = "sell"
        else:
            continue
        # does the trade come to us or the rival?
        ours, theirs = (ask, rival_ask[i]) if side == "buy" else (-bid, -rival_bid[i])
        if ours > theirs or (ours == theirs and coin[i]):
            continue

        if side == "buy":            # we sell one contract at our ask
            pnl, change, price = ask - row.y, -1, ask
        else:                        # we buy one contract at our bid
            pnl, change, price = row.y - bid, +1, bid
        inventory += change
        open_positions.append((row.day + pd.Timedelta(days=SETTLE_DAYS), change))
        trades.append({"day": row.day, "season": row.season, "personId": row.personId,
                       "fair": row.fair, "y": row.y, "trader": "informed" if informed[i] else "noise",
                       "side": side, "price": price, "pnl": pnl, "inventory": inventory})
    return pd.DataFrame(trades)


def report(trades, label=""):
    """Headline numbers for one run."""
    daily = trades.groupby("day")["pnl"].sum()
    by_type = trades.groupby("trader")["pnl"].agg(["count", "sum", "mean"]).round(4)
    return {
        "rule": label,
        "trades": len(trades),
        "total_pnl": round(trades["pnl"].sum(), 1),
        "pnl_per_trade": round(trades["pnl"].mean(), 4),
        "noise_pnl": round(by_type.loc["noise", "sum"], 1) if "noise" in by_type.index else 0,
        "informed_pnl": round(by_type.loc["informed", "sum"], 1) if "informed" in by_type.index else 0,
        "daily_sharpe": round(daily.mean() / daily.std() * np.sqrt(len(daily) / len(trades["season"].unique())), 2),
        "max_abs_inventory": int(trades["inventory"].abs().max()),
    }


if __name__ == "__main__":
    preds = pd.read_pickle(PREDICTIONS)
    test = preds[preds["season"].isin(TEST_SEASONS)]
    print(f"{len(test):,} player-games in the test seasons")

    print(f"Rival quotes {RIVAL_HALF_SPREAD * 100:.0f}c either side of its own estimate\n")
    rules = {f"half-spread {h * 100:.1f}c": (lambda h: lambda f, inv: quote(f, inv, h, 0.0))(h)
             for h in [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04]}
    rules["half-spread 1.5c, skew"] = lambda f, inv: quote(f, inv, 0.015, 0.0005)
    results = [report(simulate(test, fn), name) for name, fn in rules.items()]
    print(pd.DataFrame(results).set_index("rule").to_string())
