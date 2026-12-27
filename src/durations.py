"""
Stage 8b: how long do injury absences last?

For every new injury (an onset from labels.py) we count how many of his TEAM's games the
player missed before he played again. That count is the absence's DURATION, in games.

THE CATCH: CENSORING
    Some absences have no end in our data: the season finished, or the data stops,
    before the player came back. For those we only know "he missed AT LEAST n games".
    Dropping them would bias durations DOWN (the longest injuries are the ones most
    likely to run into the end of the season). Treating n as the true duration also
    biases them down. Survival analysis handles this properly: a censored absence
    counts as "still out" for every game we saw, and then drops out of the sample.

    The Kaplan-Meier estimator does exactly that:
        S(k) = P(still out after k games)
             = product over j <= k of (1 - ended_j / at_risk_j)
    where at_risk_j = absences still running (and still observed) at game j, and
    ended_j = absences that ended at game j.

Output: data/processed/durations.pkl, one row per absence:
    personId, onset, season, games_missed, censored (True = no return seen), detail

THE COX MODEL (v2)
    One curve for everyone ignores that some players' absences tend to be longer. The Cox
    proportional-hazards model lets player features move the curve:
        hazard of RETURNING at game k = baseline_hazard(k) * exp(b1*x1 + b2*x2 + ...)
    A coefficient > 0 means a higher chance of returning each game -> SHORTER absences.
    exp(b) is the "hazard ratio": 1.10 = 10% more likely to return each game, per unit
    (here per standard deviation, since features are standardised).
    Censoring is handled the same way as Kaplan-Meier.

Run from the project folder:   python src/durations.py
"""

import os

import numpy as np
import pandas as pd

from injuries import build_roster, load_injury_report
from labels import build_labelled_games

OUTPUT = "data/processed/durations.pkl"
MODEL_TABLE = "data/processed/model_table.pkl"
COX_FEATURES = ["age", "injuries_365d", "injuries_career", "mins_avg_15", "career_games"]


def team_of(games):
    return games["playerteamCity"] + " " + games["playerteamName"]


def absence_durations(games, onsets, data_end):
    """Games missed for each onset, with a censoring flag."""
    g = games[games["gameType"].isin(["Regular Season", "NBA Cup", "Play-in Tournament", "Playoffs"])]
    g = g.assign(team=team_of(g))
    td = g.drop_duplicates(["team", "day"]).sort_values(["team", "day"])
    team_days = {t: (d["day"].to_numpy(), d["season"].to_numpy()) for t, d in td.groupby("team")}
    season_of_team_day = td.set_index(["team", "day"])["season"]
    player_days = g.groupby("personId")["day"].apply(np.sort)
    last_team = g.sort_values("day").groupby("personId")[["day", "team"]].agg(list)

    rows = []
    for r in onsets.itertuples():
        played = player_days.get(r.personId)
        if played is None:
            continue
        before = np.searchsorted(played, np.datetime64(r.onset), side="left")
        if before == 0:
            continue                                   # no game before the onset: skip
        # his team = the team of his last game before the onset
        days, teams = last_team.loc[r.personId, "day"], last_team.loc[r.personId, "team"]
        team = teams[before - 1]
        season = season_of_team_day.get((team, days[before - 1]))
        tdays, tseasons = team_days[team]
        # team games in the same season from the onset on
        upcoming = tdays[(tdays >= np.datetime64(r.onset)) & (tseasons == season)]
        upcoming = upcoming[upcoming <= np.datetime64(data_end)]
        nxt = played[before] if before < len(played) else None
        if nxt is not None and season_of_team_day.get((team, nxt), season) == season:
            missed, censored = int((upcoming < nxt).sum()), False
        else:
            missed, censored = len(upcoming), True      # never seen back this season
        rows.append({"personId": r.personId, "onset": r.onset, "season": season,
                     "team": team, "games_missed": missed, "censored": censored})
    return pd.DataFrame(rows)


def kaplan_meier(durations, censored, weights=None, max_k=82):
    """S(k) = P(absence lasts MORE than k games), k = 0..max_k.
    Optional weights: each absence counts `weight` times (e.g. recent seasons more)."""
    d = np.asarray(durations)
    c = np.asarray(censored, dtype=bool)
    w = np.ones(len(d)) if weights is None else np.asarray(weights, dtype=float)
    surv, s = [], 1.0
    for k in range(max_k + 1):
        at_risk = w[d >= k].sum()
        ended = w[(d == k) & ~c].sum()
        if at_risk:
            s *= 1 - ended / at_risk
        surv.append(s)
    return pd.Series(surv, index=range(max_k + 1), name="still_out")


def add_covariates(durations, model_table):
    """Each absence gets the player's features from his last game BEFORE the onset."""
    feats = model_table[["personId", "day"] + COX_FEATURES].dropna(subset=["personId"]).copy()
    feats["personId"] = feats["personId"].astype("int64")
    feats = feats.sort_values("day").rename(columns={"day": "onset"})
    out = pd.merge_asof(durations.sort_values("onset"), feats, on="onset", by="personId",
                        direction="backward", allow_exact_matches=False)
    return out


class CoxDurations:
    """Cox proportional-hazards model for absence length, written from scratch with scipy
    (the usual library, lifelines, would force pandas back to version 2).

    Fitted by maximising the (weighted) partial likelihood with Breslow's method for ties:
    at each game count k, the absences that end at k are compared with every absence still
    running at k. A small L2 penalty keeps the coefficients stable."""

    def __init__(self, features=COX_FEATURES, penalty=0.01, max_k=82):
        self.features, self.penalty, self.max_k = features, penalty, max_k

    def _z(self, X):
        return ((X[self.features].astype(float).fillna(self.mean) - self.mean) / self.sd).to_numpy()

    def fit(self, durations, weights=None):
        from scipy.optimize import minimize
        X = durations[self.features].astype(float)
        self.mean, self.sd = X.mean(), X.std()
        Z = self._z(durations)
        T = durations["games_missed"].to_numpy().astype(int)
        E = ~durations["censored"].to_numpy().astype(bool)
        w = np.ones(len(T)) if weights is None else np.asarray(weights, dtype=float)
        times = np.unique(T[E])
        at_risk = [T >= t for t in times]
        ends = [(T == t) & E for t in times]

        def neg_loglik(b):
            eta = Z @ b
            r = w * np.exp(eta)
            ll, grad = 0.0, np.zeros_like(b)
            for risk, end in zip(at_risk, ends):
                d = w[end].sum()
                denom = r[risk].sum()
                ll += (w[end] * eta[end]).sum() - d * np.log(denom)
                grad += (w[end, None] * Z[end]).sum(0) - d * (r[risk, None] * Z[risk]).sum(0) / denom
            ll -= 0.5 * self.penalty * b @ b * w.sum() / len(w)
            grad -= self.penalty * b * w.sum() / len(w)
            return -ll, -grad

        res = minimize(neg_loglik, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
        self.coef = pd.Series(res.x, index=self.features)
        # standard errors: inverse of the information matrix, which at each game count is
        # (absences ending) x (risk-weighted covariance of the features of those still out)
        r = w * np.exp(Z @ res.x)
        info = np.zeros((Z.shape[1], Z.shape[1]))
        for risk, end in zip(at_risk, ends):
            d, rr, zz = w[end].sum(), r[risk], Z[risk]
            m = (rr[:, None] * zz).sum(0) / rr.sum()
            info += d * ((rr[:, None, None] * zz[:, :, None] * zz[:, None, :]).sum(0) / rr.sum() - np.outer(m, m))
        self.se = pd.Series(np.sqrt(np.diag(np.linalg.inv(info))), index=self.features)

        # Breslow baseline: H0(k) = sum over k' <= k of (ended at k') / (risk-weighted at risk)
        H, h = np.zeros(self.max_k + 1), 0.0
        for t, risk, end in zip(times, at_risk, ends):
            if t <= self.max_k:
                h += w[end].sum() / r[risk].sum()
                H[t:] = h
        self.s0 = np.exp(-H)
        return self

    def curve(self, x_row):
        """S(k) = S0(k) ** exp(b . z) for one player's features (a dict or Series)."""
        z = self._z(pd.DataFrame([x_row]))[0]
        return pd.Series(self.s0 ** np.exp(z @ self.coef.to_numpy()), index=range(self.max_k + 1))

    def summary(self):
        hr = np.exp(self.coef)
        return pd.DataFrame({"hazard_ratio": hr,
                             "lower_95": np.exp(self.coef - 1.96 * self.se),
                             "upper_95": np.exp(self.coef + 1.96 * self.se)})


def add_details(durations, report):
    """The injury-report reason closest to each onset (report era only)."""
    rp = report[["personId", "date", "reason_detail"]].dropna().sort_values("date")
    rp["personId"] = rp["personId"].astype("int64")
    durations = durations.assign(personId=durations["personId"].astype("int64"))
    out = pd.merge_asof(durations.sort_values("onset"), rp.rename(columns={"date": "onset"}),
                        on="onset", by="personId", direction="forward",
                        tolerance=pd.Timedelta(days=3))
    return out.rename(columns={"reason_detail": "detail"})


if __name__ == "__main__":
    games, absences, onsets = build_labelled_games()
    roster = build_roster(games)
    report = load_injury_report(roster)
    data_end = report["date"].max().normalize()

    dur = absence_durations(games, onsets, data_end)
    dur = add_details(dur, report)
    dur = add_covariates(dur, pd.read_pickle(MODEL_TABLE))
    dur = dur[dur["season"] >= 2010]          # injury records are patchy before this
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    dur.to_pickle(OUTPUT)

    print(f"\n{len(dur):,} absences since 2010, {dur['censored'].mean():.1%} censored")
    print("\nNaive average games missed (ignores censoring):",
          round(dur["games_missed"].mean(), 2))
    km = kaplan_meier(dur["games_missed"], dur["censored"])
    print("\nKaplan-Meier: P(absence lasts more than k games)")
    print(km.loc[[0, 1, 2, 3, 5, 10, 20, 40]].round(3).to_string())
    median = km[km <= 0.5].index.min()
    print(f"\nMedian absence: {median} games")

    cox = CoxDurations().fit(dur)
    print("\nCox model: hazard ratio of RETURNING each game, per standard deviation")
    print("  (above 1 = shorter absences, below 1 = longer)")
    print(cox.summary().round(3).to_string())
