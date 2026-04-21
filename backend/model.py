import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression

# =========================
# GLOBAL VARIABLES
# =========================
df_global = None
model_global = None
le_home_global = None
le_away_global = None
le_result_global = None
conversation_memory = {}


# =========================
# EXTRACT TEAMS FROM MESSAGE
# =========================
def extract_teams(msg, teams):
    """Find team names mentioned in a user message (case-insensitive)."""
    found = []
    msg_lower = msg.lower()
    for team in sorted(teams, key=len, reverse=True):   # longest match first
        if team.lower() in msg_lower:
            found.append(team)
            msg_lower = msg_lower.replace(team.lower(), "", 1)  # avoid double-matching
    return found


# =========================
# H2H FEATURE BUILDER
# =========================
def _compute_h2h_features(df, window=5):
    """
    For every row, look back at the last `window` meetings between the two
    clubs (in either fixture direction) that occurred BEFORE this match date,
    then compute win/draw/loss rates from the current home team's perspective.

    Defaults to equal probability (0.33) when no prior H2H data exists.
    """
    h2h_home_win_rate = []
    h2h_draw_rate     = []
    h2h_away_win_rate = []

    for idx in range(len(df)):
        row      = df.iloc[idx]
        home     = row["Home"]
        away     = row["Away"]
        cur_date = row["Date"]

        # All past H2H fixtures regardless of who was home/away
        mask = (
            (df["Date"] < cur_date) &
            (
                ((df["Home"] == home) & (df["Away"] == away)) |
                ((df["Home"] == away) & (df["Away"] == home))
            )
        )
        past = df[mask].tail(window)

        if len(past) == 0:
            h2h_home_win_rate.append(1 / 3)
            h2h_draw_rate.append(1 / 3)
            h2h_away_win_rate.append(1 / 3)
            continue

        hw = d = aw = 0
        for _, p in past.iterrows():
            ftr = p["FTR"]
            if p["Home"] == home:          # same orientation as current match
                if ftr == "H":   hw += 1
                elif ftr == "D": d  += 1
                else:            aw += 1
            else:                          # flipped orientation
                if ftr == "A":   hw += 1
                elif ftr == "D": d  += 1
                else:            aw += 1

        n = len(past)
        h2h_home_win_rate.append(hw / n)
        h2h_draw_rate.append(d  / n)
        h2h_away_win_rate.append(aw / n)

    df = df.copy()
    df["h2h_home_win_rate"] = h2h_home_win_rate
    df["h2h_draw_rate"]     = h2h_draw_rate
    df["h2h_away_win_rate"] = h2h_away_win_rate
    return df


# =========================
# MAIN — TRAIN MODEL
# =========================
def main():
    global df_global, model_global
    global le_home_global, le_away_global, le_result_global

    df = pd.read_csv("premier_league_matches.csv")

    # Decode result labels
    df["result"] = df["FTR"].map({"H": "Home Win", "A": "Away Win", "D": "Draw"})

    # Sort chronologically — critical for leakage-free rolling
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    # ── Rolling team stats (window = 20) ──────────────────────────────────────
    # shift(1) ensures we never include the current match in the average
    df["home_goals_avg"] = df.groupby("Home")["HomeGoals"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=1).mean()
    )
    df["away_goals_avg"] = df.groupby("Away")["AwayGoals"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=1).mean()
    )
    df["home_conceded_avg"] = df.groupby("Home")["AwayGoals"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=1).mean()
    )
    df["away_conceded_avg"] = df.groupby("Away")["HomeGoals"].transform(
        lambda x: x.shift(1).rolling(20, min_periods=1).mean()
    )

    # ── H2H features (window = 5) ─────────────────────────────────────────────
    df = _compute_h2h_features(df, window=5)

    df = df.dropna()

    # ── Label encoders ────────────────────────────────────────────────────────
    le_home   = LabelEncoder()
    le_away   = LabelEncoder()
    le_result = LabelEncoder()

    df["home_encoded"]   = le_home.fit_transform(df["Home"])
    df["away_encoded"]   = le_away.fit_transform(df["Away"])
    df["result_encoded"] = le_result.fit_transform(df["result"])

    # ── Features ──────────────────────────────────────────────────────────────
    FEATURES = [
        "home_encoded", "away_encoded",
        "home_goals_avg", "away_goals_avg",
        "home_conceded_avg", "away_conceded_avg",
        "h2h_home_win_rate", "h2h_draw_rate", "h2h_away_win_rate",
    ]

    X = df[FEATURES]
    y = df["result_encoded"]

    # Time-based split — no leakage
    split   = int(len(df) * 0.8)
    X_train = X[:split]
    y_train = y[:split]

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # Store globally so endpoints can use them
    df_global        = df
    model_global     = model
    le_home_global   = le_home
    le_away_global   = le_away
    le_result_global = le_result


# =========================
# GET ALL TEAMS
# =========================
def get_all_teams():
    return sorted(set(df_global["Home"]).union(set(df_global["Away"])))


# =========================
# H2H SUMMARY (for API response)
# =========================
def get_h2h_summary(home_team, away_team, window=5):
    """
    Return the last `window` H2H results between two teams (any direction)
    expressed from the perspective of `home_team`.
    """
    mask = (
        ((df_global["Home"] == home_team) & (df_global["Away"] == away_team)) |
        ((df_global["Home"] == away_team) & (df_global["Away"] == home_team))
    )
    past = df_global[mask].tail(window)

    if len(past) == 0:
        return {
            "matches_found": 0,
            "home_wins": 0,
            "draws": 0,
            "away_wins": 0,
            "home_win_rate": None,
            "draw_rate": None,
            "away_win_rate": None,
            "recent_results": [],
        }

    hw = d = aw = 0
    recent = []
    for _, p in past.iterrows():
        ftr = p["FTR"]
        if p["Home"] == home_team:
            outcome = "Home Win" if ftr == "H" else ("Draw" if ftr == "D" else "Away Win")
            score   = f"{int(p['HomeGoals'])}-{int(p['AwayGoals'])}"
            if ftr == "H":   hw += 1
            elif ftr == "D": d  += 1
            else:            aw += 1
        else:
            # Fixture was Away-team (home) vs Home-team (away) in that match
            score   = f"{int(p['AwayGoals'])}-{int(p['HomeGoals'])}"
            if ftr == "A":   hw += 1; outcome = "Home Win"
            elif ftr == "D": d  += 1; outcome = "Draw"
            else:            aw += 1; outcome = "Away Win"

        recent.append({
            "date":    str(p["Date"].date()),
            "score":   score,          # always home_team goals - away_team goals
            "outcome": outcome,
        })

    n = len(past)
    return {
        "matches_found": n,
        "home_wins": hw,
        "draws":     d,
        "away_wins": aw,
        "home_win_rate": round(hw / n, 3),
        "draw_rate":     round(d  / n, 3),
        "away_win_rate": round(aw / n, 3),
        "recent_results": list(reversed(recent)),   # newest first
    }


# =========================
# PREDICT MATCH
# =========================
def predict_match(home_team, away_team):
    home_encoded = le_home_global.transform([home_team])[0]
    away_encoded = le_away_global.transform([away_team])[0]

    row_home = df_global[df_global["Home"] == home_team].iloc[-1]
    row_away = df_global[df_global["Away"] == away_team].iloc[-1]

    hg = row_home["home_goals_avg"]
    hc = row_home["home_conceded_avg"]
    ag = row_away["away_goals_avg"]
    ac = row_away["away_conceded_avg"]

    # Latest H2H rates for this exact fixture pair
    h2h = get_h2h_summary(home_team, away_team, window=5)
    h2h_hw = h2h["home_win_rate"] if h2h["home_win_rate"] is not None else 1/3
    h2h_dr = h2h["draw_rate"]     if h2h["draw_rate"]     is not None else 1/3
    h2h_aw = h2h["away_win_rate"] if h2h["away_win_rate"] is not None else 1/3

    X_input = [[home_encoded, away_encoded, hg, ag, hc, ac, h2h_hw, h2h_dr, h2h_aw]]

    pred  = model_global.predict(X_input)[0]
    probs = model_global.predict_proba(X_input)[0]

    result = le_result_global.inverse_transform([pred])[0]

    return {
        "prediction": result,
        "probabilities": {
            le_result_global.inverse_transform([i])[0]: round(probs[i], 3)
            for i in range(len(probs))
        },
        "expected_goals": {
            "home_xg": round((hg + ac) / 2, 2),
            "away_xg": round((ag + hc) / 2, 2),
        },
        "head_to_head": h2h,
    }


# =========================
# TEAM STRENGTH
# =========================
def predict_team_strength(team):
    home = df_global[df_global["Home"] == team].iloc[-10:]
    away = df_global[df_global["Away"] == team].iloc[-10:]

    avg_goals    = (home["HomeGoals"].mean() + away["AwayGoals"].mean()) / 2
    avg_conceded = (home["AwayGoals"].mean() + away["HomeGoals"].mean()) / 2

    return {
        "team":           team,
        "attack":         round(avg_goals,    2),
        "defense":        round(avg_conceded, 2),
        "strength_score": round(avg_goals - avg_conceded, 2),
    }
