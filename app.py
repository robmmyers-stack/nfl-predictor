import streamlit as st
import joblib
import pandas as pd
import numpy as np

model = joblib.load("nfl_xgb_model.pkl")
df = joblib.load("nfl_data.pkl")

teams = sorted(pd.unique(pd.concat([df["home_team"], df["away_team"]])))

def get_rolling_wins(df, team, game_idx, n=5):
    past = df[(df.index < game_idx) &
              ((df["home_team"] == team) | (df["away_team"] == team))].tail(n)
    if len(past) == 0:
        return 0.5
    wins = 0
    for _, row in past.iterrows():
        if row["home_team"] == team and row["result"] > 0:
            wins += 1
        elif row["away_team"] == team and row["result"] < 0:
            wins += 1
    return wins / len(past)

def get_rolling_score_diff(df, team, game_idx, n=5):
    past = df[(df.index < game_idx) &
              ((df["home_team"] == team) | (df["away_team"] == team))].tail(n)
    if len(past) == 0:
        return 0
    diffs = []
    for _, row in past.iterrows():
        if row["home_team"] == team:
            diffs.append(row["result"])
        else:
            diffs.append(-row["result"])
    return np.mean(diffs)

def predict(home, away, spread, home_rest, away_rest, temp, wind, is_dome, div_game):
    last_idx = df.index.max()
    h_wr = get_rolling_wins(df, home, last_idx)
    a_wr = get_rolling_wins(df, away, last_idx)
    h_sd = get_rolling_score_diff(df, home, last_idx)
    a_sd = get_rolling_score_diff(df, away, last_idx)
    features = pd.DataFrame([[h_wr, a_wr, h_sd, a_sd,
                               home_rest, away_rest, is_dome,
                               temp, wind, div_game, spread]],
                             columns=["H_WinRate","A_WinRate","H_ScoreDiff","A_ScoreDiff",
                                      "H_Rest","A_Rest","Is_Dome","Temp","Wind","Div_Game","Spread"])
    pred = model.predict(features)[0]
    proba = model.predict_proba(features)[0]
    return ("Home Win" if pred == 1 else "Away Win"), proba

st.title("NFL Game Predictor")
tab1, tab2 = st.tabs(["Single Game", "Batch Games"])

with tab1:
    col1, col2 = st.columns(2)
    home = col1.selectbox("Home Team", teams)
    away = col2.selectbox("Away Team", teams, index=1)
    spread = st.number_input("Vegas Spread (negative = home favored)", value=-3.0, step=0.5)
    col3, col4 = st.columns(2)
    home_rest = col3.number_input("Home Days Rest", min_value=3, max_value=14, value=7)
    away_rest = col4.number_input("Away Days Rest", min_value=3, max_value=14, value=7)
    col5, col6, col7, col8 = st.columns(4)
    temp = col5.number_input("Temp (F)", min_value=0, max_value=110, value=65)
    wind = col6.number_input("Wind (mph)", min_value=0, max_value=50, value=5)
    is_dome = col7.selectbox("Dome?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    div_game = col8.selectbox("Div Game?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
    if st.button("Predict", key="single"):
        if home == away:
            st.error("Please select two different teams.")
        else:
            result, proba = predict(home, away, spread, home_rest, away_rest, temp, wind, is_dome, div_game)
            st.subheader(f"Predicted: {result}")
            st.progress(float(proba[1]), text=f"Home Win: {proba[1]:.1%}")
            st.progress(float(proba[0]), text=f"Away Win: {proba[0]:.1%}")

with tab2:
    st.write("Enter games one per line as: Home,Away,Spread,HomeRest,AwayRest,Temp,Wind,IsDome,DivGame")
    st.write("Example: KC,BUF,-3,7,7,35,10,0,0")
    fixtures_input = st.text_area("Games", "KC,BUF,-3,7,7,35,10,0,0")
    if st.button("Predict All", key="batch"):
        lines = fixtures_input.strip().split("\n")
        results = []
        for line in lines:
            try:
                parts = [x.strip() for x in line.split(",")]
                home, away = parts[0], parts[1]
                spread = float(parts[2])
                home_rest, away_rest = int(parts[3]), int(parts[4])
                temp, wind = int(parts[5]), int(parts[6])
                is_dome, div_game = int(parts[7]), int(parts[8])
                result, proba = predict(home, away, spread, home_rest, away_rest, temp, wind, is_dome, div_game)
                confidence = max(proba)
                results.append({"Home": home, "Away": away, "Spread": spread,
                                 "Prediction": result, "Confidence": f"{confidence:.0%}"})
            except Exception as e:
                results.append({"Home": line, "Away": "", "Spread": "", 
                                 "Prediction": f"Error: {e}", "Confidence": ""})
        st.dataframe(pd.DataFrame(results), use_container_width=True)
