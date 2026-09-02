import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests
from datetime import datetime, date

model = joblib.load("nfl_xgb_model.pkl")

# Stadium coordinates for weather lookup
STADIUM_COORDS = {
    "ARI": (33.5277, -112.2626, "dome"),
    "ATL": (33.7553, -84.4006, "dome"),
    "BAL": (39.2780, -76.6227, "outdoors"),
    "BUF": (42.7738, -78.7870, "outdoors"),
    "CAR": (35.2258, -80.8528, "outdoors"),
    "CHI": (41.8623, -87.6167, "outdoors"),
    "CIN": (39.0954, -84.5160, "outdoors"),
    "CLE": (41.5061, -81.6995, "outdoors"),
    "DAL": (32.7473, -97.0945, "dome"),
    "DEN": (39.7439, -105.0201, "outdoors"),
    "DET": (42.3400, -83.0456, "dome"),
    "GB":  (44.5013, -88.0622, "outdoors"),
    "HOU": (29.6847, -95.4107, "dome"),
    "IND": (39.7601, -86.1639, "dome"),
    "JAX": (30.3239, -81.6373, "outdoors"),
    "KC":  (39.0489, -94.4839, "outdoors"),
    "LA":  (33.9535, -118.3392, "dome"),
    "LAC": (33.9535, -118.3392, "dome"),
    "LV":  (36.0909, -115.1833, "dome"),
    "MIA": (25.9580, -80.2389, "outdoors"),
    "MIN": (44.9736, -93.2575, "dome"),
    "NE":  (42.0909, -71.2643, "outdoors"),
    "NO":  (29.9511, -90.0812, "dome"),
    "NYG": (40.8135, -74.0744, "outdoors"),
    "NYJ": (40.8135, -74.0744, "outdoors"),
    "PHI": (39.9008, -75.1675, "outdoors"),
    "PIT": (40.4468, -80.0158, "outdoors"),
    "SEA": (47.5952, -122.3316, "outdoors"),
    "SF":  (37.4032, -121.9698, "outdoors"),
    "TB":  (27.9759, -82.5033, "outdoors"),
    "TEN": (36.1665, -86.7713, "outdoors"),
    "WAS": (38.9076, -76.8644, "outdoors"),
}

def get_weather(lat, lon, game_date, roof):
    if roof in ["dome", "closed"]:
        return 72, 0
    try:
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": lat, "longitude": lon,
            "daily": "temperature_2m_max,windspeed_10m_max",
            "temperature_unit": "fahrenheit",
            "windspeed_unit": "mph",
            "timezone": "America/New_York",
            "start_date": str(game_date),
            "end_date": str(game_date),
        }
        r = requests.get(url, params=params, timeout=5)
        data = r.json()
        temp = data["daily"]["temperature_2m_max"][0]
        wind = data["daily"]["windspeed_10m_max"][0]
        return round(temp), round(wind)
    except:
        return 65, 5

@st.cache_data(ttl=3600)
def load_schedule():
    url = "https://github.com/nflverse/nfldata/raw/master/data/games.csv"
    df = pd.read_csv(url)
    df = df[df['season'] == 2026].copy()
    df['gameday'] = pd.to_datetime(df['gameday'])
    return df

def get_current_week(schedule):
    today = date.today()
    upcoming = schedule[schedule['gameday'].dt.date >= today]
    if len(upcoming) == 0:
        return schedule['week'].max()
    return upcoming['week'].min()

def get_rolling_stats(df_hist, team, n=8):
    games = df_hist[((df_hist['home_team'] == team) | (df_hist['away_team'] == team))].tail(n)
    if len(games) == 0:
        return 0.5, 0.0
    wins = ((games['home_team'] == team) & (games['result'] > 0)).sum() +            ((games['away_team'] == team) & (games['result'] < 0)).sum()
    win_rate = wins / len(games)
    home_diff = games[games['home_team'] == team]['result'].sum()
    away_diff = games[games['away_team'] == team]['result'].apply(lambda x: -x).sum()
    score_diff = (home_diff + away_diff) / len(games)
    return round(win_rate, 3), round(score_diff, 1)

def predict_game(home, away, spread, home_rest, away_rest, temp, wind, is_dome, div_game):
    features = pd.DataFrame([[
        0.5, 0.5, 0.0, 0.0,
        home_rest, away_rest, int(is_dome), temp, wind,
        int(div_game), spread
    ]], columns=['H_WinRate','A_WinRate','H_ScoreDiff','A_ScoreDiff',
                 'H_Rest','A_Rest','Is_Dome','Temp','Wind','Div_Game','Spread'])
    prob = model.predict_proba(features)[0]
    pred = model.predict(features)[0]
    return ("Home Win" if pred == 1 else "Away Win"), prob[1], prob[0]

st.set_page_config(page_title="NFL Predictor", page_icon="🏈", layout="wide")
st.title("🏈 NFL Game Predictor")

schedule = load_schedule()
current_week = get_current_week(schedule)

tab1, tab2, tab3 = st.tabs(["📅 Weekly Predictions", "🔮 Single Game", "📊 Batch"])

with tab1:
    st.subheader("Weekly Predictions")
    week = st.selectbox("Select Week", sorted(schedule['week'].unique()), 
                        index=int(current_week) - 1)

    week_games = schedule[schedule['week'] == week].copy()

    if st.button("🔮 Predict Week", type="primary"):
        st.session_state.week_results = []
        results = []
        for _, game in week_games.iterrows():
            home = game['home_team']
            away = game['away_team']
            game_date = game['gameday'].date()
            roof = game.get('roof', 'outdoors')
            is_dome = roof in ['dome', 'closed'] if pd.notna(roof) else False
            div_game = bool(game.get('div_game', False))
            spread = game.get('spread_line', 0)
            spread = 0 if pd.isna(spread) else spread
            home_rest = game.get('home_rest', 7)
            away_rest = game.get('away_rest', 7)
            home_rest = 7 if pd.isna(home_rest) else home_rest
            away_rest = 7 if pd.isna(away_rest) else away_rest

            coords = STADIUM_COORDS.get(home, (40.0, -75.0, "outdoors"))
            temp, wind = get_weather(coords[0], coords[1], game_date, coords[2])

            pred, h_prob, a_prob = predict_game(
                home, away, spread, home_rest, away_rest, temp, wind, is_dome, div_game
            )
            confidence = max(h_prob, a_prob)
            results.append({
                "Date": str(game_date),
                "Home": home,
                "Away": away,
                "Spread": spread,
                "Temp": f"{temp}°F",
                "Wind": f"{wind}mph",
                "Dome": "✓" if is_dome else "",
                "Prediction": pred,
                "Confidence": f"{confidence:.0%}"
            })

        st.session_state.week_results = results
        results_df = pd.DataFrame(results)
        st.dataframe(results_df, use_container_width=True)

        st.markdown("---")
        st.subheader("💰 Parlay Calculator")
        st.write("Select games to include in your parlay:")
        selected_probs = []
        for i, r in enumerate(st.session_state.get("week_results", [])):
            checked = st.checkbox(
                f"{r['Away']} @ {r['Home']} — {r['Prediction']} ({r['Confidence']})",
                key=f"parlay_{i}"
            )
            if checked:
                conf_val = float(r['Confidence'].strip('%')) / 100
                selected_probs.append(conf_val)

        if selected_probs:
            parlay_prob = 1.0
            for p in selected_probs:
                parlay_prob *= p
            st.metric(f"Parlay Probability ({len(selected_probs)} games)", f"{parlay_prob:.1%}")
        else:
            st.info("Check games above to calculate parlay probability.")

with tab2:
    st.subheader("🔮 Single Game Predictor")
    teams = sorted(STADIUM_COORDS.keys())
    col1, col2 = st.columns(2)
    with col1:
        home = col1.selectbox("Home Team", teams)
    with col2:
        away = col2.selectbox("Away Team", teams, index=1)

    col3, col4, col5 = st.columns(3)
    spread = col3.number_input("Spread (Home)", value=0.0, step=0.5)
    home_rest = col4.number_input("Home Rest (days)", value=7, min_value=1, max_value=14)
    away_rest = col5.number_input("Away Rest (days)", value=7, min_value=1, max_value=14)

    col6, col7, col8, col9 = st.columns(4)
    temp = col6.number_input("Temp (°F)", value=65, min_value=0, max_value=110)
    wind = col7.number_input("Wind (mph)", value=5, min_value=0, max_value=50)
    is_dome = col8.checkbox("Dome?")
    div_game = col9.checkbox("Divisional?")

    if st.button("Predict", type="primary"):
        pred, h_prob, a_prob = predict_game(home, away, spread, home_rest, away_rest, 
                                             temp, wind, is_dome, div_game)
        st.subheader(f"Predicted: {pred}")
        st.progress(float(h_prob), text=f"Home Win: {h_prob:.1%}")
        st.progress(float(a_prob), text=f"Away Win: {a_prob:.1%}")

with tab3:
    st.subheader("📊 Batch Predictor")
    st.write("Enter games one per line as: Home,Away,Spread,HomeRest,AwayRest,Temp,Wind,IsDome,DivGame")
    fixtures_input = st.text_area("Fixtures", "KC,LAC,-7,7,7,75,5,0,1")

    if st.button("Predict All", type="primary"):
        lines = fixtures_input.strip().split("\n")
        results = []
        parlay_prob = 1.0
        for line in lines:
            try:
                parts = [x.strip() for x in line.split(",")]
                home, away = parts[0], parts[1]
                spread = float(parts[2])
                h_rest, a_rest = int(parts[3]), int(parts[4])
                temp, wind = int(parts[5]), int(parts[6])
                is_dome = bool(int(parts[7]))
                div_game = bool(int(parts[8]))
                pred, h_prob, a_prob = predict_game(home, away, spread, h_rest, a_rest,
                                                     temp, wind, is_dome, div_game)
                confidence = max(h_prob, a_prob)
                parlay_prob *= confidence
                results.append({
                    "Home": home, "Away": away, "Spread": spread,
                    "Prediction": pred, "Confidence": f"{confidence:.0%}"
                })
            except Exception as e:
                results.append({"Home": line, "Away": "", "Spread": "",
                                 "Prediction": f"Error: {e}", "Confidence": ""})

        st.dataframe(pd.DataFrame(results), use_container_width=True)
        st.markdown("---")
        st.metric(f"Parlay Probability (all {len(results)} games)", f"{parlay_prob:.1%}")
