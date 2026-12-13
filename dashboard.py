# PM2.5 forecast dashboard: streamlit run dashboard.py
# Needs processed/dashboard_preds.csv, written by the last cell of gnn_lstm.ipynb.
# PM2.5 forecast = hourly value at t+24/48/72 h; risk level = EPA class of the 24 h average.
import pandas as pd
import streamlit as st

DATA = "processed"
HORIZONS = [24, 48, 72]
MODELS = {"LSTM": "lstm_pm25", "GNN-LSTM": "gnn_pm25"}
WHEN = {24: "Tomorrow", 48: "In 2 days", 72: "In 3 days"}
LEVELS = {1: "Good", 2: "Unhealthy for sensitive groups", 3: "Unhealthy", 4: "Very unhealthy"}
ADVICE = {
    1: "No restrictions on outdoor activity.",
    2: "Children, older adults and people with asthma or heart disease should limit time outdoors.",
    3: "Avoid hard outdoor exercise. Sensitive groups should stay indoors.",
    4: "Stay indoors with windows closed. Wear an N95 mask outside.",
}


@st.cache_data
def load():
    preds = pd.read_csv(f"{DATA}/dashboard_preds.csv", parse_dates=["anchor"])
    preds = preds[preds.split == "test"]
    hourly = pd.read_csv(f"{DATA}/raw_hourly_combined.csv", parse_dates=["timestamp"])
    return preds, hourly


def show_alert(level):
    text = f"Worst air in the next 3 days: **{LEVELS[level]}**. {ADVICE[level]}"
    {1: st.success, 2: st.info, 3: st.warning, 4: st.error}[level](text)


def forecast_page():
    st.subheader(f"{station}, {anchor:%d %B %Y, %H:00}", anchor=False)

    show_alert(int(now.clf_class.max()))

    cols = st.columns(3)
    for c, hz in zip(cols, HORIZONS):
        r = now.loc[hz]
        c.metric(f"{WHEN[hz]} ({anchor + pd.Timedelta(hours=hz):%a %d %b})", f"{r[col]:.0f} µg/m³")
        c.write(LEVELS[int(r.clf_class)])
    st.caption("PM2.5 is the forecast for that hour. The air quality level is for the 24-hour average, "
               "so it can differ from the hourly value. The air quality level always comes from the LSTM model, "
               "whichever forecast model is chosen.")

    st.write("Last 2 days and next 3 days")
    h = hourly[hourly.station == station].set_index("timestamp")["PM2.5"]
    past = h.loc[anchor - pd.Timedelta(hours=48):anchor].rename("Measured")
    fc = pd.Series([now.loc[hz, col] for hz in HORIZONS],
                   index=[anchor + pd.Timedelta(hours=hz) for hz in HORIZONS], name="Forecast")
    st.line_chart(pd.concat([past, fc], axis=1), x_label="", y_label="PM2.5 (µg/m³)")

    snap = preds[(preds.anchor == anchor) & (preds.horizon == 24)].set_index("station")
    st.write("Tomorrow at all stations")
    table = pd.DataFrame({"Station": snap.index, "PM2.5 (µg/m³)": snap[col].round().astype(int),
                          "Air quality": snap.clf_class.map(LEVELS)})
    st.dataframe(table.sort_values("PM2.5 (µg/m³)", ascending=False), hide_index=True,
                 column_config={"PM2.5 (µg/m³)": st.column_config.NumberColumn(alignment="left")})


def accuracy_page():
    st.write("Forecasts compared with measured values on test data, which the models did not see during training. "
             "The air quality level results are from the LSTM model for both choices.")
    hz = st.radio("Forecast for", HORIZONS, format_func=WHEN.get, horizontal=True)
    t = preds[(preds.station == station) & (preds.horizon == hz)].sort_values("anchor")
    haz = t[t.actual_class == 4]

    c1, c2, c3 = st.columns(3)
    c1.metric("Average error", f"{(t[col] - t.actual_pm25).abs().mean():.1f} µg/m³")
    c2.metric("Air quality level correct", f"{(t.clf_class == t.actual_class).mean():.0%}")
    c3.metric("Very unhealthy times caught", f"{(haz.clf_class == 4).mean():.0%}" if len(haz) else "–")

    # the test set is several separate blocks; plot the one holding the chosen date, with gaps left empty
    t = t.assign(block=(t.anchor.diff() > pd.Timedelta(hours=1)).cumsum())
    before = t[t.anchor <= anchor]
    b = t[t.block == (before.block.iloc[-1] if len(before) else 0)]
    target_time = b.anchor + pd.Timedelta(hours=hz)
    st.write(f"Test period {target_time.iloc[0]:%d %b} to {target_time.iloc[-1]:%d %b %Y}")
    chart = b.set_index(target_time)[["actual_pm25", col]].rename(columns={"actual_pm25": "Measured", col: "Forecast"})
    st.line_chart(chart.asfreq("h"), x_label="", y_label="PM2.5 (µg/m³)")


st.set_page_config(page_title="Kathmandu Air Quality", layout="wide")
st.title("Kathmandu Air Quality Forecast", anchor=False)
st.caption("PM2.5 forecasts for the next 3 days and the air quality level at four stations in Kathmandu Valley. "
           "Shows past test data, not live forecasts.")
preds, hourly = load()
stations = sorted(preds.station.unique())

with st.sidebar:
    station = st.selectbox("Station", stations)
    times = preds[(preds.station == station) & (preds.horizon == 24)].anchor.sort_values()
    day = st.date_input("Date", times.iloc[-1].date(), min_value=times.iloc[0].date(),
                        max_value=times.iloc[-1].date())
    hour = st.slider("Time of day", 0, 23, 8, format="%d:00")
    model = st.radio("Forecast model", list(MODELS))

picked = times[times <= pd.Timestamp(day) + pd.Timedelta(hours=hour)]
anchor = picked.iloc[-1] if len(picked) else times.iloc[0]
col = MODELS[model]
now = preds[(preds.station == station) & (preds.anchor == anchor)].set_index("horizon")

tab1, tab2 = st.tabs(["Forecast", "Accuracy"])
with tab1:
    forecast_page()
with tab2:
    accuracy_page()
