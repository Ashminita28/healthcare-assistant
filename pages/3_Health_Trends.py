import matplotlib.pyplot as plt
import streamlit as st

from module_3.inference import find_trend, forecast, load_model
from module_3.model import WINDOW
from module_3.simulate import simulate_patient

st.title("Health Trends")
st.write("Finds the trend in daily glucose readings and predicts the next days.")

get_model = st.cache_resource(load_model)

source = st.radio("Readings", ["Simulate a patient", "Type my own"], horizontal=True)

if source == "Simulate a patient":
    start = st.slider("Starting glucose (mg/dL)", 80, 200, 110)
    change = st.slider("Change per day (mg/dL)", -0.5, 0.8, 0.3)
    readings = list(simulate_patient(days=60, start=start, change_per_day=change, seed=1))
else:
    text = st.text_area(
        f"At least {WINDOW} daily readings, separated by commas",
        "110, 114, 117, 112, 108, 105, 109, 113, 118, 119, 114, 110, 107, 111",
    )
    try:
        readings = [float(value) for value in text.split(",") if value.strip()]
    except ValueError:
        st.error("Please enter only numbers separated by commas.")
        st.stop()
    if len(readings) < WINDOW:
        st.error(f"Please enter at least {WINDOW} readings.")
        st.stop()

days = st.slider("Days to predict", 1, 14, 7)

model, mean, std = get_model()
predicted = forecast(readings, model, mean, std, days)
label, slope = find_trend(readings)

left, middle, right = st.columns(3)
left.metric("Trend", label)
middle.metric("Change per day", f"{slope:+.2f} mg/dL")
right.metric(f"Predicted in {days} day(s)", f"{predicted[-1]:.0f} mg/dL")

figure, axis = plt.subplots(figsize=(9, 4))
axis.plot(range(len(readings)), readings, label="Readings")
axis.plot(range(len(readings), len(readings) + days), predicted, "--o", markersize=4, label="Forecast")
axis.set_xlabel("Day")
axis.set_ylabel("Glucose (mg/dL)")
axis.legend()
st.pyplot(figure)


