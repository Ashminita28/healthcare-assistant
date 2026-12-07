import matplotlib.pyplot as plt
import streamlit as st

from module_3.data import load_patients, longest_run, split_patients
from module_3.inference import find_trend, forecast, load_model
from module_3.model import WINDOW

st.title("Health Trends")
st.write("Finds the trend in daily glucose readings and predicts the next days.")


get_model = st.cache_resource(load_model)


@st.cache_data
def get_test_patients():
    return split_patients(load_patients())[2]


source = st.radio("Readings", ["Choose a real patient", "Type my own"], horizontal=True)

if source == "Choose a real patient":
    patients = get_test_patients()
    name = st.selectbox("Patient (not used for training)", list(patients))
    readings = longest_run(patients[name]).tolist()[-60:]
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

model, std = get_model()
predicted = forecast(readings, model, std, days)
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


