import streamlit as st

from module_1.inference import load_model, predict_risk

st.title("Health Risk Prediction")
st.write("Estimates the risk of heart disease in the next 10 years.")


get_model = st.cache_resource(load_model)

with st.form("patient"):
    left, right = st.columns(2)
    gender = left.selectbox("Gender", ["Female", "Male"])
    age = left.number_input("Age", 30, 75, 50)
    bmi = left.number_input("BMI", 15.0, 57.0, 25.0)
    cigarettes = left.number_input("Cigarettes per day", 0, 70, 0)
    systolic = right.number_input("Systolic blood pressure (upper)", 80, 295, 120)
    diastolic = right.number_input("Diastolic blood pressure (lower)", 45, 145, 80)
    glucose = right.number_input("Glucose (mg/dL)", 40, 395, 85)
    submitted = st.form_submit_button("Predict")

if submitted and diastolic >= systolic:
    st.error("Systolic pressure must be higher than diastolic pressure.")
elif submitted:
    patient = {
        "male": int(gender == "Male"),
        "age": age,
        "cigsPerDay": cigarettes,
        "sysBP": systolic,
        "diaBP": diastolic,
        "BMI": bmi,
        "glucose": glucose,
    }
    model, preprocessing = get_model()
    risk, is_high = predict_risk(patient, model, preprocessing)

    st.metric("Estimated 10-year risk", f"{risk:.1%}")
    st.progress(risk)
    if is_high:
        st.error(f"Higher risk (above the {preprocessing['threshold']:.0%} threshold)")
    else:
        st.success(f"Lower risk (below the {preprocessing['threshold']:.0%} threshold)")


