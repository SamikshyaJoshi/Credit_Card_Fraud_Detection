import streamlit as st
import tensorflow as tf
import joblib
import pandas as pd
import numpy as np

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="centered")

@st.cache_resource
def load_model_files():
    model = tf.keras.models.load_model("fraud_detection_model.keras")
    preprocessor = joblib.load("preprocessor.pkl")
    config = joblib.load("model_config.pkl")
    return model, preprocessor, config

model, preprocessor, config = load_model_files()

st.title("💳 Credit Card Fraud Detection")
st.write("Enter transaction details below to evaluate fraud risk.")

ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
categories_list = list(ohe.categories_[0])
genders_list = list(ohe.categories_[1])
states_list = list(ohe.categories_[2])

# Quick preset buttons to test both behaviors
col_p1, col_p2 = st.columns(2)
if col_p1.button("Fill Typical Legitimate Sample", use_container_width=True):
    st.session_state.update({
        "amt": 45.0, "category": "grocery_pos", "gender": "F", "state": "TX",
        "city_pop": 50000, "age": 38, "hour": 14, "day_of_week": 2, "month": 6, "distance": 5.0
    })
if col_p2.button("Fill High-Risk Fraud Sample", use_container_width=True):
    st.session_state.update({
        "amt": 1250.0, "category": "shopping_net", "gender": "M", "state": "NY",
        "city_pop": 150000, "age": 42, "hour": 2, "day_of_week": 6, "month": 12, "distance": 150.0
    })

with st.form("fraud_form"):
    col1, col2 = st.columns(2)

    with col1:
        amt = st.number_input("Transaction Amount ($)", min_value=0.0, value=st.session_state.get("amt", 50.0), step=10.0)
        category = st.selectbox("Merchant Category", categories_list, index=categories_list.index(st.session_state.get("category", categories_list[0])))
        gender = st.selectbox("Cardholder Gender", genders_list, index=genders_list.index(st.session_state.get("gender", genders_list[0])))
        state = st.selectbox("State", states_list, index=states_list.index(st.session_state.get("state", states_list[0])))
        city_pop = st.number_input("City Population", min_value=0, value=st.session_state.get("city_pop", 50000), step=1000)

    with col2:
        age = st.number_input("Cardholder Age", min_value=18, max_value=120, value=st.session_state.get("age", 35))
        hour = st.slider("Hour of Day (0–23)", 0, 23, st.session_state.get("hour", 14))
        day_of_week = st.selectbox(
            "Day of Week",
            options=[0, 1, 2, 3, 4, 5, 6],
            index=st.session_state.get("day_of_week", 0),
            format_func=lambda x: ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][x],
        )
        month = st.slider("Month (1–12)", 1, 12, st.session_state.get("month", 6))
        distance = st.number_input("Distance from Home (km/miles)", min_value=0.0, value=st.session_state.get("distance", 10.0), step=1.0)

    submitted = st.form_submit_button("Predict Fraud Risk", use_container_width=True)

if submitted:
    log_amt = np.log1p(amt)
    is_night = 1 if (hour >= 22 or hour <= 5) else 0

    input_df = pd.DataFrame([{
        "amt": amt,
        "city_pop": city_pop,
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "age": age,
        "log_amt": log_amt,
        "is_night": is_night,
        "distance": distance,
        "category": category,
        "gender": gender,
        "state": state,
    }])

    X_processed = preprocessor.transform(input_df)
    if hasattr(X_processed, "toarray"):
        X_processed = X_processed.toarray()
    X_processed = np.asarray(X_processed, dtype=np.float32)

    fraud_prob = float(model.predict(X_processed, verbose=0)[0][0])
    threshold = float(config.get("threshold", 0.5))

    st.divider()
    st.metric(
        "Fraud Probability",
        f"{fraud_prob * 100:.4f}%",
        delta=f"Decision Threshold: {threshold * 100:.2f}%",
        delta_color="off",
    )

    if fraud_prob >= threshold:
        st.error("🚨 **High Risk: Fraudulent Transaction Detected**")
    else:
        st.success("✅ **Low Risk: Legitimate Transaction**")