import os
import joblib
import numpy as np
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "knn_model.pkl"))
scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))

st.set_page_config(page_title="Penguin Species Predictor", page_icon="🐧")
st.title("🐧 Penguin Species Predictor")
st.write("KNN model diye penguin-er species predict koro.")

bill_length = st.number_input("Bill Length (mm)", min_value=0.0, value=44.0, step=0.1)
bill_depth = st.number_input("Bill Depth (mm)", min_value=0.0, value=17.0, step=0.1)
flipper_length = st.number_input("Flipper Length (mm)", min_value=0.0, value=200.0, step=1.0)
body_mass = st.number_input("Body Mass (g)", min_value=0.0, value=4000.0, step=50.0)

if st.button("Predict Species"):
    data = np.array([[bill_length, bill_depth, flipper_length, body_mass]])
    data_scaled = scaler.transform(data)   # same saved scaler
    prediction = model.predict(data_scaled)[0]
    st.success(f"Predicted Species: **{prediction}**")


import streamlit as st
import pandas as pd

st.title("🐧 Penguin Classification App")

st.write("Welcome to my Machine Learning Project!")

st.header("Penguin Information")

bill_length = st.number_input(
    "Bill Length (mm)", min_value=0.0, value=45.0
)

bill_depth = st.number_input(
    "Bill Depth (mm)", min_value=0.0, value=17.0
)

flipper_length = st.number_input(
    "Flipper Length (mm)", min_value=0.0, value=200.0
)

body_mass = st.number_input(
    "Body Mass (g)", min_value=0, value=4000
)

if st.button("Predict"):
    st.success("Your input data is ready!")
    st.write({
        "Bill Length": bill_length,
        "Bill Depth": bill_depth,
        "Flipper Length": flipper_length,
        "Body Mass": body_mass
    })
