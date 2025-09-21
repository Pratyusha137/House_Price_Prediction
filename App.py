import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------
# Load the saved model & scaler
# -----------------------------
loaded_model = joblib.load("xgb_house_price_model.pkl")
scaler = joblib.load("scaler.pkl")  # Ensure you saved your StandardScaler

# -----------------------------
# Streamlit App UI
# -----------------------------
st.title("🏠 House Price Prediction App")
st.write("Enter the house details below to predict the price:")

# Example input fields (replace with your dataset features)
room_bed = st.number_input("Bedrooms", min_value=0, max_value=10, value=3)
room_bath = st.number_input("Bathrooms", min_value=0.0, max_value=10.0, value=2.0, step=0.25)
living_measure = st.number_input("Living Area (sqft)", min_value=100.0, max_value=10000.0, value=1500.0)
lot_measure = st.number_input("Lot Size (sqft)", min_value=100.0, max_value=100000.0, value=5000.0)
quality = st.number_input("Quality (1-10)", min_value=1, max_value=10, value=7)
basement = st.number_input("Basement Area (sqft)", min_value=0.0, max_value=5000.0, value=0.0)
yr_built = st.number_input("Year Built", min_value=1800, max_value=2025, value=2000)
yr_renovated = st.number_input("Year Renovated", min_value=0, max_value=2025, value=0)
furnished = st.selectbox("Furnished (0=No, 1=Yes)", [0,1])

# Dummy categorical variables (examples)
ceil_1 = st.selectbox("Ceiling Type 1 (0=No, 1=Yes)", [0,1])
coast_1 = st.selectbox("Coast (0=No, 1=Yes)", [0,1])
condition_2 = st.selectbox("Condition 2 (0=No, 1=Yes)", [0,1])

# -----------------------------
# Create dataframe for prediction
# -----------------------------
input_dict = {
    "room_bed": [room_bed],
    "room_bath": [room_bath],
    "living_measure": [living_measure],
    "lot_measure": [lot_measure],
    "quality": [quality],
    "basement": [basement],
    "yr_built": [yr_built],
    "yr_renovated": [yr_renovated],
    "furnished": [furnished],
    "ceil_1": [ceil_1],
    "coast_1": [coast_1],
    "condition_2": [condition_2]
}

input_df = pd.DataFrame(input_dict)

# -----------------------------
# Align columns with training data
# -----------------------------
train_columns = scaler.feature_names_in_

# Add missing columns with 0
for col in train_columns:
    if col not in input_df.columns:
        input_df[col] = 0

# Keep only training columns (same order)
input_df = input_df[train_columns]

# Ensure input matches training columns
train_columns = scaler.feature_names_in_
input_df = input_df.reindex(columns=train_columns, fill_value=0)

# Scale features safely
input_scaled = scaler.transform(input_df)

# -----------------------------
# Predict
# -----------------------------
if st.button("Predict Price"):
    predicted_price = loaded_model.predict(input_scaled)
    st.success(f"🏠 Predicted House Price: ${predicted_price[0]:,.2f}")
