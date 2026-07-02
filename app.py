import streamlit as st
import pandas as pd
import pickle

# Load model
with open("house_ridge_model.pkl", "rb") as f:
    model = pickle.load(f)

# Load scaler
with open("house_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Load feature names
with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")

st.title("🏠 House Price Prediction using Ridge Regression")

st.write("Enter the details below to predict the house price.")

# ---------------- Numeric Inputs ---------------- #

longitude = st.number_input("Longitude", value=-122.23)
latitude = st.number_input("Latitude", value=37.88)

housing_median_age = st.number_input(
    "Housing Median Age",
    min_value=1.0,
    value=41.0
)

total_rooms = st.number_input(
    "Total Rooms",
    min_value=1.0,
    value=880.0
)

total_bedrooms = st.number_input(
    "Total Bedrooms",
    min_value=1.0,
    value=129.0
)

population = st.number_input(
    "Population",
    min_value=1.0,
    value=322.0
)

households = st.number_input(
    "Households",
    min_value=1.0,
    value=126.0
)

median_income = st.number_input(
    "Median Income",
    min_value=0.0,
    value=8.3252
)

# ---------------- Categorical ---------------- #

ocean = st.selectbox(
    "Ocean Proximity",
    (
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    )
)

# ---------------- Prediction ---------------- #

if st.button("Predict House Price"):

    data = {col: 0 for col in feature_names}

    # Numerical Features
    data["longitude"] = longitude
    data["latitude"] = latitude
    data["housing_median_age"] = housing_median_age
    data["total_rooms"] = total_rooms
    data["total_bedrooms"] = total_bedrooms
    data["population"] = population
    data["households"] = households
    data["median_income"] = median_income

    # One-Hot Encoding
    dummy_col = f"ocean_proximity_{ocean}"

    if dummy_col in data:
        data[dummy_col] = 1

    # DataFrame
    input_df = pd.DataFrame([data])

    # Arrange columns exactly as training
    input_df = input_df[feature_names]

    # Scale
    input_scaled = scaler.transform(input_df)

    # Prediction
    prediction = model.predict(input_scaled)[0]

    st.success(f"🏠 Predicted House Price: ${prediction:,.2f}")
