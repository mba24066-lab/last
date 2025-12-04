
import streamlit as st
import numpy as np
import pickle
import json

# ---------------------------------------------------
# Load Model + Feature Columns
# ---------------------------------------------------
with open("rf_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_columns.json", "r") as f:
    feature_columns = json.load(f)

# ---------------------------------------------------
# Custom UI CSS
# ---------------------------------------------------
st.markdown(
    '''
    <style>
        body {
            background: linear-gradient(135deg, #D4E7FE 0%, #FDE2FF 100%);
            font-family: 'Poppins', sans-serif;
        }
        .main-title {
            font-size: 42px;
            font-weight: 700;
            color: #4A0072;
            text-align: center;
            margin-top: -40px;
            text-shadow: 2px 2px 4px #ffffff;
        }
        .sub-title {
            text-align: center;
            font-size: 18px;
            color: #6a1b9a;
            margin-bottom: 30px;
        }
        .prediction-box {
            padding: 20px;
            border-radius: 16px;
            background: rgba(255,255,255,0.75);
            box-shadow: 0 8px 20px rgba(0,0,0,0.2);
            margin-top: 25px;
        }
    </style>
    ''',
    unsafe_allow_html=True
)

# ---------------------------------------------------
# Titles
# ---------------------------------------------------
st.markdown("<h1 class='main-title'>🏡 House Price Prediction</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-title'>ML-powered prediction app</p>", unsafe_allow_html=True)

# ---------------------------------------------------
# Input Widgets
# ---------------------------------------------------
with st.expander("📍 Location Details", expanded=True):
    longitude = st.slider("Longitude", -125.0, -113.0, -120.0)
    latitude = st.slider("Latitude", 32.0, 42.0, 36.0)

with st.expander("🏠 House Structure Details"):
    housing_median_age = st.slider("Housing Median Age", 1, 52, 20)
    total_rooms = st.slider("Total Rooms", 100, 40000, 2000)
    total_bedrooms = st.slider("Total Bedrooms", 50, 10000, 500)

with st.expander("👨‍👩‍👧 Population & Income"):
    population = st.slider("Population", 100, 50000, 1500)
    households = st.slider("Households", 50, 10000, 300)
    median_income = st.slider("Median Income ($10,000s)", 0.0, 15.0, 5.0)

with st.expander("🌊 Ocean Proximity"):
    ocean_proximity = st.selectbox(
        "Select Category",
        ["<1H OCEAN", "INLAND", "NEAR OCEAN", "NEAR BAY", "ISLAND"]
    )

# ---------------------------------------------------
# Build Input Row
# ---------------------------------------------------
input_data = {
    "longitude": longitude,
    "latitude": latitude,
    "housing_median_age": housing_median_age,
    "total_rooms": total_rooms,
    "total_bedrooms": total_bedrooms,
    "population": population,
    "households": households,
    "median_income": median_income,
    "ocean_proximity": ocean_proximity
}

X = np.array([[input_data[col] for col in feature_columns]])

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------
if st.button("🔮 Predict House Price"):
    pred = model.predict(X)[0]

    st.markdown(
        f'''
        <div class="prediction-box">
            <h2>🏠 Estimated House Value</h2>
            <h1 style="color:#4a148c;">${{pred:,.2f}}</h1>
        </div>
        ''',
        unsafe_allow_html=True
    )
