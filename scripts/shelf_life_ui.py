import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import date

# =====================
# Load Trained Model
# =====================
shelf_model = joblib.load(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\shelf_life_predictor.pkl")

# =====================
# Crop List (As per original system)
# =====================
known_crops = [
    'Bajra', 'Banana', 'Blueberry', 'Coconut', 'Cotton', 'Custard Apple', 'Dragon Fruit',
    'French Beans', 'Ginger', 'Gram', 'Green Gram', 'Groundnut', 'Guava', 'Jowar',
    'Linseed', 'Mango', 'Matki', 'Onion', 'Pomegranate', 'Potatoes', 'Rice', 'Safflower',
    'Sesamum', 'Sorghum', 'Soybean', 'Strawberry', 'Sugarcane', 'Tomato', 'Turmeric',
    'Udid', 'Wheat'
]

# =====================
# Sidebar UI
# =====================
st.sidebar.header("🏬 Post-Harvest Storage Info")

crop = st.sidebar.selectbox("Stored Crop", known_crops)
quantity = st.sidebar.number_input("Harvested Quantity (kg)", min_value=0)
storage_type = st.sidebar.selectbox("Storage Type", ["Ambient", "Cold", "Controlled Atmosphere"])
packaging = st.sidebar.selectbox("Packaging Type", ["Gunny Bag", "Plastic Crate", "Loose", "Net Bag"])
storage_date = st.sidebar.date_input("Storage Start Date")

temp = st.sidebar.slider("Storage Temperature (°C)", 0.0, 40.0, 20.0)
humidity = st.sidebar.slider("Humidity (%)", 30.0, 100.0, 65.0)
moisture = st.sidebar.slider("Initial Moisture (%)", 40.0, 90.0, 65.0)
maturity = st.sidebar.slider("Maturity Index (0.6 = early, 1.0 = mature)", 0.6, 1.0, 0.9)

# =====================
# Prediction Logic
# =====================
st.set_page_config(page_title=" POST-HARVEST STORAGE / SHELF-LIFE SYSTEM", layout="wide")
st.title("⚙️ POST-HARVEST STORAGE /⏳ SHELF-LIFE SYSTEM")
if st.button("📦 Predict Spoilage Risk"):
    days_stored = (date.today() - storage_date).days

    shelf_input = pd.DataFrame([{
        "Crop": crop,
        "Storage_Type": storage_type,
        "Packaging_Type": packaging,
        "Temperature_C": temp,
        "Humidity_%": humidity,
        "Initial_Moisture_%": moisture,
        "Maturity_Index": maturity,
        "Storage_Duration_Days": days_stored
    }])

    spoilage = shelf_model.predict(shelf_input)[0]
    remaining_quality = max(0, 100 - spoilage)

    # Results Display
    st.subheader("📊 Shelf-Life Prediction")
    st.write(f"🕒 Days Stored: **{days_stored}**")
    st.write(f"💀 Estimated Spoilage: **{spoilage:.2f}%**")
    st.write(f"✅ Remaining Quality: **{remaining_quality:.2f}%**")

    if remaining_quality < 30:
        st.warning("⚠️ Crop is nearing spoilage! Consider selling or processing urgently.")
    elif remaining_quality < 60:
        st.info("🟡 Moderate quality. Monitor closely.")
    else:
        st.success("🟢 Crop is in good condition.")

    # Inventory Log
    log_file = r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\dataset and information\storage_log.csv"
    entry = {
        "Crop": crop,
        "Quantity (kg)": quantity,
        "Storage Type": storage_type,
        "Stored Since": storage_date,
        "Days Stored": days_stored,
        "Spoilage (%)": round(spoilage, 2),
        "Remaining Quality (%)": round(remaining_quality, 2)
    }

    if os.path.exists(log_file):
        df_log = pd.read_csv(log_file)
        df_log = pd.concat([df_log, pd.DataFrame([entry])], ignore_index=True)
    else:
        df_log = pd.DataFrame([entry])

    df_log.to_csv(log_file, index=False)

    st.subheader("📋 Warehouse Storage Log")
    st.dataframe(df_log.tail(10))
