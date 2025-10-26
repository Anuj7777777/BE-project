import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import date

def run_shelf_life_module():
    # Load Model
    shelf_model = joblib.load(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\updated_shelf_life_predictor.pkl")

    known_crops = [
        'Sugarcane', 'Bajra', 'Banana', 'Blueberry', 'Coconut', 'Cotton', 'Custard Apple', 'Dragon Fruit',
        'French Beans', 'Ginger', 'Gram', 'Green Gram', 'Groundnut', 'Guava', 'Jowar',
        'Linseed', 'Mango', 'Matki', 'Onion', 'Pomegranate', 'Potatoes', 'Rice', 'Safflower',
        'Sesamum', 'Sorghum', 'Soybean', 'Strawberry', 'Tomato', 'Turmeric',
        'Udid', 'Wheat'
    ]

    CROP_MAX_SHELF_LIFE = {
        'Banana': 9, 'Wheat': 365, 'Tomato': 7, 'Potatoes': 150, 'Onion': 120, 'Mango': 14,
        'Strawberry': 5, 'Guava': 7, 'Cotton': 365, 'Soybean': 270, 'Groundnut': 180,
        'Turmeric': 270, 'Ginger': 180, 'Dragon Fruit': 10, 'Bajra': 180, 'Jowar': 180,
        'Sugarcane': 120, 'Blueberry': 7, 'Custard Apple': 5, 'French Beans': 7,
        'Green Gram': 180, 'Rice': 365, 'Udid': 270, 'Matki': 180, 'Gram': 270,
        'Pomegranate': 90, 'Linseed': 180, 'Sesamum': 150, 'Sorghum': 180,
        'Safflower': 150, 'Coconut': 180
    }

    st.sidebar.header("🏭 Post-Harvest Storage Info")

    crop = st.sidebar.selectbox("Stored Crop", known_crops)
    quantity = st.sidebar.number_input("Harvested Quantity (kg)", min_value=0)
    storage_type = st.sidebar.selectbox("Storage Type", ["Ambient", "Cold", "Controlled Atmosphere"])
    packaging = st.sidebar.selectbox("Packaging Type", ["Gunny Bag", "Plastic Crate", "Loose", "Net Bag"])
    storage_date = st.sidebar.date_input("Storage Start Date")

    temp = st.sidebar.slider("Storage Temperature (°C)", 0.0, 40.0, 20.0)
    humidity = st.sidebar.slider("Humidity (%)", 30.0, 100.0, 65.0)
    moisture = st.sidebar.slider("Initial Moisture (%)", 10.0, 90.0, 65.0)
    maturity = st.sidebar.slider("Maturity Index (0.6 = early, 1.0 = mature)", 0.6, 1.0, 0.9)

    max_shelf_life = CROP_MAX_SHELF_LIFE.get(crop, 90)
    st.sidebar.markdown(f"🧾 Typical Shelf Life: `{max_shelf_life} days`")

    st.markdown(
        "<h3 style='text-align: center; font-weight: 600;'>⚙️ POST-HARVEST STORAGE /⏳ SHELF-LIFE SYSTEM</h3>",
        unsafe_allow_html=True
    )

    # Updated spoilage logic for consistent, realistic spoilage
    def adjusted_spoilage(predicted, days_stored, max_shelf_life, crop):
        if crop == 'Sugarcane':
            spoilage_rate_per_day = 100 / max_shelf_life  # Linear spoilage ramp
            estimated_spoilage = spoilage_rate_per_day * days_stored
            adjusted = max(predicted, estimated_spoilage)
            return min(99.0, adjusted)  # Cap at 99% before hard spoilage
        else:
            days_over = max(0, days_stored - max_shelf_life)
            rate = 20  # Rapid spoilage for perishables
            adjusted = predicted + (rate * days_over)
            return min(100.0, adjusted)

    if st.button("📦 Predict Spoilage Risk"):
        if storage_date > date.today():
            st.error("📅 Storage date cannot be in the future.")
            return

        days_stored = (date.today() - storage_date).days
        exceeded_shelf_life = int(days_stored > max_shelf_life)
        days_over_shelf_life = max(0, days_stored - max_shelf_life)
        crop_storage = f"{crop}_{storage_type}"
        crop_packaging = f"{crop}_{packaging}"

        shelf_input = pd.DataFrame([{
            "Crop": crop,
            "Storage_Type": storage_type,
            "Packaging_Type": packaging,
            "Temperature_C": temp,
            "Humidity_%": humidity,
            "Initial_Moisture_%": moisture,
            "Maturity_Index": maturity,
            "Storage_Duration_Days": days_stored,
            "Max_Shelf_Life": max_shelf_life,
            "Exceeded_Shelf_Life": exceeded_shelf_life,
            "Days_Over_Shelf_Life": days_over_shelf_life,
            "Crop_Storage": crop_storage,
            "Crop_Packaging": crop_packaging
        }])

        predicted_spoilage = shelf_model.predict(shelf_input)[0]
        spoilage = max(0.0, min(100.0, predicted_spoilage))

        # Spoilage logic with strict Sugarcane cutoff
        if crop == 'Sugarcane':
            if days_stored > max_shelf_life:
                spoilage = 100.0
            else:
                spoilage = adjusted_spoilage(spoilage, days_stored, max_shelf_life, crop)
        else:
            if days_stored > max_shelf_life:
                spoilage = 100.0
            else:
                spoilage = adjusted_spoilage(spoilage, days_stored, max_shelf_life, crop)

        # Prevent spoilage decrease between checks
        if 'prev_spoilage' not in st.session_state:
            st.session_state.prev_spoilage = 0.0

        spoilage = max(spoilage, st.session_state.prev_spoilage)
        st.session_state.prev_spoilage = spoilage

        remaining_quality = max(0.0, 100 - spoilage)

        st.subheader("📊 Shelf-Life Prediction")
        st.write(f"🕒 Days Stored: **{days_stored}**")
        st.write(f"💀 Estimated Spoilage: **{spoilage:.2f}%**")
        st.write(f"✅ Remaining Quality: **{remaining_quality:.2f}%**")

        if spoilage >= 100:
            st.error("❌ Crop completely spoiled. Not sellable.")
        elif spoilage >= 90:
            st.error("❌ Crop heavily spoiled. Discard recommended.")
        elif spoilage >= 60:
            st.warning("⚠️ Heavily spoiled. Urgent decision needed.")
        elif spoilage >= 30:
            st.info("🟡 Moderate quality. Monitor closely.")
        else:
            st.success("🟢 Crop is in good condition.")

        # Storage Log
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
