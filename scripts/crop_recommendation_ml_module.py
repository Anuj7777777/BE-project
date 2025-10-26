import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os


# === LOAD MODEL & ARTIFACTS ===
def load_artifacts():
    model_path = os.path.join("scripts", "models", "crop_recommendation_model.pkl")
    scaler_path = os.path.join("scripts", "models", "crop_scaler.pkl")
    features_path = os.path.join("scripts", "models", "crop_features.pkl")
    label_encoder_path = os.path.join("scripts", "models", "label_encoder_texture.pkl")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    feature_names = joblib.load(features_path)

    le = None
    if os.path.exists(label_encoder_path):
        le = joblib.load(label_encoder_path)

    return model, scaler, feature_names, le


# === MAIN MODULE ===
def run_crop_recommendation_ml_module():
    #st.title("🌾 AI-Powered Crop Recommendation System")
    st.markdown(
        "<h3 style='text-align: center; font-weight: 600;'>🌾 AI-Powered Crop Recommendation System</h3>",
        unsafe_allow_html=True
    )

    

    # Sidebar inputs
    st.sidebar.header("🧪 Input Parameters")

    N = st.sidebar.number_input("Nitrogen (N)", 0.0, 200.0, 50.0)
    P = st.sidebar.number_input("Phosphorus (P)", 0.0, 200.0, 40.0)
    K = st.sidebar.number_input("Potassium (K)", 0.0, 200.0, 40.0)
    pH = st.sidebar.number_input("Soil pH", 3.0, 10.0, 6.5)
    EC = st.sidebar.number_input("Electrical Conductivity (EC)", 0.0, 3.0, 1.0)
    Soil_Temp = st.sidebar.number_input("Soil Temperature (°C)", 5.0, 50.0, 25.0)
    Moisture = st.sidebar.number_input("Soil Moisture (%)", 0.0, 100.0, 35.0)
    Humidity = st.sidebar.number_input("Air Humidity (%)", 0.0, 100.0, 70.0)
    Texture = st.sidebar.selectbox("Soil Texture", ["Clayey", "Sandy", "Loamy", "Silty"])
    Avg_Temp = st.sidebar.number_input("Average Ambient Temp (°C)", 10.0, 45.0, 28.0)
    Rainfall_7d = st.sidebar.number_input("Rainfall (last 7 days) mm", 0.0, 500.0, 40.0)
    Rainfall_30d = st.sidebar.number_input("Rainfall (last 30 days) mm", 0.0, 2000.0, 150.0)
    Sunlight_Hrs = st.sidebar.number_input("Sunlight Hours per day", 0.0, 15.0, 8.0)

    st.sidebar.markdown("---")

    # === Main button (center page) ===
    recommend = st.button("🌱 Recommend Crops")

    if recommend:
        model, scaler, feature_names, le = load_artifacts()

        # Build input DataFrame
        input_data = pd.DataFrame([{
            "N": N, "P": P, "K": K, "pH": pH, "EC": EC, "Texture": Texture,
            "Soil_Temp": Soil_Temp, "Moisture": Moisture, "Humidity": Humidity,
            "Avg_Temp": Avg_Temp, "Rainfall_7d": Rainfall_7d, "Rainfall_30d": Rainfall_30d,
            "Sunlight_Hrs": Sunlight_Hrs
        }])

        # Feature engineering
        input_data["Temperature"] = (input_data["Soil_Temp"] + input_data["Avg_Temp"]) / 2
        input_data["Rainfall"] = (input_data["Rainfall_7d"] + input_data["Rainfall_30d"]) / 2
        input_data["NPK_Ratio"] = (input_data["N"] + 1e-3) / (input_data["P"] + input_data["K"] + 1e-3)
        input_data["Moisture_pH"] = input_data["Moisture"] * input_data["pH"]
        input_data["pH_EC"] = input_data["pH"] * input_data["EC"]
        input_data["TempHumidity"] = input_data["Avg_Temp"] * (input_data["Humidity"] / 100.0)
        input_data["RainTemp"] = input_data["Rainfall_30d"] * (input_data["Soil_Temp"] / 100.0)

        # Encode categorical
        if le is not None and "Texture" in input_data.columns:
            try:
                input_data["Texture"] = le.transform(input_data["Texture"])
            except ValueError:
                st.warning(f"⚠️ Unknown soil texture '{Texture}' — defaulting to mean encoding.")
                input_data["Texture"] = np.mean(le.transform(le.classes_))
        else:
            input_data["Texture"] = input_data["Texture"].map(
                {"Clayey": 0, "Loamy": 1, "Sandy": 2, "Silty": 3}
            ).fillna(1)

        # Align with training columns
        input_data = input_data.reindex(columns=feature_names, fill_value=0)

        # Scale and predict
        input_scaled = scaler.transform(input_data)
        probs = model.predict_proba(input_scaled)[0]
        classes = model.classes_

        # Top 3 predictions
        top_indices = np.argsort(probs)[::-1][:3]
        top_crops = [classes[i] for i in top_indices]

        # === Display ranked preferences ===
        st.subheader("🌿 Top Crop Preferences")

        medals = ["1st Preference", "2nd Preference", "3rd Preference"]

        for i, crop in enumerate(top_crops):
            st.success(f"{medals[i]}: **{crop}**")

        st.write("---")
        
