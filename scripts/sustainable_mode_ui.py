import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.optimize import linprog

# ==================================================
# STEP 0: LOAD TRAINED MODELS
# ==================================================
fertilizer_model = joblib.load(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\sensor_new_final_satara_full_fertilizer_model.pkl")
recovery_model = joblib.load(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\post_harvest_recovery_model.pkl")  
# ==================================================
# CONFIGURABLE FERTILIZERS
# ==================================================
fertilizer_nutrients = {
    "Urea": {"N": 46},
    "DAP": {"N": 18, "P": 46},
    "MOP": {"K": 60},
    "SSP": {"P": 16, "S": 11},
    "Ammonium_Sulphate": {"N": 20, "S": 24},
    "Magnesium_Sulphate": {"Mg": 9.6, "S": 12},
    "Zincated_SSP": {"P": 16, "S": 11, "Zn": 1},
    "Bentonite_Sulphur": {"S": 90},
    "Sarathi_Granules": {"Ca": 10, "Mg": 5, "S": 10},
}
cost_per_kg = {
    "Urea": 5.38,
    "DAP": 27.0,
    "MOP": 17.0,
    "SSP": 7.24,
    "Ammonium_Sulphate": 17.0,
    "Magnesium_Sulphate": 100.0,
    "Zincated_SSP": 8.5,
    "Bentonite_Sulphur": 25.0,
    "Sarathi_Granules": 20.0,
}
fertilizer_list = list(cost_per_kg.keys())

# ==================================================
# CONFIGURABLE CROPS
# ==================================================
known_crops = [
    'Bajra','Banana','Blueberry','Coconut','Cotton','Custard Apple','Dragon Fruit','French Beans','Ginger','Gram','Green Gram',
    'Groundnut','Guava','Jowar','Linseed','Mango','Matki','Onion','Pomegranate','Potatoes','Rice','Safflower','Sesamum','Sorghum',
    'Soybean','Strawberry','Sugarcane','Tomato','Turmeric','Udid','Wheat'
]
cover_crop_for_crop = {
    "bajra": "Cowpea",
    "banana": "Sunhemp",
    "blueberry": "White Clover",
    "coconut": "Pueraria",
    "cotton": "Vetch",
    "custard apple": "Horse Gram",
    "dragon fruit": "Cowpea",
    "french beans": "Mung Bean",
    "ginger": "Velvet Bean",
    "gram": "Lentil",
    "green gram": "Fenugreek",
    "groundnut": "Sesbania",
    "guava": "Sunnhemp",
    "jowar": "Cowpea",
    "linseed": "Fenugreek",
    "mango": "Pueraria",
    "matki": "Cowpea",
    "onion": "Fenugreek",
    "pomegranate": "Cowpea",
    "potatoes": "Mustard",
    "rice": "Sesbania",
    "safflower": "Fenugreek",
    "sesamum": "Cowpea",
    "sorghum": "Mung Bean",
    "soybean": "Clover",
    "strawberry": "White Clover",
    "sugarcane": "Mung Bean",
    "tomato": "Cowpea",
    "turmeric": "Fenugreek",
    "udid": "Cowpea",
    "wheat": "Clover"
}

# ==================================================
# STREAMLIT STARTS
# ==================================================
st.set_page_config(page_title="Fertilizer and Recovery System", layout="wide")
st.title("🌱 Smart Fertilizer and Recovery System")

with st.sidebar:
    st.header("🧪 Input Soil and Crop Data")
    input_data = {
        "pH": [st.slider("Soil pH", 4.0, 9.0, 6.9)],
        "Moisture": [st.slider("Moisture (%)", 0, 100, 25)],
        "N": [st.slider("Nitrogen (kg/ha)", 0, 300, 100)],
        "P": [st.slider("Phosphorus (kg/ha)", 0, 150, 50)],
        "K": [st.slider("Potassium (kg/ha)", 0, 300, 100)],
        "EC": [st.number_input("Electrical Conductivity (dS/m)", value=0.45)],
        "Rainfall_7d": [st.slider("Rainfall (last 7d, mm)", 0, 200, 50)],
        "Soil_Temp": [st.slider("Soil Temperature (°C)", 10, 45, 28)],
        "Crop_Stage": [st.selectbox("Crop Stage", ["Sowing", "Vegetative", "Flowering", "Harvesting"])],
        "Texture": [st.selectbox("Soil Texture", ["Sandy", "Loamy", "Clay", "Silty"])],
        "Crop": [st.selectbox("Crop", known_crops)],
        "Irrigation_mm": [st.slider("Irrigation (mm)", 0, 100, 20)],
        "Final_Yield": [st.slider("Expected Final Yield (q/ha)", 0, 200, 80)]
    }
    input_df = pd.DataFrame(input_data)

    mode = st.selectbox("🌱 Mode Selection:", ["Normal", "Sustainable"])
    if mode == "Sustainable":
        chem_percentage = st.slider("Chemical Fertilizers (%) for Sustainable Mode", 30, 50, 40)

# ==================================================
# MAIN BUTTON
# ==================================================
if st.button("📊 Generate Recommendation"):
    # STEP 2: CROP VALIDATION
    if input_df["Crop"].iloc[0] not in known_crops:
        st.error("Error: Unsupported crop entered.")
        st.stop()

    # STEP 3: FERTILIZER MODEL PREDICTION
    predicted_doses = fertilizer_model.predict(input_df)[0]

    # STEP 4: APPLY NORMAL / SUSTAINABLE ADJUSTMENT
    adjusted_doses = []
    for fert, dose in zip(fertilizer_list, predicted_doses):
        adjusted_dose = dose
        if mode == "Sustainable":
            if fert == "Urea": adjusted_dose = dose * (chem_percentage / 100.0)
            if fert == "DAP": adjusted_dose = dose * (chem_percentage / 100.0)
            if fert == "MOP": adjusted_dose = dose * (chem_percentage / 100.0)
        adjusted_doses.append(adjusted_dose)

    # STEP 5: DIRECT FERTILIZER PLAN
    st.subheader(f"📦 Model-Recommended Fertilizer Dosage ({mode} Mode):")
    total_predicted_cost = 0
    for fert, dose in zip(fertilizer_list, adjusted_doses):
        if dose > 0.1:
            cost = dose * cost_per_kg[fert]
            total_predicted_cost += cost
            st.markdown(f"<div style='background-color:#111c14;padding:10px;border-radius:10px;margin-bottom:5px;'><b>{fert}</b>: {dose:.1f} kg/ha (Cost: Rs.{cost:.2f})</div>", unsafe_allow_html=True)

    st.success(f"Total Estimated Cost ({mode}): Rs.{total_predicted_cost:.2f}")

    # STEP 6: TOTAL NUTRIENTS
    total_nutrients = {}
    for fert, dose in zip(fertilizer_list, adjusted_doses):
        for nutrient, pct in fertilizer_nutrients.get(fert, {}).items():
            total_nutrients[nutrient] = total_nutrients.get(nutrient, 0) + dose * (pct / 100)

    A, b = [], []
    for nutrient in total_nutrients:
        A.append([fertilizer_nutrients.get(f, {}).get(nutrient, 0) / 100 for f in fertilizer_list])
        b.append(total_nutrients[nutrient])

    res = linprog(
        c=[cost_per_kg[f] for f in fertilizer_list],
        A_ub=[[-x for x in row] for row in A],
        b_ub=[-x for x in b],
        bounds=[(0, None)] * len(fertilizer_list),
        method="highs"
    )
    if res.success:
        st.subheader(f"💰 Cost-Optimized Fertilizer Plan ({mode}): ")
        total_cost = 0
        for fert, qty in zip(fertilizer_list, res.x):
            if qty > 0.1:
                cost = qty * cost_per_kg[fert]
                total_cost += cost
                st.markdown(f"<div style='background-color:#111c14;padding:10px;border-radius:10px;margin-bottom:5px;'><b>{fert}</b>: {qty:.1f} kg/ha (Cost: Rs.{cost:.2f})</div>", unsafe_allow_html=True)
        st.success(f"Total Cost (Cost-Optimized): Rs.{total_cost:.2f}")

    # STEP 7: BIO-ENHANCERS
    crop = input_df["Crop"].iloc[0].strip().lower()
    texture = input_df["Texture"].iloc[0].strip().lower()
    st.markdown("\n### 🌿 Additional Bio-Enhancer Recommendation")
    if mode == "Normal":
        if crop in ['tomato','sugarcane','pomegranate','onion','turmeric','strawberry'] and texture in ['loamy','clay','silty']:
            st.markdown("""
                <div style='background-color:#111c14;padding:10px;border-radius:10px;margin-bottom:5px;'>
                    ✔ <b>Bio_Granules</b>: 15.0 kg/ha (Cost: Rs.180.00) <br/>
                    ✔ <b>Humica_Granules</b>: 20.0 kg/ha (Cost: Rs.200.00) <br/>
                    <span style='color:#aaa;'>These bio-enhancers are advised for your crop and soil type to improve microbial activity and nutrient uptake.</span>
                </div>""", unsafe_allow_html=True
            )
        else:
            st.markdown("""
                <div style='background-color:#111c14;padding:10px;border-radius:10px;margin-bottom:5px;'>
                    ⚪ Bio-enhancers are <b>not required</b> for this crop/soil, but may be optionally used.
                </div>""", unsafe_allow_html=True
            )
    else:
        reduced_chem_factor = chem_percentage / 100.0
        st.markdown(f"""
            <div style='background-color:#111c14;padding:10px;border-radius:10px;margin-bottom:5px;'>
                ✅ <b>FYM/Vermicompost</b>: {1000 * (1-reduced_chem_factor):.1f} kg/ha <br/>
                ✅ <b>Azotobacter</b>: {5 * (1-reduced_chem_factor):.1f} kg/ha (N fixation) <br/>
                ✅ <b>Phosphate Solubilizing Bacteria (PSB)</b>: {5 * (1-reduced_chem_factor):.1f} kg/ha (P solubilization) <br/>
                ✅ <b>Humic Granules</b>: {15 * (1-reduced_chem_factor):.1f} kg/ha (Cost: Rs.180.00) <br/>
                ✅ <b>Bio Granules</b>: {20 * (1-reduced_chem_factor):.1f} kg/ha (Cost: Rs.200.00) <br/>
                <span style='color:#aaa;'>Integrated approach for long‑term soil health and yield stability, replacing ~{100-chem_percentage:.0f}% of chemical usage.</span>
            </div>""", unsafe_allow_html=True)

    # ==================================================
    # STEP 8: POST-HARVEST RECOVERY PLAN (USING recovery_model!)
    # ==================================================

    recovery_data = {
        "Final_pH": [input_data["pH"][0]],
        "Final_EC": [input_data["EC"][0]],
        "Final_N": [input_data["N"][0]],
        "Final_P": [input_data["P"][0]],
        "Final_K": [input_data["K"][0]],
        "Final_Moisture": [input_data["Moisture"][0]],
        "Final_Soil_Temp": [input_data["Soil_Temp"][0]],
        "Final_Crop": [input_data["Crop"][0]],
        "Final_Crop_Stage": ["Harvesting"],
        "Final_Irrig_mm": [input_data["Irrigation_mm"][0]],
        "Final_Yield": [input_data["Final_Yield"][0]]
    }
    recovery_df = pd.DataFrame(recovery_data)

    recovery_predictions = recovery_model.predict(recovery_df)

    recovery_targets = [
        "Additional_N",
        "Additional_P",
        "Additional_K",
        "Additional_OM",
        "Additional_Ca",
        "Additional_Mg",
        "Additional_S",
    ]

    recovery_results = dict(zip(recovery_targets, recovery_predictions[0]))
    recovery_plan = []
    user_crop = input_data["Crop"][0].lower()
    final_yield = input_data["Final_Yield"][0]

    # ➕ ✅ FYM/Vermicompost (Based on Final Yield)
    # Final_Yield range -> FYM/Vermicompost range (in t/ha): roughly 2–15 t/ha
    if final_yield <= 30:
        fym_t_ha = np.random.uniform(2, 4)  # 2–4 t/ha for low yielding fields
    elif final_yield <= 80:
        fym_t_ha = np.random.uniform(4, 8)  # 4–8 t/ha for average yielding fields
    elif final_yield <= 150:
        fym_t_ha = np.random.uniform(8, 12)  # 8–12 t/ha for high yielding fields
    else:
        fym_t_ha = np.random.uniform(12, 15)  # 12–15 t/ha for very high yielding fields

    fym_cost_min = fym_t_ha * 1500  # Rs.1500 per t (low estimate for FYM)
    fym_cost_max = fym_t_ha * 3000  # Rs.3000 per t (high estimate for FYM)

    recovery_plan.append(f"✅ Apply ~{fym_t_ha:.1f} t/ha FYM/Vermicompost for long‑term soil health and replenishing organic matter.")

    # ➕ ✅ Additional P Recovery
    if recovery_results.get("Additional_P", 0) > 1:
        recovery_plan.append(f"✅ Apply ~{recovery_results['Additional_P']:.1f} kg/ha Rock Phosphate (for replenishing phosphorus) ")

    # ➕ ✅ Additional Ca Recovery
    if recovery_results.get("Additional_Ca", 0) > 1:
        recovery_plan.append(f"✅ Apply ~{recovery_results['Additional_Ca']:.1f} kg/ha Zinc (for micronutrient recovery) ")

    # ✅ Cover crop
    cover_crop = cover_crop_for_crop.get(user_crop, "Generic Cover Crop")
    recovery_plan.append(f"✅ Cover crop: {cover_crop}")

    st.markdown("\n### 🌱 POST-HARVEST RECOVERY PLAN (Dynamic & Realistic): ")
    for line in recovery_plan:
        st.markdown(f"<div style='background-color:#111c14;padding:10px;border-radius:10px;margin-bottom:5px;'>{line}</div>", unsafe_allow_html=True)
    