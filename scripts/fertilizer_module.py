import streamlit as st
import pandas as pd
import numpy as np
import joblib
from scipy.optimize import linprog
import os

# -----------------------------
# Paths (change if needed)
# -----------------------------
CSC_PATH = r"C:\Users\Sanved\OneDrive\Desktop\grape smart agritech\dataset and information\crop_soil_climate_matrix_expanded.csv"
FERT_MODEL_PATH = r"C:\Users\Sanved\OneDrive\Desktop\grape smart agritech\models\sensor_new_final_satara_full_fertilizer_model.pkl"
REC_MODEL_PATH = r"C:\Users\Sanved\OneDrive\Desktop\grape smart agritech\models\post_harvest_recovery_model.pkl"

# -----------------------------
# Load CSC Matrix
# -----------------------------
if os.path.exists(CSC_PATH):
    csc_matrix = pd.read_csv(CSC_PATH)
    csc_matrix["Crop_norm"] = csc_matrix["Crop"].astype(str).str.strip().str.lower()
    csc_matrix["Soil_norm"] = csc_matrix["Soil_Type"].astype(str).str.strip().str.lower()
    csc_matrix["Stage_norm"] = csc_matrix["Stage"].astype(str).str.strip().str.lower()
else:
    csc_matrix = pd.DataFrame()

# -----------------------------
# Static fallback caps
# -----------------------------
static_fert_caps = {
    "Urea": 400, "DAP": 300, "MOP": 250, "SSP": 500,
    "Ammonium_Sulphate": 100, "Magnesium_Sulphate": 25,
    "Zincated_SSP": 30, "Bentonite_Sulphur": 25, "Sarathi_Granules": 50,
}

# -----------------------------
# Fertilizer nutrients (% content)
# -----------------------------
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
    # ML labels may include Bio_Granules / Humica_Granules but we treat those separately (no nutrient mapping)
}

# -----------------------------
# Fertilizer costs (Rs/kg)
# -----------------------------
cost_per_kg = {
    "Urea": 5.38, "DAP": 27.0, "MOP": 17.0, "SSP": 7.24,
    "Ammonium_Sulphate": 17.0, "Magnesium_Sulphate": 100.0,
    "Zincated_SSP": 8.5, "Bentonite_Sulphur": 25.0, "Sarathi_Granules": 20.0,
}
fertilizer_list = list(cost_per_kg.keys())

# -----------------------------
# Known crops
# -----------------------------
known_crops = [
    'Sugarcane','Bajra','Banana','Blueberry','Coconut','Cotton','Custard Apple',
    'Dragon Fruit','French Beans','Ginger','Gram','Green Gram','Groundnut','Guava',
    'Jowar','Linseed','Mango','Matki','Onion','Grape','Pomegranate','Potatoes','Rice',
    'Safflower','Sesamum','Sorghum','Soybean','Strawberry','Tomato','Turmeric','Udid','Wheat'
]

# -----------------------------
# Cover crop mapping
# -----------------------------
cover_crop_for_crop = {
    "bajra": "Cowpea", "banana": "Sunhemp", "blueberry": "White Clover", "coconut": "Pueraria",
    "cotton": "Vetch", "custard apple": "Horse Gram", "dragon fruit": "Cowpea", "french beans": "Mung Bean",
    "ginger": "Velvet Bean", "gram": "Lentil", "green gram": "Fenugreek", "groundnut": "Sesbania",
    "guava": "Sunnhemp", "jowar": "Cowpea", "linseed": "Fenugreek", "mango": "Pueraria", "matki": "Cowpea",
    "onion": "Fenugreek", "pomegranate": "Cowpea", "potatoes": "Mustard", "rice": "Sesbania",
    "safflower": "Fenugreek", "sesamum": "Cowpea", "sorghum": "Mung Bean", "soybean": "Clover",
    "strawberry": "White Clover", "sugarcane": "Mung Bean", "tomato": "Cowpea", "turmeric": "Fenugreek",
    "udid": "Cowpea", "wheat": "Clover", "grape": "Crimson Clover"
}

# -----------------------------
# Soil texture multipliers (affects nutrient retention for CSC gap calculation)
# -----------------------------
texture_multipliers = {
    "sandy": {"N": 1.2, "P": 1.15, "K": 1.25},
    "loamy": {"N": 1.0, "P": 1.0, "K": 1.0},
    "clay": {"N": 0.9, "P": 0.95, "K": 0.9},
    "silty": {"N": 1.05, "P": 1.0, "K": 1.05},
}

# -----------------------------
# Stage fractions (CSC-only)
# -----------------------------
stage_factors = {
    "sowing": 0.35,
    "vegetative": 0.6,
    "flowering": 0.8,
    "harvesting": 0.4,
}

# -----------------------------
# Dynamic caps per crop (anchor to CSC recommended needs)
# -----------------------------
def derive_dynamic_caps(csc_row):
    try:
        N_req = float(csc_row["N_need_kg_ha"])
        P_req = float(csc_row["P_need_kg_ha"])
        K_req = float(csc_row["K_need_kg_ha"])
        caps = {
            "Urea": min(static_fert_caps["Urea"], (1.2 * N_req) / (fertilizer_nutrients["Urea"]["N"]/100)),
            "DAP": min(static_fert_caps["DAP"], (1.2 * P_req) / (fertilizer_nutrients["DAP"]["P"]/100)),
            "MOP": min(static_fert_caps["MOP"], (1.2 * K_req) / (fertilizer_nutrients["MOP"]["K"]/100)),
        }
        return {**static_fert_caps, **caps}
    except Exception:
        return static_fert_caps

# -----------------------------
# Helper for styled display
# -----------------------------
def display_card(fert, dose, cost=None):
    style = "background-color:#00814D;padding:10px;border-radius:10px;margin-bottom:5px;color:white;"
    if cost is not None:
        st.markdown(f"<div style='{style}'><b>{fert}</b>: {dose:.1f} kg/ha (Cost: Rs.{cost:.2f})</div>", unsafe_allow_html=True)
    else:
        st.markdown(f"<div style='{style}'><b>{fert}</b>: {dose:.1f} kg/ha</div>", unsafe_allow_html=True)

# -----------------------------
# Main module
# -----------------------------
def run_fertilizer_module():
    # load models (fail gracefully)
    try:
        fertilizer_model = joblib.load(FERT_MODEL_PATH)
    except Exception as e:
        st.error(f"Failed to load fertilizer model at {FERT_MODEL_PATH}: {e}")
        fertilizer_model = None

    try:
        recovery_model = joblib.load(REC_MODEL_PATH)
    except Exception as e:
        st.warning(f"Failed to load recovery model at {REC_MODEL_PATH}: {e}")
        recovery_model = None

    st.markdown("<h3 style='text-align: center; font-weight: 600;'>🌱 Smart Fertilizer and Recovery System</h3>", unsafe_allow_html=True)

    # Sidebar inputs
    with st.sidebar:
        st.header("🧪 Input Soil and Crop Data")
        input_data = {
            "pH": [st.slider("Soil pH", 4.0, 9.0, 6.9)],
            "Moisture": [st.slider("Moisture (%)", 0, 100, 25)],
            "N": [st.slider("Nitrogen ", 0, 300, 100)],
            "P": [st.slider("Phosphorus ", 0, 150, 50)],
            "K": [st.slider("Potassium ", 0, 300, 100)],
            "EC": [st.number_input("Electrical Conductivity ", value=0.45)],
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

    # Button to produce recommendation
    if st.button("📊 Generate Recommendation"):
        crop = input_df["Crop"].iloc[0].strip().lower()
        soil = input_df["Texture"].iloc[0].strip().lower()
        stage = input_df["Crop_Stage"].iloc[0].strip().lower()

        # -----------------------------
        # ML Stage (per-stage predictions)
        # -----------------------------
        if fertilizer_model is None:
            st.error("Fertilizer model not loaded; cannot produce ML predictions.")
            return

        predicted_doses = fertilizer_model.predict(input_df)[0]
        # Some models may output columns not present in cost list; clip to those we know costs for
        ml_doses = {}
        # build mapping between model output order and fertilizer_list assumption:
        # assumption: model outputs the same order used in training. If your model uses different ordering,
        # adapt here.
        for fert, dose in zip(fertilizer_list, predicted_doses[:len(fertilizer_list)]):
            ml_doses[fert] = float(max(dose, 0.0))

        # -----------------------------
        # CSC lookup
        # -----------------------------
        csc_row = csc_matrix[
            (csc_matrix["Crop_norm"] == crop) &
            (csc_matrix["Soil_norm"] == soil) &
            (csc_matrix["Stage_norm"] == stage)
        ]
        if csc_row.empty:
            csc_row = csc_matrix[csc_matrix["Crop_norm"] == crop]

        # -----------------------------
        # Gap scaling (CSC only, stage-adjusted)
        # -----------------------------
        # Start with ML doses (do not re-scale ML by stage)
        fertilizer_adjusted = {k: float(v) for k, v in ml_doses.items()}

        if not csc_row.empty:
            N_req = float(csc_row.iloc[0].get("N_need_kg_ha", 0))
            P_req = float(csc_row.iloc[0].get("P_need_kg_ha", 0))
            K_req = float(csc_row.iloc[0].get("K_need_kg_ha", 0))
            availN, availP, availK = input_df["N"].iloc[0], input_df["P"].iloc[0], input_df["K"].iloc[0]

            tex_mult = texture_multipliers.get(soil, {"N":1.0,"P":1.0,"K":1.0})
            stage_factor = stage_factors.get(stage, 1.0)  # USED ONLY FOR CSC GAPS

            # compute CSC gaps for current stage (kg/ha)
            N_gap = max((N_req - availN) * tex_mult["N"] * stage_factor, 0.0)
            P_gap = max((P_req - availP) * tex_mult["P"] * stage_factor, 0.0)
            K_gap = max((K_req - availK) * tex_mult["K"] * stage_factor, 0.0)

            # Convert nutrient gaps to product kg/ha (blend strategy)
            # We add these to ML predictions (hybrid = ML + CSC-correction).
            # The blending weights chosen are simple heuristics and can be tuned.
            try:
                fertilizer_adjusted["Urea"] = fertilizer_adjusted.get("Urea", 0.0) + (N_gap * 0.60) / (fertilizer_nutrients["Urea"]["N"]/100)
                fertilizer_adjusted["Ammonium_Sulphate"] = fertilizer_adjusted.get("Ammonium_Sulphate", 0.0) + (N_gap * 0.25) / (fertilizer_nutrients["Ammonium_Sulphate"]["N"]/100)
                fertilizer_adjusted["DAP"] = fertilizer_adjusted.get("DAP", 0.0) + (P_gap * 0.70) / (fertilizer_nutrients["DAP"]["P"]/100)
                fertilizer_adjusted["SSP"] = fertilizer_adjusted.get("SSP", 0.0) + (P_gap * 0.30) / (fertilizer_nutrients["SSP"]["P"]/100)
                fertilizer_adjusted["MOP"] = fertilizer_adjusted.get("MOP", 0.0) + (K_gap) / (fertilizer_nutrients["MOP"]["K"]/100)
            except KeyError:
                # defensive: if some nutrient mapping is missing, skip that conversion
                pass

            # apply dynamic caps based on CSC baseline
            caps = derive_dynamic_caps(csc_row.iloc[0])
            notes_list = []
            for fert in list(fertilizer_adjusted.keys()):
                cap_val = caps.get(fert, None)
                if cap_val is not None and fertilizer_adjusted[fert] > cap_val:
                    notes_list.append(f"{fert} capped at {cap_val:.1f} kg/ha")
                    fertilizer_adjusted[fert] = cap_val
        else:
            caps = static_fert_caps
            notes_list = []

        # -----------------------------
        # Sustainable mode: reduce chemical fertilizer portion only
        # (non-chemical bio granules left unchanged)
        # -----------------------------
        if mode == "Sustainable":
            chem_fraction = chem_percentage / 100.0
            # reduce only main chemical fertilizers (Urea, DAP, MOP, SSP, Ammonium_Sulphate)
            for fert in ["Urea", "DAP", "MOP", "SSP", "Ammonium_Sulphate"]:
                if fert in fertilizer_adjusted:
                    fertilizer_adjusted[fert] *= chem_fraction

        # -----------------------------
        # Final output (display)
        # -----------------------------
        st.subheader("📦 Final Fertilizer Recommendation (Improved Layered Hybrid)")
        total_cost = 0.0
        for fert in sorted(fertilizer_adjusted.keys()):
            dose = float(fertilizer_adjusted[fert])
            # If cost known compute; else show without cost
            if fert in cost_per_kg:
                cost = dose * cost_per_kg[fert]
                total_cost += cost
                if dose > 0.1:
                    display_card(fert, dose, cost)
            else:
                if dose > 0.1:
                    display_card(fert, dose, None)
        st.success(f"Total Estimated Cost ({mode}): Rs.{total_cost:.2f}")
        if notes_list:
            st.info("; ".join(notes_list))

        # -----------------------------
        # Expanders: CSC baseline, ML raw prediction, cost-optimized plan
        # -----------------------------
        """with st.expander("🔬 CSC Baseline Info"):
            if not csc_row.empty:
                st.info(f"Baseline: N={N_req} kg/ha, P={P_req} kg/ha, K={K_req} kg/ha (Stage factor={stage_factor})")
                st.json({"Texture multiplier": tex_mult, "Stage_factor": stage_factor, "N_gap": N_gap, "P_gap": P_gap, "K_gap": K_gap})
            else:
                st.warning("⚠️ No CSC baseline found (we rely on ML predictions only).")

        with st.expander("🤖 ML Raw Prediction (per-stage labels)"):
            for fert, dose in ml_doses.items():
                if fert in cost_per_kg:
                    display_card(fert, dose, dose * cost_per_kg[fert])
                else:
                    display_card(fert, dose, None)"""

        with st.expander("💰 Cost-Optimized Plan (balanced)"):
            # Build nutrient totals from fertilizer_adjusted and re-optimize composition to minimize cost
            total_nutrients = {}
            for fert, dose in fertilizer_adjusted.items():
                for nutrient, pct in fertilizer_nutrients.get(fert, {}).items():
                    total_nutrients[nutrient] = total_nutrients.get(nutrient, 0.0) + dose * (pct / 100.0)

            if total_nutrients:
                A, b = [], []
                for nutrient in total_nutrients:
                    A.append([fertilizer_nutrients.get(f, {}).get(nutrient, 0) / 100.0 for f in fertilizer_list])
                    b.append(total_nutrients[nutrient])
                res = linprog(
                    c=[cost_per_kg[f] for f in fertilizer_list],
                    A_ub=[[-x for x in row] for row in A],
                    b_ub=[-x for x in b],
                    bounds=[(0, None)] * len(fertilizer_list),
                    method="highs"
                )
                if res.success:
                    total_cost_opt = 0.0
                    for fert, qty in zip(fertilizer_list, res.x):
                        if qty > 0.1:
                            display_card(fert, qty, qty * cost_per_kg[fert])
                            total_cost_opt += qty * cost_per_kg[fert]
                    st.success(f"Optimized Cost (meeting nutrient totals): Rs.{total_cost_opt:.2f}")
                else:
                    st.warning("Cost optimization failed (solver issue).")
            else:
                st.info("No nutrient totals available to optimize (no fertilizer adjustments computed).")

        # -----------------------------
        # Bio-enhancer suggestions
        # -----------------------------
        with st.expander("🌿 Bio-Enhancer Recommendation"):
            texture = soil
            if mode == "Normal":
                if crop in ['tomato','sugarcane','pomegranate','onion','turmeric','strawberry'] and texture in ['loamy','clay','silty']:
                    display_card("Bio_Granules", 15.0, None)
                    display_card("Humica_Granules", 20.0, None)
                else:
                    st.markdown("⚪ Bio-enhancers optional for this crop/texture.")
            else:
                reduced_chem_factor = chem_percentage / 100.0
                display_card("FYM/Vermicompost", 1000*(1-reduced_chem_factor), None)
                display_card("Azotobacter", 5*(1-reduced_chem_factor), None)
                display_card("PSB", 5*(1-reduced_chem_factor), None)
                display_card("Humic Granules", 15*(1-reduced_chem_factor), None)
                display_card("Bio Granules", 20*(1-reduced_chem_factor), None)

        # -----------------------------
        # Post-harvest recovery plan (if recovery model is available)
        # -----------------------------
        with st.expander("🌱 Post-Harvest Recovery Plan"):
            recovery_data = {
                "Final_pH": [input_data["pH"][0]], "Final_EC": [input_data["EC"][0]],
                "Final_N": [input_data["N"][0]], "Final_P": [input_data["P"][0]], "Final_K": [input_data["K"][0]],
                "Final_Moisture": [input_data["Moisture"][0]], "Final_Soil_Temp": [input_data["Soil_Temp"][0]],
                "Final_Crop": [input_data["Crop"][0]], "Final_Crop_Stage": ["Harvesting"],
                "Final_Irrig_mm": [input_data["Irrigation_mm"][0]], "Final_Yield": [input_data["Final_Yield"][0]]
            }
            recovery_df = pd.DataFrame(recovery_data)
            if recovery_model is not None:
                try:
                    recovery_predictions = recovery_model.predict(recovery_df)
                    recovery_targets = ["Additional_N", "Additional_P", "Additional_K", "Additional_OM", "Additional_Ca", "Additional_Mg", "Additional_S"]
                    recovery_results = dict(zip(recovery_targets, recovery_predictions[0]))
                except Exception:
                    recovery_results = {}
            else:
                recovery_results = {}

            # heuristic FYM
            final_yield = input_data["Final_Yield"][0]
            if final_yield <= 30:
                fym_t_ha = np.random.uniform(2, 4)
            elif final_yield <= 80:
                fym_t_ha = np.random.uniform(4, 8)
            elif final_yield <= 150:
                fym_t_ha = np.random.uniform(8, 12)
            else:
                fym_t_ha = np.random.uniform(12, 15)

            recovery_plan = [f"FYM/Vermicompost ~{fym_t_ha:.1f} t/ha"]
            if recovery_results.get("Additional_P", 0) > 1:
                recovery_plan.append(f"Rock Phosphate ~{recovery_results['Additional_P']:.1f} kg/ha")
            if recovery_results.get("Additional_Ca", 0) > 1:
                recovery_plan.append(f"Apply Calcium/Zinc as needed ~{recovery_results['Additional_Ca']:.1f} kg/ha")

            cover_crop = cover_crop_for_crop.get(crop, "Generic Cover Crop")
            recovery_plan.append(f"Cover crop: {cover_crop}")

            for item in recovery_plan:
                st.markdown(
                    f"<div style='background-color:#00814D;padding:10px;border-radius:10px;margin-bottom:5px;color:white;'><b>{item}</b></div>",
                    unsafe_allow_html=True
                )


