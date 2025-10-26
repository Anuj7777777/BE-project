# app.py (modified)
import streamlit as st
from scripts.fertilizer_module import run_fertilizer_module
from scripts.shelf_life_module import run_shelf_life_module
from scripts.crop_recommendation_ml_module import run_crop_recommendation_ml_module


st.set_page_config(page_title="Agri Intelligence", layout="wide")
st.markdown(
    "<h1 style='text-align: center; font-size: 48px; font-weight: 700; margin-top: -20px;'>🚜 Agri Intelligence Suite</h1>",
    unsafe_allow_html=True
)


# Sidebar Navigation
option = st.sidebar.radio("Select Module", [
    "Fertilizer and Recovery System",
    "Post-Harvest Storage / Shelf-Life",
    "Crop Recommendation"
])

# Route to selected module
if option == "Fertilizer and Recovery System":
    run_fertilizer_module()
elif option == "Post-Harvest Storage / Shelf-Life":
    run_shelf_life_module()
elif option == "Crop Recommendation":
    run_crop_recommendation_ml_module()