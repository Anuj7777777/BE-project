import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# ========== Load Dataset ==========
df = pd.read_csv(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\dataset and information\shelf_life_dataset_with_max_shelf_life.csv")

# ========== Define Crop Shelf Life ==========
CROP_MAX_SHELF_LIFE = {
    'Banana': 9, 'Wheat': 365, 'Tomato': 7, 'Potatoes': 150, 'Onion': 120, 'Mango': 14,
    'Strawberry': 5, 'Guava': 7, 'Cotton': 365, 'Soybean': 270, 'Groundnut': 180,
    'Turmeric': 270, 'Ginger': 180, 'Dragon Fruit': 10, 'Bajra': 180, 'Jowar': 180,
    'Sugarcane': 5, 'Blueberry': 7, 'Custard Apple': 5, 'French Beans': 7,
    'Green Gram': 180, 'Rice': 365, 'Udid': 270, 'Matki': 180, 'Gram': 270,
    'Pomegranate': 90, 'Linseed': 180, 'Sesamum': 150, 'Sorghum': 180,
    'Safflower': 150, 'Coconut': 180
}

# Add Max_Shelf_Life
df["Max_Shelf_Life"] = df["Crop"].map(CROP_MAX_SHELF_LIFE)
df = df.dropna(subset=["Max_Shelf_Life"]).copy()

# ========== Features & Target ==========
features = [
    "Crop", "Storage_Type", "Packaging_Type", "Temperature_C", "Humidity_%",
    "Initial_Moisture_%", "Maturity_Index", "Storage_Duration_Days", "Max_Shelf_Life"
]
target = "Spoilage_Percentage"

X = df[features]
y = df[target]

# ========== Feature Types ==========
categorical = ["Crop", "Storage_Type", "Packaging_Type"]
numerical = ["Temperature_C", "Humidity_%", "Initial_Moisture_%",
             "Maturity_Index", "Storage_Duration_Days", "Max_Shelf_Life"]

# ========== Preprocessing ==========
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# ========== Monotonic Constraint ==========
# Enforce spoilage to increase with Storage_Duration_Days (index 4 in `numerical`)
monotonic_constraints = [0] * len(numerical)
monotonic_constraints[numerical.index("Storage_Duration_Days")] = 1

xgb_reg = xgb.XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=6,
    random_state=42,
    objective='reg:squarederror',
    monotone_constraints=tuple(monotonic_constraints)
)

# ========== Build Pipeline ==========
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", xgb_reg)
])

# ========== Split & Train ==========
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# ========== Evaluate ==========
y_pred = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"XGBoost with Monotonic Constraint")
print(f" - MAE: {mae:.2f}%")
print(f" - R² Score: {r2:.3f}")

# ========== Save the Model ==========
joblib.dump(pipeline, r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\xgb_monotonic_shelf_life_predictor.pkl")
