import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib
from math import sqrt

# ========== Load Dataset ==========
df = pd.read_csv(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\dataset and information\sugarcane_uniform_120_days.csv")

# ========== Define Crop Shelf Life ==========
CROP_MAX_SHELF_LIFE = {
    'Banana': 9, 'Wheat': 365, 'Tomato': 7, 'Potatoes': 150, 'Onion': 120, 'Mango': 14,
    'Strawberry': 5, 'Guava': 7, 'Cotton': 365, 'Soybean': 270, 'Groundnut': 180,
    'Turmeric': 270, 'Ginger': 180, 'Dragon Fruit': 10, 'Bajra': 180, 'Jowar': 180,
    'Sugarcane': 120, 'Blueberry': 7, 'Custard Apple': 5, 'French Beans': 7,
    'Green Gram': 180, 'Rice': 365, 'Udid': 270, 'Matki': 180, 'Gram': 270,
    'Pomegranate': 90, 'Linseed': 180, 'Sesamum': 150, 'Sorghum': 180,
    'Safflower': 150, 'Coconut': 180
}

# Map max shelf life to data and drop rows missing it
df["Max_Shelf_Life"] = df["Crop"].map(CROP_MAX_SHELF_LIFE)
df = df.dropna(subset=["Max_Shelf_Life"]).copy()

# ========== Add Shelf Life Exceed Features ==========
df["Exceeded_Shelf_Life"] = (df["Storage_Duration_Days"] > df["Max_Shelf_Life"]).astype(int)
df["Days_Over_Shelf_Life"] = (df["Storage_Duration_Days"] - df["Max_Shelf_Life"]).clip(lower=0)

# ========== Add Interaction Features ==========
df["Crop_Storage"] = df["Crop"] + "_" + df["Storage_Type"]
df["Crop_Packaging"] = df["Crop"] + "_" + df["Packaging_Type"]

# ========== Features & Target ==========
features = [
    "Crop", "Storage_Type", "Packaging_Type", "Temperature_C", "Humidity_%",
    "Initial_Moisture_%", "Maturity_Index", "Storage_Duration_Days", "Max_Shelf_Life",
    "Exceeded_Shelf_Life", "Days_Over_Shelf_Life", "Crop_Storage", "Crop_Packaging"
]
target = "Spoilage_Percentage"

X = df[features]
y = df[target]

categorical = ["Crop", "Storage_Type", "Packaging_Type", "Exceeded_Shelf_Life", "Crop_Storage", "Crop_Packaging"]
numerical = ["Temperature_C", "Humidity_%", "Initial_Moisture_%",
             "Maturity_Index", "Storage_Duration_Days", "Max_Shelf_Life", "Days_Over_Shelf_Life"]

# ========== Preprocessing ==========
preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# ========== Monotonic Constraint ==========
monotonic_constraints = [0] * len(numerical)
monotonic_constraints[numerical.index("Storage_Duration_Days")] = 1
monotonic_constraints[numerical.index("Days_Over_Shelf_Life")] = 1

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

# ========== Train & Test Split ==========
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# ========== Predict & Evaluate ==========
y_pred = pipeline.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("XGBoost with Monotonic Constraint and Shelf Life Features")
print(f" - MAE: {mae:.2f}%")
print(f" - RMSE: {rmse:.2f}%")
print(f" - R² Score: {r2:.3f}")

# ========== Evaluate Per Crop ==========
print("\nPer-Crop Performance:")
for crop in df["Crop"].unique():
    idx = X_test["Crop"] == crop
    if idx.sum() > 5:  # only if enough samples
        print(f"{crop}: MAE={mean_absolute_error(y_test[idx], y_pred[idx]):.2f}, R2={r2_score(y_test[idx], y_pred[idx]):.3f}")

# ========== Visualizations ==========
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
plt.xlabel("Actual Spoilage (%)")
plt.ylabel("Predicted Spoilage (%)")
plt.title("Actual vs Predicted Spoilage")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
errors = y_test - y_pred
plt.hist(errors, bins=20, color='gray', edgecolor='black')
plt.title("Prediction Error Distribution")
plt.xlabel("Error (Actual - Predicted)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.show()

# ========== Save Model ==========
joblib.dump(pipeline, r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\updated_shelf_life_predictor.pkl")
print("\nModel saved as updated_shelf_life_predictor.pkl")
