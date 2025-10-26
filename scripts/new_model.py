import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import joblib

# === Load dataset ===
df = pd.read_csv(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\dataset and information\C:\Users\Sanved\OneDrive\Desktop\smart agritech\dataset and information\isitgood_final_no_cec.csv")

# === Define features and targets ===
features = [
    "pH", "Moisture", "N", "P", "K", "EC", "Soil_Temp",
    "Rainfall_7d", "Crop_Stage", "Texture", "Crop", "Irrigation_mm"
]

fertilizers = [
    "Urea", "DAP", "MOP", "SSP", "Ammonium_Sulphate",
    "Magnesium_Sulphate", "Zincated_SSP", "Bentonite_Sulphur",
    "Bio_Granules", "Sarathi_Granules", "Humica_Granules"
]

X = df[features]
y = df[fertilizers]

# === Preprocessing ===
numeric_features = ["pH", "Moisture", "N", "P", "K", "EC", "Soil_Temp", "Rainfall_7d", "Irrigation_mm"]
categorical_features = ["Crop_Stage", "Texture", "Crop"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# === Model pipeline ===
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", MultiOutputRegressor(RandomForestRegressor(n_estimators=100, random_state=42)))
])

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# === Evaluate ===
y_pred = pipeline.predict(X_test)
mae_list = []
rmse_list = []
r2_list = []

print("\nEvaluation Metrics per Fertilizer:")
for i, fert in enumerate(fertilizers):
    y_true = y_test.iloc[:, i]
    y_hat = y_pred[:, i]
    mae = mean_absolute_error(y_true, y_hat)
    rmse = np.sqrt(mean_squared_error(y_true, y_hat))
    r2 = r2_score(y_true, y_hat)
    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)
    print(f"{fert}: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.2f}")

print("\nAverage Metrics:")
print(f"Mean MAE: {np.mean(mae_list):.2f}")
print(f"Mean RMSE: {np.mean(rmse_list):.2f}")
print(f"Mean R² Score: {np.mean(r2_list):.2f}")

# === Save model ===
joblib.dump(pipeline, r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\sensor_new_final_satara_full_fertilizer_model.pkl")
print("Model saved as 'sensor_new_final_satara_full_fertilizer_model.pkl'")

# === Visualization ===
plt.figure(figsize=(12, 6))
plt.bar(fertilizers, mae_list, color='skyblue')
plt.ylabel('MAE (kg/ha)')
plt.title('Mean Absolute Error per Fertilizer')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.bar(fertilizers, rmse_list, color='orange')
plt.ylabel('RMSE (kg/ha)')
plt.title('Root Mean Squared Error per Fertilizer')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.bar(fertilizers, r2_list, color='green')
plt.ylabel('R² Score')
plt.title('R² Score per Fertilizer')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Optional: Predicted vs Actual Scatter Plot for top fertilizers
for i, fert in enumerate(["Urea", "DAP", "MOP"]):
    plt.figure()
    plt.scatter(y_test[fert], y_pred[:, fertilizers.index(fert)], alpha=0.5)
    plt.plot([y_test[fert].min(), y_test[fert].max()],
             [y_test[fert].min(), y_test[fert].max()], 'r--')
    plt.title(f"{fert} - Actual vs Predicted")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
