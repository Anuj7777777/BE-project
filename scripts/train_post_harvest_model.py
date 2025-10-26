import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# =========================
#  LOAD DATA
# =========================
df = pd.read_csv(r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\dataset and information\clean_realistic_post_harvest_with_grape.csv")

# =========================
#  DEFINE INPUTS & TARGETS
# =========================
input_columns = [
    "Final_pH", "Final_EC", "Final_N", "Final_P", "Final_K",
    "Final_Moisture", "Final_Soil_Temp", "Final_Crop",
    "Final_Crop_Stage", "Final_Irrig_mm", "Final_Yield"
]

target_columns = [
    "Additional_N", "Additional_P", "Additional_K",
    "Additional_OM", "Additional_Ca", "Additional_Mg",
    "Additional_S"
]

X = df[input_columns]
y = df[target_columns]

# =========================
#  PREPROCESSING
# =========================
numeric_features = [
    "Final_pH", "Final_EC", "Final_N", "Final_P", "Final_K",
    "Final_Moisture", "Final_Soil_Temp", "Final_Irrig_mm", "Final_Yield"
]
categorical_features = ["Final_Crop", "Final_Crop_Stage"]

preprocessor = ColumnTransformer(transformers=[
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

# =========================
#  MODEL
# =========================
model = RandomForestRegressor(n_estimators=100, random_state=42)
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", MultiOutputRegressor(model))
])

# =========================
#  TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================
#  TRAIN MODEL
# =========================
pipeline.fit(X_train, y_train)

# =========================
#  EVALUATION
# =========================
y_pred = pipeline.predict(X_test)

mae_values = []
rmse_values = []
r2_values = []

print("\nEvaluation Metrics per Nutrient:")
for i, target_name in enumerate(target_columns):
    y_true = y_test.iloc[:, i]
    y_hat = y_pred[:, i]
    mae = mean_absolute_error(y_true, y_hat)
    rmse = np.sqrt(mean_squared_error(y_true, y_hat))
    r2 = r2_score(y_true, y_hat)
    mae_values.append(mae)
    rmse_values.append(rmse)
    r2_values.append(r2)
    print(f"{target_name}: MAE={mae:.2f}, RMSE={rmse:.2f}, R²={r2:.2f}")

print("\nAverage Metrics:")
print(f"Mean MAE: {np.mean(mae_values):.2f}")
print(f"Mean RMSE: {np.mean(rmse_values):.2f}")
print(f"Mean R² Score: {np.mean(r2_values):.2f}")

# === Visualizations ===
plt.figure(figsize=(12, 6))
plt.bar(target_columns, mae_values, color='skyblue')
plt.ylabel('MAE')
plt.title('Mean Absolute Error per Nutrient')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.bar(target_columns, rmse_values, color='orange')
plt.ylabel('RMSE')
plt.title('Root Mean Squared Error per Nutrient')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

plt.figure(figsize=(12, 6))
plt.bar(target_columns, r2_values, color='green')
plt.ylabel('R² Score')
plt.title('R² Score per Nutrient')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# === Optional Scatter Plots ===
for fert in ["Additional_N", "Additional_P", "Additional_K"]:
    idx = target_columns.index(fert)
    plt.figure()
    plt.scatter(y_test[fert], y_pred[:, idx], alpha=0.5)
    plt.plot([y_test[fert].min(), y_test[fert].max()],
             [y_test[fert].min(), y_test[fert].max()], 'r--')
    plt.title(f"{fert} - Actual vs Predicted")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# =========================
#  SAVE MODEL
# =========================
joblib.dump(pipeline, r"C:\Users\Sanved\OneDrive\Desktop\smart agritech\models\grape_post_harvest_recovery_model.pkl")
print("\nModel saved as post_harvest_recovery_model.pkl")

# =========================
#  FEATURE IMPORTANCE
# =========================
model_rf = pipeline.named_steps["regressor"].estimators_[0]
feature_names_num = numeric_features
feature_names_cat = list(pipeline.named_steps["preprocessor"]
                         .named_transformers_["cat"]
                         .get_feature_names_out(categorical_features))
all_feature_names = feature_names_num + feature_names_cat

importances = model_rf.feature_importances_
feature_importance_df = pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
feature_importance_df = feature_importance_df.sort_values(by="Importance", ascending=False)

print("\nFeature Importance (Additional_N prediction):")
print(feature_importance_df)

# === Plot Feature Importances ===
feature_importance_df.plot(kind="barh", x="Feature", y="Importance", figsize=(12, 6))
plt.title("Feature Importance for Additional_N")
plt.xlabel("Importance Score")
plt.ylabel("Feature Name")
plt.tight_layout()
plt.show()
