import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report

# === PATHS ===
DATA_PATH = os.path.join(os.path.dirname(__file__), "../dataset and information/crop_data_realworld_v5 (1).csv")
SAVE_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(SAVE_DIR, exist_ok=True)

print(f" Loading dataset: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f" Loaded dataset with shape: {df.shape}")

# === Encode categorical columns ===
cat_cols = ["Texture"]
encoders = {}

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# === Define Features and Target ===
X = df.drop("Crop", axis=1)
y = df["Crop"]

# === Split Data ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# === Scale Numerical Features ===
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# === Initialize CatBoost ===
model = CatBoostClassifier(
    iterations=500,
    depth=8,
    learning_rate=0.05,
    loss_function="MultiClass",
    verbose=0,
    random_seed=42
)

# === Cross-validation ===
print("\n Running 5-Fold Stratified Cross-Validation...\n")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy")

for i, score in enumerate(cv_scores, 1):
    print(f"Fold {i} -> Accuracy: {score:.4f}")
print(f"\n Mean CV Accuracy: {np.mean(cv_scores):.4f}\n")

# === Train Final Model ===
print(" Training final model on full training data...\n")
model.fit(X_train_scaled, y_train)

# === Evaluate on Test Set ===
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print("\n===  Final Evaluation on Test Set ===")
print(f"Test Accuracy: {acc:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# === Save Artifacts ===
joblib.dump(model, os.path.join(SAVE_DIR, "crop_recommendation_model.pkl"))
joblib.dump(scaler, os.path.join(SAVE_DIR, "crop_scaler.pkl"))
joblib.dump(list(X.columns), os.path.join(SAVE_DIR, "crop_features.pkl"))
joblib.dump(encoders, os.path.join(SAVE_DIR, "crop_encoders.pkl"))  # 👈 Save encoder

print(f"\n Saved model and artifacts to: {SAVE_DIR}")
