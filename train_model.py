"""
train_model.py

Run this ONCE to train the Logistic Regression model and save it
(along with the scaler) as .pkl files inside the model/ folder.

Usage:
    python train_model.py
"""

import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# ---- 1. Load the data ----
df = pd.read_csv("heart.csv")
print("Data loaded. Shape:", df.shape)

# ---- 2. Clean the data ----
df = df.drop_duplicates()
if df.isnull().sum().sum() > 0:
    df = df.fillna(df.median(numeric_only=True))
df = df[(df["ca"] <= 3) & (df["thal"] >= 1)]
df = df.reset_index(drop=True)
print("Data cleaned. Shape:", df.shape)

# ---- 3. Split features/target ----
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- 4. Scale features ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- 5. Train the model ----
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)

# ---- 6. Test the model ----
y_pred = model.predict(X_test_scaled)
print("Test Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# ---- 7. Save model + scaler (as two files, inside model/ folder) ----
os.makedirs("model", exist_ok=True)

with open("model/heart_disease_logistic_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/heart_disease_scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

# Also save the exact column order — the API will need this
with open("model/feature_columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("\nSaved:")
print(" - model/heart_disease_logistic_model.pkl")
print(" - model/heart_disease_scaler.pkl")
print(" - model/feature_columns.pkl")
