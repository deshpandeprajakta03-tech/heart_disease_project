

import os


from dotenv import load_dotenv

# Load variables from the .env file into the environment
load_dotenv()

# ---- Model file paths ----
MODEL_PATH = os.path.join("model", "heart_disease_logistic_model.pkl")
SCALER_PATH = os.path.join("model", "heart_disease_scaler.pkl")
FEATURE_COLUMNS_PATH = os.path.join("model", "feature_columns.pkl")

# ---- MongoDB settings (values come from .env, not hardcoded here) ----
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = os.getenv("DB_NAME", "heart_disease_db")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "predictions")
