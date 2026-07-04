

from flask import Flask, request, jsonify, render_template
from pymongo import MongoClient
from datetime import datetime
import pickle
import pandas as pd

import config

app = Flask(__name__)

# ---------------------------------------------------------------
# 1. Load the trained model, scaler, and feature column order
#    (this happens ONCE, when the server starts — not per request)
# ---------------------------------------------------------------
with open(config.MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(config.SCALER_PATH, "rb") as f:
    scaler = pickle.load(f)

with open(config.FEATURE_COLUMNS_PATH, "rb") as f:
    feature_columns = pickle.load(f)

print("Model, scaler, and feature columns loaded successfully.")

# ---------------------------------------------------------------
# 2. Connect to MongoDB (also happens once, at startup)
# ---------------------------------------------------------------
client = MongoClient(
    config.MONGO_URI,
    serverSelectionTimeoutMS=5000,
    connectTimeoutMS=5000,
    socketTimeoutMS=5000
)
db = client[config.DB_NAME]
collection = db[config.COLLECTION_NAME]

print(f"Connected to MongoDB database '{config.DB_NAME}', collection '{config.COLLECTION_NAME}'.")


# ---------------------------------------------------------------
# 3. Health check route — visit this in a browser to confirm
#    the API is alive
# ---------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


# ---------------------------------------------------------------
# 4. Prediction route
#    Expects a JSON body like:
#    {
#        "age": 58, "gender": 1, "cp": 0, "trestbps": 130, "chol": 246,
#        "fbs": 0, "restecg": 0, "thalach": 152, "exang": 0, "oldpeak": 1.0,
#        "slope": 1, "ca": 0, "thal": 2
#    }
# ---------------------------------------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.get_json()

        if input_data is None:
            return jsonify({"error": "Request body must be JSON."}), 400

        # Make sure every required field is present
        missing_fields = [col for col in feature_columns if col not in input_data]
        if missing_fields:
            return jsonify({"error": f"Missing fields: {missing_fields}"}), 400

        # Build a DataFrame in the exact column order the model expects
        patient_df = pd.DataFrame([{col: input_data[col] for col in feature_columns}])

        # Scale it using the SAME scaler used during training
        patient_scaled = scaler.transform(patient_df)

        # Predict
        prediction = int(model.predict(patient_scaled)[0])
        probability = float(model.predict_proba(patient_scaled)[0][1])

        result = "Heart Disease" if prediction == 1 else "No Heart Disease"

        # ---- Save this record into MongoDB ----
        record = {
            "input": input_data,
            "prediction": prediction,
            "prediction_label": result,
            "probability": round(probability, 4),
            "created_at": datetime.utcnow()
        }
        try:
            inserted = collection.insert_one(record)
            mongo_id = str(inserted.inserted_id)
        except Exception:
            mongo_id = "unavailable"

        return jsonify({
            "prediction": prediction,
            "prediction_label": result,
            "probability": round(probability, 4),
            "mongodb_record_id": mongo_id
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------
# 5. HTML form prediction route
# ---------------------------------------------------------------
@app.route("/predict_form", methods=["POST"])
def predict_form():
    try:
        input_data = {col: float(request.form[col]) for col in feature_columns}
        patient_df = pd.DataFrame([input_data])
        patient_scaled = scaler.transform(patient_df)
        prediction = int(model.predict(patient_scaled)[0])
        probability = float(model.predict_proba(patient_scaled)[0][1])
        result_label = "Heart Disease" if prediction == 1 else "No Heart Disease"
        record = {
            "input": input_data,
            "prediction": prediction,
            "prediction_label": result_label,
            "probability": round(probability, 4),
            "created_at": datetime.utcnow()
        }
        try:
            collection.insert_one(record)
        except Exception:
            pass
        return render_template("index.html",
            result={"prediction": prediction, "prediction_label": result_label, "probability": round(probability, 4)},
            form=input_data
        )
    except Exception as e:
        return render_template("index.html",
            result={"prediction": -1, "prediction_label": f"Error: {str(e)}", "probability": 0},
            form=request.form
        )


# ---------------------------------------------------------------
# 6. Bonus route — view all saved predictions from MongoDB
# ---------------------------------------------------------------
@app.route("/records", methods=["GET"])
def get_records():
    try:
        records = list(collection.find({}, {"_id": 0}))
        for r in records:
            if "created_at" in r:
                r["created_at"] = r["created_at"].strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        records = []
    if request.headers.get("Accept", "").startswith("application/json"):
        return jsonify(records)
    return render_template("records.html", records=records)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
