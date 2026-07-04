# Heart Disease Prediction — Logistic Regression + MongoDB + Azure

A simple end-to-end ML project: train a Logistic Regression model on heart
disease data, serve it through a Flask API, save every prediction into
MongoDB, and deploy it to Azure.

## Folder Structure

```
heart_disease_project/
├── app.py                  # Flask API (loads model, predicts, saves to MongoDB)
├── config.py                # Central settings (paths + MongoDB connection)
├── train_model.py           # Run once to train and save the model
├── requirements.txt         # Python packages needed
├── startup.txt               # Azure App Service startup command
├── .env                      # Real MongoDB credentials (NOT pushed to GitHub)
├── .env.example              # Template showing what .env should contain
├── .gitignore                 # Tells Git to ignore .env, __pycache__, etc.
├── heart.csv                  # Dataset
└── model/                     # Created automatically by train_model.py
    ├── heart_disease_logistic_model.pkl
    ├── heart_disease_scaler.pkl
    └── feature_columns.pkl
```

## Step 1 — Set Up in VS Code

1. Create a new folder, e.g. `heart_disease_project`
2. Open it in VS Code
3. Add all the files above (copy-paste each file's content — they're all in this chat)
4. Open a terminal in VS Code (`Ctrl + ~`) and create a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate        # Windows
   source venv/bin/activate     # Mac/Linux
   ```
5. Install everything:
   ```
   pip install -r requirements.txt
   ```

## Step 2 — Configure MongoDB

1. Copy `.env.example` to a new file called `.env`
2. Open `.env` and replace the placeholder with your real MongoDB connection string:
   - **MongoDB Atlas (cloud):** get this from Atlas dashboard → Connect → "Connect your application"
   - **Local MongoDB:** use `mongodb://localhost:27017/`

## Step 3 — Train the Model

Run this once:
```
python train_model.py
```
This creates the `model/` folder with three `.pkl` files inside.

## Step 4 — Run the API Locally

```
python app.py
```
The API will start at `http://localhost:5000`

Test it:
- Open `http://localhost:5000/` in a browser → should show `{"status": "ok", ...}`
- Send a prediction request (using a tool like Postman, or `curl`):
  ```
  curl -X POST http://localhost:5000/predict \
    -H "Content-Type: application/json" \
    -d "{\"age\":58,\"gender\":1,\"cp\":0,\"trestbps\":130,\"chol\":246,\"fbs\":0,\"restecg\":0,\"thalach\":152,\"exang\":0,\"oldpeak\":1.0,\"slope\":1,\"ca\":0,\"thal\":2}"
  ```
- Check saved records: `http://localhost:5000/records`

Every prediction you make gets automatically saved into your MongoDB collection.

## Step 5 — Push to GitHub

```
git init
git add .
git commit -m "Heart disease prediction project"
git branch -M main
git remote add origin https://github.com/yourusername/your-repo-name.git
git push -u origin main
```

Because of `.gitignore`, your real `.env` (with your password) will **not**
be uploaded — only `.env.example` will be, which is safe.

## Step 6 — Deploy to Azure

1. Create an **Azure App Service** (choose Python as the runtime)
2. Connect it to your GitHub repo (Deployment Center → GitHub)
3. In Azure App Service → **Configuration** → **Application settings**, add
   your environment variables manually (since `.env` isn't uploaded):
   - `MONGO_URI`
   - `DB_NAME`
   - `COLLECTION_NAME`
4. In **Configuration** → **General settings** → **Startup Command**, enter
   the content of `startup.txt`:
   ```
   gunicorn --bind=0.0.0.0 --timeout 600 app:app
   ```
5. Save — Azure will install `requirements.txt` automatically and start your API.

Your live API will be available at:
```
https://your-app-name.azurewebsites.net/
```

## Notes

- `train_model.py` only needs to be run once (locally) — the `.pkl` files it
  creates should be pushed to GitHub too, so Azure doesn't need to retrain.
- Keep `requirements.txt` versions matching what you trained with, so the
  model loads correctly wherever it's deployed.
