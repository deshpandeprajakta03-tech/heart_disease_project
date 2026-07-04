# Heart Disease Prediction System

## Project Overview

The Heart Disease Prediction System is a Machine Learning based web application developed using Python and Flask. It predicts whether a patient is likely to have heart disease based on medical information entered by the user.

The application also stores every prediction in a MongoDB database so that previous prediction records can be viewed later.

---

## Features

- Heart disease prediction using a trained Logistic Regression model
- Simple and user-friendly web interface
- REST API for prediction
- Stores prediction history in MongoDB
- View all saved prediction records
- Responsive HTML and CSS based frontend

---

## Technologies Used

- Python
- Flask
- HTML
- CSS
- Machine Learning
- Scikit-learn
- Pandas
- MongoDB
- Git
- GitHub
- Azure App Service

---

## Project Structure

```
heart_disease_project/
│
├── model/
│   ├── heart_disease_logistic_model.pkl
│   ├── heart_disease_scaler.pkl
│   └── feature_columns.pkl
│
├── static/
│   └── style.css
│
├── templates/
│   ├── index.html
│   └── records.html
│
├── app.py
├── config.py
├── train_model.py
├── requirements.txt
├── startup.txt
├── heart.csv
├── .env.example
├── .gitignore
└── README.md
```

---

## How the Project Works

1. User enters patient information.
2. The Flask application receives the input.
3. The trained machine learning model predicts the result.
4. The prediction and probability are displayed.
5. The prediction details are stored in MongoDB.
6. Previous prediction records can be viewed from the Records page.

---

## API Endpoints

### Home

```
GET /
```

Displays the main application page.

---

### Predict

```
POST /predict
```

Accepts patient information and returns the prediction result.

---

### Records

```
GET /records
```

Displays all prediction records stored in MongoDB.

---

## Machine Learning Model

The prediction model was trained using the Heart Disease dataset.

Algorithm used:

- Logistic Regression

The project also uses:

- StandardScaler
- Pickle files for model storage

---

## Database

MongoDB is used to store:

- Patient input
- Prediction result
- Prediction probability
- Date and time of prediction

---

## Future Improvements

- User Login System
- JWT Authentication
- Better Dashboard
- Charts for prediction history
- Input validation
- Improved UI design

---


