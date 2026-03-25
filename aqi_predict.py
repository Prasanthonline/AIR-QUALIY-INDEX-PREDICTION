# aqi_train.py - Training script for AQI Prediction

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
file_path = "dataset.csv"
df = pd.read_csv(file_path)

# Encode categorical city names
le = LabelEncoder()
df["City"] = le.fit_transform(df["City"])

# Save the Label Encoder
joblib.dump(le, "label_encoder.pkl")

# Select features and target
X = df[["City", "Lat", "Lon", "Rank", "Year"]]
y = df["AQI"]

# Split the data into training (80%) and testing (20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a Random Forest model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Model Performance:\nRMSE: {rmse:.2f}\nR² Score: {r2:.2f}")

# Save the trained model
joblib.dump(model, "aqi_model.pkl")
print("Model and Label Encoder saved successfully!")
