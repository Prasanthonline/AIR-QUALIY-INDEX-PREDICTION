from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model and label encoder
try:
    model = joblib.load("aqi_model.pkl")
    le = joblib.load("label_encoder.pkl")
except Exception as e:
    print("Error loading model or label encoder:", e)
    model, le = None, None

# Prediction function
def predict_aqi(city, lat, lon, rank, year):
    try:
        if city not in le.classes_:
            return None, f"Error: '{city}' not found in training data. Use a known city."

        city_encoded = le.transform([city])[0]  # Encode city name
        input_data = np.array([[city_encoded, lat, lon, rank, year]])  # Convert to array
        predicted_aqi = model.predict(input_data)[0]
        return round(predicted_aqi, 2), None
    except Exception as e:
        return None, f"Prediction Error: {e}"

# Home page with input form
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error_message = None

    if request.method == "POST":
        try:
            city = request.form["city"]
            lat = float(request.form["lat"])
            lon = float(request.form["lon"])
            rank = int(request.form["rank"])
            year = int(request.form["year"])

            # Predict AQI
            prediction, error_message = predict_aqi(city, lat, lon, rank, year)
        except ValueError:
            error_message = "Invalid input! Please enter numeric values for Latitude, Longitude, Rank, and Year."
        except Exception as e:
            error_message = f"An error occurred: {e}"

    return render_template("index.html", prediction=prediction, error=error_message)

if __name__ == "__main__":
    app.run(debug=True)
