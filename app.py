from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# load model
model = joblib.load("uber_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = [
        float(request.form["pickup_longitude"]),
        float(request.form["pickup_latitude"]),
        float(request.form["dropoff_longitude"]),
        float(request.form["dropoff_latitude"]),
        float(request.form["passenger_count"]),
    ]

    prediction = model.predict([data])[0]

    return render_template("index.html", result=round(prediction, 2))

if __name__ == "__main__":
    app.run(debug=True)
