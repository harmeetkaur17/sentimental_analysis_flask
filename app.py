from flask import Flask, request, jsonify, render_template
import joblib
import csv
from datetime import datetime

LOG_FILE = "logs/predictions.csv"

app = Flask(__name__)

# load model & vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["text"]

    # convert text → numeric
    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)[0]
    sentiment = "Positive 😊" if prediction == 1 else "Negative 😞"

    with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([datetime.now(), text, prediction])


    return render_template("index.html", text=text, sentiment=sentiment)

if __name__ == "__main__":
    app.run(debug=True)