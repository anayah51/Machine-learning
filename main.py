import pandas as pd
from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# --- Trained model load karo ---
pipe = pickle.load(open("model.pkl", "rb"))   # make sure model.pkl same folder me ho

# Dataset load karo (sirf locations ke liye)
data = pd.read_csv("Bengaluru_House_Data.csv")

@app.route("/")
def index():
    # NaN hatao aur unique locations bhejo template me
    locations = sorted(data['location'].dropna().astype(str).unique())
    return render_template("index.html", locations=locations)

@app.route("/predict", methods=["POST"])
def predict():
    location = request.form.get("location")
    bhk = request.form.get("bhk")
    bath = request.form.get("bath")
    sqft = request.form.get("total_sqft")

    # Validation
    if not location or not bhk or not bath or not sqft:
        return "⚠️ Please fill all fields correctly!"

    # Type cast
    try:
        bhk = int(bhk)
        bath = int(bath)
        sqft = float(sqft)
    except ValueError:
        return "⚠️ Invalid input! Please enter numbers only."

    # Input DataFrame
    input_df = pd.DataFrame([[location, sqft, bath, bhk]],
                            columns=['location', 'total_sqft', 'bath', 'BHK'])
    
    # Prediction
    prediction = pipe.predict(input_df)[0]

    return f"Predicted Price: {round(prediction, 2)} Lakhs"

if __name__ == "__main__":
    app.run(debug=True)