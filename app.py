from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load Models
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "purchase_model.pkl"), "rb") as file:
    purchase_model = pickle.load(file)

with open(os.path.join(BASE_DIR, "product_model.pkl"), "rb") as file:
    product_model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    income = float(request.form["income"])
    children = int(request.form["children"])
    shopping_score = float(request.form["shopping_score"])
    discount = float(request.form["discount"])

    marital_status = request.form["marital_status"]
    education = request.form["education"]
    interest = request.form["interest"]

    # Marital Status Encoding
    married = 1 if marital_status == "Married" else 0
    single = 1 if marital_status == "Single" else 0

    # Education Encoding
    high_school = 1 if education == "High School" else 0
    master = 1 if education == "Master" else 0
    phd = 1 if education == "PhD" else 0

    # Product Interest Encoding
    fashion = 1 if interest == "Fashion" else 0
    home_decor = 1 if interest == "Home Decor" else 0
    sports = 1 if interest == "Sports" else 0

    features = np.array([[
        age,
        income,
        children,
        shopping_score,
        discount,
        married,
        single,
        high_school,
        master,
        phd,
        fashion,
        home_decor,
        sports
    ]])

    purchase_prediction = purchase_model.predict(features)

    if purchase_prediction[0] == 1:

        product_prediction = product_model.predict(features)

        result = (
            f"✅ Customer will purchase.<br><br>"
            f"🛒 Recommended Product: "
            f"<b>{product_prediction[0]}</b>"
        )

    else:

        result = "❌ Customer is not likely to purchase."

    return render_template(
        "index.html",
        prediction_text=result
    )


if __name__ == "__main__":
    app.run(debug=False)