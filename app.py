'''
In this file we are going to write the backend code to load the model and give prediction
'''

import pickle
import flask
from flask import Flask, render_template, request
import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression


# Load your Multiple Linear Regression model
with open("MLR_Model.pkl", "rb") as f:
    model = pickle.load(f)


app = Flask(__name__)


@app.route("/")
def fun():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def prediction():

    # Extract input values
    bedrooms = float(request.form["bedrooms"])
    bathrooms = float(request.form["bathrooms"])
    sqft_living = float(request.form["sqft_living"])
    sqft_lot = float(request.form["sqft_lot"])
    floors = float(request.form["floors"])
    waterfront = float(request.form["waterfront"])
    view = float(request.form["view"])
    condition = float(request.form["condition"])
    sqft_above = float(request.form["sqft_above"])
    sqft_basement = float(request.form["sqft_basement"])
    yr_built = float(request.form["yr_built"])
    yr_renovated = float(request.form["yr_renovated"])
    city = float(request.form["city"])
    country = float(request.form["country"])

    # Form the 2D feature array
    features = np.array([[
        bedrooms, bathrooms, sqft_living, sqft_lot,
        floors, waterfront, view, condition,
        sqft_above, sqft_basement, yr_built,
        yr_renovated, city, country
    ]])

    # Generate prediction
    prediction_result = model.predict(features)[0]

    # Convert prediction into integer
    formatted_result = int(prediction_result)

    return render_template(
        "index.html",
        prediction_text=formatted_result
    )


if __name__ == "__main__":
    app.run(debug=True)


