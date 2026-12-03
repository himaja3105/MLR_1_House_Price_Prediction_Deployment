# 🏠 House Price Prediction Using Multiple Linear Regression

## 1. Project Overview

House Price Prediction is a Machine Learning project developed using the Multiple Linear Regression algorithm.

The objective of this project is to predict the selling price of a house based on multiple independent variables such as bedrooms, bathrooms, living area, lot area, floors, waterfront, view, condition, and other property-related features.

The project follows a complete Machine Learning workflow, starting from data preprocessing and model training to model evaluation, model saving, and web application development.

## 2. Multiple Linear Regression Formula

Multiple Linear Regression is a supervised Machine Learning algorithm used to predict a dependent variable based on two or more independent variables.

**Regression Equation:**

Y = b₀ + b₁X₁ + b₂X₂ + ... + bₙXₙ

Where:

- Y = Predicted house price
- b₀ = Intercept
- b₁, b₂, ..., bₙ = Regression coefficients
- X₁, X₂, ..., Xₙ = Independent variables
- n = Number of independent variables

The model finds the best-fitting regression equation by minimizing the sum of squared differences between actual and predicted values.

## 3. Importing Required Libraries

The following Python libraries were imported for data manipulation, visualization, model development, evaluation, and model serialization.

- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Pickle

## 4. Loading the Dataset

The house price dataset was imported into Google Colab using Pandas.

The dataset was explored using:

- `head()`
- `tail()`
- `shape`
- `info()`
- `describe()`
- `isnull().sum()`

These functions were used to understand the dataset structure, dimensions, data types, statistical information, and missing values.

## 5. Data Preprocessing

Data preprocessing was performed to prepare the dataset for Machine Learning.

The following unnecessary columns were removed:

- Date
- Street
- Statezip

The remaining relevant columns were used for model development.

Categorical features were converted into numerical values wherever required.

## 6. Feature Selection

The dataset was divided into independent and dependent variables.

**Independent Variables (X):**

- Bedrooms
- Bathrooms
- Living Area
- Lot Area
- Floors
- Waterfront
- View
- Condition
- Above Area
- Basement Area
- Year Built
- Year Renovated
- City
- Country

**Dependent Variable (y):**

- Price

The independent variables are used to predict the dependent variable, which represents the house selling price.

## 7. Train-Test Split

The dataset was divided into training and testing datasets using the `train_test_split()` function.

An 80:20 ratio was used.

- 80% of the data was allocated for training.
- 20% of the data was allocated for testing.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

Training data is used to train the model, while testing data is used to evaluate its performance on unseen observations.

## 8. Model Training

The Multiple Linear Regression algorithm was imported from Scikit-learn.

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
```

The `fit()` method trains the model using the training data and calculates the regression coefficients and intercept.

## 9. Prediction and Actual Values

After training the model, predictions were generated for both training and testing datasets.

**Training Predictions:**

```python
y_train_pred = model.predict(X_train)
```

**Testing Predictions:**

```python
y_test_pred = model.predict(X_test)
```

The predicted values were compared with the actual values to evaluate how accurately the model predicts house prices.

## 10. Model Evaluation – R² Score

The R² score, also known as the Coefficient of Determination, measures how well the model explains the variation in the dependent variable.

**Formula:**

R² = 1 - (SSres / SStot)

Where:

- SSres = Sum of Squared Residuals
- SStot = Total Sum of Squares

**Training R² Score:**

```python
train_accuracy = model.score(X_train, y_train)
```

**Testing R² Score:**

```python
test_accuracy = model.score(X_test, y_test)
```

The training and testing R² scores help evaluate the model's fitting performance and its ability to generalize to unseen data.

Note: R² is an evaluation score, not classification accuracy.

## 11. Loss Calculation

Loss functions measure the difference between actual and predicted values.

The following metrics were used to evaluate prediction errors.

### Mean Squared Error (MSE)

MSE calculates the average squared difference between actual and predicted values.

MSE = Σ(y - ŷ)² / n

### Root Mean Squared Error (RMSE)

RMSE is the square root of MSE and represents prediction error in the same unit as the target variable.

RMSE = √[Σ(y - ŷ)² / n]

### Mean Absolute Error (MAE)

MAE calculates the average absolute difference between actual and predicted values.

MAE = Σ|y - ŷ| / n

The loss values were calculated separately for training and testing datasets.

## 12. Actual vs Predicted Visualization

A visualization was created to compare actual house prices with predicted house prices.

The plot helps understand how closely the model's predictions match the actual values.

Points closer to the 45-degree reference line indicate more accurate predictions.

## 13. Saving the Trained Model Using Pickle

After training and evaluating the model, the trained model was saved using the Pickle library.

```python
import pickle

with open("MLR_Model(1).pkl", "wb") as f:
    pickle.dump(model, f)
```

Pickle is used to serialize the trained Machine Learning model so that it can be reused without training the model again.

## 14. Downloading the Model

The saved Pickle file was downloaded from Google Colab for further integration with the web application.

```python
from google.colab import files

files.download("MLR_Model(1).pkl")
```

## 15. Frontend Development Using HTML and CSS

A user-friendly webpage was developed using HTML and CSS.

The frontend includes:

- Dream Home Analytics branding.
- House Price Prediction heading.
- Property Details section.
- Input fields for house-related features.
- Predict House Price button.
- Prediction result display section.

Users can enter the required property details through the webpage.

## 16. Backend Development Using Flask

Flask was used to connect the frontend webpage with the trained Machine Learning model.

The backend performs the following operations:

1. Imports the required Flask libraries.
2. Loads the trained Pickle model.
3. Displays the HTML webpage using `render_template()`.
4. Receives user inputs using `request.form`.
5. Converts the input values into numerical format.
6. Passes the input features to the trained model.
7. Generates predictions using `model.predict()`.
8. Displays the predicted house price on the webpage.

The `/predict` route handles the prediction request using the POST method.

## 17. Final House Price Prediction

After completing data preprocessing, model training, evaluation, and web application integration, the Multiple Linear Regression model is ready to predict house prices.

The user enters the required property details, such as:

- Number of bedrooms
- Number of bathrooms
- Living area
- Lot area
- Number of floors
- Waterfront availability
- View rating
- Property condition
- Above area
- Basement area
- Year built
- Year renovated
- City code

After clicking the **Predict House Price** button, the entered values are sent to the Flask backend.

The backend passes these values to the trained Multiple Linear Regression model, which generates the predicted house price.

Finally, the predicted house price is displayed on the webpage.

## 18. Conclusion

This project demonstrates the complete implementation of a Multiple Linear Regression model for house price prediction.

It provides practical experience in data preprocessing, feature selection, model training, prediction, model evaluation, loss calculation, model serialization, and web application development using Flask, HTML, and CSS.

The final application allows users to enter property details and obtain an estimated house price using Machine Learning.

**Project Outcome:** An interactive House Price Prediction application powered by Multiple Linear Regression.# MLR_1_House_Price_Prediction_Deployment
