# 🏡 Boston House Price Prediction

An end-to-end Machine Learning project that predicts the median value of owner-occupied homes in Boston based on 13 different housing and neighborhood features.

## 📖 Project Overview
The goal of this project is to build a regression model capable of accurately estimating house prices. We utilize the classic **Boston Housing Dataset** and compare a baseline linear model against a more advanced ensemble method. 

The final chosen model is a **Random Forest Regressor**, which successfully captures non-linear relationships (like the interaction between crime rates, highway access, and property tax) to deliver highly accurate predictions.

## 🛠️ Tech Stack & Tools
* **Language:** Python 3.x
* **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib
* **Environment:** Google Colab / Jupyter Notebook
* **Model Serialization:** Joblib

## 📂 Repository Structure
* `boston-housing-prediction.ipynb`: The complete Google Colab notebook containing data loading, preprocessing, model training, and evaluation.
* `boston_rf_model.pkl`: The saved Random Forest machine learning model.
* `boston_scaler.pkl`: The saved StandardScaler used to normalize the training data.
* `.gitignore`: Specifies which files Git should ignore (like cache and hidden system files).
* `README.md`: Project documentation.

## 📊 Dataset Features
The dataset contains 13 input features and 1 target variable (`medv`):
* `CRIM`: Per capita crime rate by town
* `RM`: Average number of rooms per dwelling
* `TAX`: Full-value property-tax rate per $10,000
* `PTRATIO`: Pupil-teacher ratio by town
* `LSTAT`: % lower status of the population
* *...and 8 other neighborhood/accessibility metrics.*

## 🚀 Model Performance
Two models were trained and evaluated on a 20% test split:
1. **Linear Regression (Baseline):** Provided a good starting point but struggled with complex, non-linear feature interactions.
2. **Random Forest Regressor:** Built with 100 decision trees. Significantly outperformed the baseline.
   * **R-squared ($R^2$):** ~0.85 (The model explains 85% of the variance in house prices)

## 💻 How to Use the Pre-Trained Model
You do not need to retrain the model to use it! You can load the `.pkl` files directly into any Python script or web app (like Streamlit or Flask) to make instant predictions.

```python
import joblib
import numpy as np

# 1. Load the saved model and scaler
model = joblib.load('boston_rf_model.pkl')
scaler = joblib.load('boston_scaler.pkl')

# 2. Define a new house (Input the 13 required features)
new_house = np.array([[0.02731, 0.0, 7.07, 0.0, 0.469, 6.421, 78.9, 4.9671, 2.0, 242.0, 17.8, 396.90, 9.14]])

# 3. Scale the data and predict
scaled_data = scaler.transform(new_house)
predicted_price = model.predict(scaled_data)

print(f"Predicted Price: ${predicted_price[0] * 1000:,.2f}")
