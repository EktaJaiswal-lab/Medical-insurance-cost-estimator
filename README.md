# Medical insurance cost estimator

A Streamlit application that trains a Random Forest regression model from
`medical_insurance.csv`, estimates annual medical insurance charges, and
visualizes patterns in the dataset.

## Live app

[Open the Medical insurance cost estimator](https://medical-insurance-cost-estimator-h9qr2ss6a3qt9rthhkl6c7.streamlit.app/)

## Features

- Estimate annual insurance charges from age, BMI, children, sex, smoking status,
  and region.
- Explore dataset averages, regional patterns, and smoking-status comparisons.
- View age-versus-charge scatter plots and model feature importance.
- Review held-out test-set regression metrics:
  - Mean absolute error (MAE)
  - Mean squared error (MSE)
  - Root mean squared error (RMSE)
  - R-squared (R²)
  - Adjusted R-squared
- View the formula for each regression metric in the app.

## Model and metrics

The app uses an 80/20 train-test split with a fixed random seed. Categorical
features are one-hot encoded, while numeric features pass through unchanged.
The model is a `RandomForestRegressor`.

The metrics are calculated on the held-out test set:

- **MAE:** average absolute difference between actual and predicted charges.
- **MSE:** average squared difference between actual and predicted charges.
- **RMSE:** square root of MSE, reported in the same units as the charges.
- **R²:** proportion of target variation explained by the model.
- **Adjusted R²:** R² adjusted for the number of encoded predictors.

The metrics describe this dataset and split only. They are not a guarantee of
future prediction accuracy.

## Run locally

From this folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app loads the CSV next to `streamlit_app.py` and trains a Random Forest model on startup. Streamlit caches the dataset and trained model between reruns.

## Project files

- `streamlit_app.py` — Streamlit user interface and app views.
- `insurance_model.py` — validation, model training, evaluation, and feature
  importance.
- `medical_insurance.csv` — source dataset.
- `test_insurance_model.py` — model tests.
- `requirements.txt` — Python dependencies.

## Test the model

```powershell
python -m unittest
```

The reported test-set metrics are for this dataset and split only. Predictions are educational estimates, not insurance quotes or financial advice. Feature importance is descriptive and should not be interpreted as causal.
