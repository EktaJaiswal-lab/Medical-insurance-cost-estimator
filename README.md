# Medical insurance cost prediction

A Streamlit app that trains a regression model from `medical_insurance.csv`, estimates annual insurance charges for a submitted profile, and visualizes patterns in the dataset.

## Run locally

From this folder, create and activate a virtual environment, then install the dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app loads the CSV next to `streamlit_app.py` and trains a Random Forest model on startup. Streamlit caches the dataset and trained model between reruns.

## Test the model

```powershell
python -m unittest
```

The reported test-set metrics are for this dataset and split only. Predictions are educational estimates, not insurance quotes or financial advice. Feature importance is descriptive and should not be interpreted as causal.
