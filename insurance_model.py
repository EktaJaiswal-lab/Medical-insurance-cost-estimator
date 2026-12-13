import math

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = ("age", "bmi", "children")
CATEGORICAL_FEATURES = ("sex", "smoker", "region")
TARGET = "charges"


def _validate_data(data: pd.DataFrame) -> None:
    required_columns = {*NUMERIC_FEATURES, *CATEGORICAL_FEATURES, TARGET}
    missing_columns = required_columns.difference(data.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required columns: {missing}")
    if data.empty:
        raise ValueError("Dataset must contain at least one row.")

    numeric_columns = [*NUMERIC_FEATURES, TARGET]
    numeric_data = data[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric_data.isna().any().any():
        raise ValueError("Numeric features and charges must contain valid, non-missing numbers.")
    if not numeric_data.map(lambda value: math.isfinite(float(value))).all().all():
        raise ValueError("Numeric features and charges must contain finite values.")
    if (numeric_data[TARGET] < 0).any():
        raise ValueError("Charges cannot be negative.")
    if data[list(CATEGORICAL_FEATURES)].isna().any().any():
        raise ValueError("Categorical features must not contain missing values.")


def train_model(data: pd.DataFrame) -> tuple[Pipeline, dict[str, float]]:
    """Train and evaluate an insurance cost model on a fixed holdout split."""
    _validate_data(data)

    features = data[[*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="raise")
    target = pd.to_numeric(data[TARGET], errors="raise")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", list(NUMERIC_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=250,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    r2 = float(r2_score(y_test, predictions))
    mse = float(mean_squared_error(y_test, predictions))
    predictor_count = len(model.named_steps["preprocessor"].get_feature_names_out())
    adjusted_r2_denominator = len(y_test) - predictor_count - 1
    if adjusted_r2_denominator <= 0:
        raise ValueError(
            "The held-out test set is too small to calculate adjusted R-squared."
        )

    metrics = {
        "r2": r2,
        "adjusted_r2": float(
            1 - (1 - r2) * (len(y_test) - 1) / adjusted_r2_denominator
        ),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
    }
    return model, metrics


def feature_importances(model: Pipeline) -> pd.DataFrame:
    """Return model feature importances with their encoded feature names."""
    preprocessor = model.named_steps["preprocessor"]
    regressor = model.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    return (
        pd.DataFrame(
            {
                "feature": names,
                "importance": regressor.feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
