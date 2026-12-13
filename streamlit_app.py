from pathlib import Path

import pandas as pd
import streamlit as st

from insurance_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, feature_importances, train_model


DATA_PATH = Path(__file__).resolve().parent / "medical_insurance.csv"
FEATURES = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]

st.set_page_config(
    page_title="Medical insurance cost estimator",
    page_icon=":material/health_and_safety:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


@st.cache_resource(show_spinner="Training the cost model...")
def load_model(data: pd.DataFrame):
    return train_model(data)


st.title("Medical insurance cost estimator")
st.caption("Explore the dataset and estimate annual medical insurance charges.")

try:
    insurance_data = load_data()
    model, model_metrics = load_model(insurance_data)
except (FileNotFoundError, pd.errors.ParserError, ValueError) as error:
    st.error(f"The app could not load or prepare its dataset: {error}")
    st.stop()

view = st.segmented_control(
    "Choose a view",
    options=["Estimate a cost", "Explore the data"],
    default="Estimate a cost",
    key="app_view",
)

if view == "Estimate a cost":
    st.subheader("Estimate an annual cost")
    st.write("Enter a few basic details to get an estimate from the trained model.")

    form_column, result_column = st.columns([1.2, 1], gap="large")
    with form_column:
        with st.form("insurance_estimator", border=True):
            age_column, bmi_column = st.columns(2)
            age = age_column.slider("Age", min_value=18, max_value=64, value=30)
            bmi = bmi_column.number_input(
                "BMI",
                min_value=15.0,
                max_value=55.0,
                value=28.0,
                step=0.1,
                format="%.1f",
            )

            sex_column, children_column = st.columns(2)
            sex = sex_column.selectbox("Sex", options=["female", "male"])
            children = children_column.selectbox("Children", options=list(range(6)))

            smoker_column, region_column = st.columns(2)
            smoker = smoker_column.selectbox("Smoker", options=["no", "yes"])
            region = region_column.selectbox(
                "Region",
                options=["northeast", "northwest", "southeast", "southwest"],
            )

            submitted = st.form_submit_button(
                "Estimate cost",
                type="primary",
                icon=":material/calculate:",
            )

    if submitted:
        profile = pd.DataFrame(
            [
                {
                    "age": age,
                    "bmi": bmi,
                    "children": children,
                    "sex": sex,
                    "smoker": smoker,
                    "region": region,
                }
            ],
            columns=FEATURES,
        )
        st.session_state["insurance_prediction"] = float(model.predict(profile)[0])
        st.session_state["insurance_profile"] = profile.iloc[0].to_dict()

    with result_column:
        with st.container(border=True):
            st.subheader("Your estimate")
            if "insurance_prediction" in st.session_state:
                st.metric(
                    "Estimated annual charges",
                    f"${st.session_state['insurance_prediction']:,.0f}",
                )
                st.caption("Based on the profile from your most recent submission.")
                st.dataframe(
                    pd.DataFrame([st.session_state["insurance_profile"]]),
                    hide_index=True,
                )
            else:
                st.write("Submit the form to see an estimate.")

        with st.container(border=True):
            st.subheader("Model snapshot")
            st.metric("Test-set R²", f"{model_metrics['r2']:.2f}")
            st.metric("Mean absolute error", f"${model_metrics['mae']:,.0f}")
            st.caption("Metrics are measured on a held-out portion of the supplied dataset.")

    st.caption(
        "This estimate is for learning and demonstration only. It is not an insurance "
        "quote or a substitute for advice from an insurer."
    )

elif view == "Explore the data":
    st.subheader("Dataset overview")
    with st.container(horizontal=True):
        st.metric("Records", f"{len(insurance_data):,}", border=True)
        st.metric("Average annual charge", f"${insurance_data['charges'].mean():,.0f}", border=True)
        st.metric("Median annual charge", f"${insurance_data['charges'].median():,.0f}", border=True)
        smoker_share = insurance_data["smoker"].eq("yes").mean()
        st.metric("Smokers in dataset", f"{smoker_share:.1%}", border=True)

    smoker_charges = (
        insurance_data.groupby("smoker", as_index=False)["charges"]
        .mean()
        .sort_values("charges", ascending=False)
    )
    region_charges = (
        insurance_data.groupby("region", as_index=False)["charges"]
        .mean()
        .sort_values("charges", ascending=False)
    )

    smoker_chart, region_chart = st.columns(2)
    with smoker_chart:
        with st.container(border=True):
            st.subheader("Average charge by smoking status")
            st.bar_chart(
                smoker_charges,
                x="smoker",
                y="charges",
                y_label="Average annual charge ($)",
            )

    with region_chart:
        with st.container(border=True):
            st.subheader("Average charge by region")
            st.bar_chart(
                region_charges,
                x="region",
                y="charges",
                y_label="Average annual charge ($)",
            )

    chart_column, importance_column = st.columns(2)
    with chart_column:
        with st.container(border=True):
            st.subheader("Age and annual charges")
            st.scatter_chart(
                insurance_data,
                x="age",
                y="charges",
                color="smoker",
                size="bmi",
                x_label="Age",
                y_label="Annual charge ($)",
            )

    with importance_column:
        with st.container(border=True):
            st.subheader("Model feature importance")
            importance_data = feature_importances(model)
            st.bar_chart(
                importance_data,
                x="feature",
                y="importance",
                horizontal=True,
                x_label="Relative importance",
            )
            st.caption(
                "Importance shows how much each input helped this model make predictions; "
                "it does not indicate cause and effect."
            )

    st.subheader("Model performance")
    with st.container(horizontal=True):
        st.metric("Test-set R²", f"{model_metrics['r2']:.2f}", border=True)
        st.metric(
            "Adjusted R²",
            f"{model_metrics['adjusted_r2']:.2f}",
            border=True,
        )
        st.metric("Mean absolute error", f"${model_metrics['mae']:,.0f}", border=True)
        st.metric(
            "Mean squared error",
            f"{model_metrics['mse']:,.0f}",
            border=True,
        )
        st.metric("Root mean squared error", f"${model_metrics['rmse']:,.0f}", border=True)

    with st.expander("Regression metric formulas"):
        st.markdown("**Mean absolute error (MAE)**")
        st.latex(r"\mathrm{MAE}=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|")

        st.markdown("**Mean squared error (MSE)**")
        st.latex(r"\mathrm{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2")

        st.markdown("**Root mean squared error (RMSE)**")
        st.latex(r"\mathrm{RMSE}=\sqrt{\mathrm{MSE}}")

        st.markdown("**R-squared (R²)**")
        st.latex(
            r"R^2=1-\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
            r"{\sum_{i=1}^{n}(y_i-\bar{y})^2}"
        )

        st.markdown("**Adjusted R-squared**")
        st.latex(
            r"\mathrm{Adjusted}\ R^2="
            r"1-(1-R^2)\frac{n-1}{n-p-1}"
        )
        st.caption(
            "For these metrics, n is the number of held-out test rows and p is "
            "the number of encoded model predictors."
        )

    with st.expander("Preview the source data"):
        st.dataframe(
            insurance_data,
            hide_index=True,
            column_config={
                "charges": st.column_config.NumberColumn(
                    "Annual charges",
                    format="$%.2f",
                )
            },
        )
