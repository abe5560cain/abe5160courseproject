from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


RESULTS_DIR = Path(__file__).resolve().parents[1] / "Precipitation_ML_Results"
COHORT_LABELS = {"A": "A · Complete", "B": "B · Matched", "C": "C · Balanced"}
SCALE_LABELS = {"season_year": "Season-year"}
FEATURE_ORDER = ["Benchmark", "Baseline", "Precipitation", "Interaction"]


@st.cache_data
def load_results(path):
    return pd.read_csv(path)


st.title("Precipitation machine learning")
st.caption(
    "Annual upstream precipitation describes retrospective conditions. "
    "The temporal holdouts use completed-year totals for 2024 and 2025."
)

metrics_path = RESULTS_DIR / "metrics.csv"
predictions_path = RESULTS_DIR / "predictions_dashboard.csv.gz"
importance_path = RESULTS_DIR / "feature_importance.csv"
missing = [path.name for path in (metrics_path, predictions_path, importance_path)
           if not path.is_file()]
if missing:
    st.error(f"Missing files in Precipitation_ML_Results: {', '.join(missing)}")
    st.stop()

metrics = load_results(metrics_path)
cohort_filter, scale_filter, validation_filter = st.columns(3)
cohort = cohort_filter.selectbox(
    "Cohort", sorted(metrics.cohort.unique()), format_func=COHORT_LABELS.__getitem__
)
scale = scale_filter.selectbox(
    "Timescale", metrics.scale.unique(), format_func=lambda value: SCALE_LABELS.get(value, value.title())
)
validation = validation_filter.selectbox("Validation", metrics.validation.unique())
selected = metrics.query("cohort == @cohort and scale == @scale and validation == @validation")

st.subheader("Held-out model performance")
complete = selected[selected.status == "OK"]
if (selected.status != "OK").any():
    st.caption("The RMSE chart uses runs with all expected folds. The table shows fold coverage for every run.")
if not complete.empty:
    st.plotly_chart(
        px.bar(
            complete, x="model", y="RMSE", color="feature_set", barmode="group",
            category_orders={"feature_set": FEATURE_ORDER}, labels={"feature_set": "Predictors"},
        ),
        width="stretch",
    )
st.dataframe(
    selected[["model", "feature_set", "status", "valid_folds", "expected_folds", "n", "RMSE", "MAE", "R2"]],
    hide_index=True,
)

st.subheader("Observed and predicted nitrate")
model = st.selectbox("Algorithm", selected.model.unique())
model_metrics = selected[selected.model == model]
incomplete = model_metrics[model_metrics.status != "OK"]
if not incomplete.empty:
    coverage = "; ".join(
        f"{row.feature_set}: {row.valid_folds} of {row.expected_folds} folds"
        for row in incomplete.itertuples()
    )
    st.warning(f"Partial validation results for {model}. {coverage}. "
               "The plots and feature importance reflect only the available folds.")

predictions = load_results(predictions_path).query(
    "cohort == @cohort and scale == @scale and validation == @validation and model == @model"
)
if predictions.empty:
    st.info("No predictions are available for this selection.")
else:
    st.caption("The scatterplot displays the predictions included in the dashboard export.")
    st.plotly_chart(
        px.scatter(
            predictions, x="observed", y="predicted", color="feature_set",
            hover_data=["station_id", "year", "fold"],
            category_orders={"feature_set": FEATURE_ORDER},
            labels={"feature_set": "Predictors", "observed": "Observed nitrate",
                    "predicted": "Predicted nitrate"},
        ),
        width="stretch",
    )

st.subheader("Held-out permutation importance")
importance = load_results(importance_path).query(
    "cohort == @cohort and scale == @scale and validation == @validation and model == @model"
)
if importance.empty:
    st.info("No feature importance is available for this selection.")
else:
    st.dataframe(
        importance.groupby(["feature_set", "feature"], as_index=False).importance.mean(),
        hide_index=True,
    )

st.download_button("Download model metrics", metrics.to_csv(index=False), "metrics.csv", "text/csv")
