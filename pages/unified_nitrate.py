from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

RESULTS = Path(__file__).resolve().parents[1] / "Unified_Nitrate_Results"
COHORTS = {"A": "Complete", "B": "Matched", "C": "Balanced"}
SCALES = {"daily": "Daily", "weekly": "Weekly", "monthly": "Monthly", "season_year": "Season-year"}
CONFIGS = ["Cropped area", "Manured area", "Both"]
COLORS = {"Cropped area": "#367DA0", "Manured area": "#B56928", "Both": "#22765B"}


@st.cache_data
def read_table(name):
    return pd.read_csv(RESULTS / name)


def filter_table(frame):
    return frame.query("cohort == @cohort and scale == @scale and validation == @validation")


st.title("Nitrate Modeling")
st.caption("Flow-weighted nitrate + nitrite concentration, in mg/L as nitrogen")
required = ("metrics.csv", "comparisons.csv", "predictions_dashboard.csv.gz", "feature_importance.csv",
            "benchmark_metrics.csv")
if any(not (RESULTS / name).is_file() for name in required):
    st.error("Upload the Unified_Nitrate_Results folder from the notebook export.")
    st.stop()

st.write(
    "Every configuration includes mean soil organic matter and annual upstream rainfall. "
    "The three configurations add percent cropped area, percent manured area, or both."
)
a, b, c = st.columns(3)
cohort = a.selectbox("Cohort", list(COHORTS), format_func=COHORTS.__getitem__)
scale = b.selectbox("Timescale", list(SCALES), format_func=SCALES.__getitem__)
validation = c.selectbox("Validation", ["Spatial", "Temporal"])
if validation == "Spatial":
    st.caption("Each fold holds out a group of stations with overlapping upstream basins.")
else:
    st.caption("Each of the last two observed years is tested using models trained on earlier years.")
st.caption("Completed-year rainfall provides retrospective context. The results do not measure real-time forecast performance.")

metrics = filter_table(read_table("metrics.csv"))
comparisons = filter_table(read_table("comparisons.csv"))
benchmark = filter_table(read_table("benchmark_metrics.csv")).iloc[0]
metrics = metrics.assign(
    **{"Mean-only RMSE": benchmark.RMSE, "RMSE reduction vs. mean-only": benchmark.RMSE - metrics.RMSE}
)
predictions_tab, details_tab = st.tabs(["Model comparison", "Prediction diagnostics"])

with predictions_tab:
    st.subheader("Held-out error")
    chart = px.bar(
        metrics, x="model", y="RMSE", color="feature_set", barmode="group",
        category_orders={"feature_set": CONFIGS}, color_discrete_map=COLORS,
        labels={"model": "Algorithm", "feature_set": "Predictors", "RMSE": "RMSE (mg/L as N)"},
    )
    chart.add_hline(y=benchmark.RMSE, line_dash="dash", line_color="#929BA5",
                    annotation_text=f"Mean-only {benchmark.RMSE:.3f}", annotation_position="top left")
    st.plotly_chart(chart, width="stretch")
    st.caption(
        "Bars below the dashed line beat the mean-only benchmark on the same holdouts. "
        "Mean-only predicts each training fold’s average nitrate concentration."
    )
    st.subheader("Models compared with mean-only")
    benchmark_comparison = metrics[
        ["model", "feature_set", "RMSE", "Mean-only RMSE", "RMSE reduction vs. mean-only"]
    ].rename(columns={"model": "Algorithm", "feature_set": "Predictors", "RMSE": "Model RMSE"})
    st.caption("A positive reduction means the model beat mean-only.")
    st.dataframe(benchmark_comparison.round(3), hide_index=True)
    st.download_button("Download mean-only comparison", benchmark_comparison.to_csv(index=False),
                       "nitrate_mean_only_comparisons.csv", "text/csv")
    st.subheader("What each land-use predictor adds")
    st.caption("Positive values mean adding the variable reduced RMSE on the same held-out observations.")
    st.dataframe(comparisons.drop(columns=["cohort", "scale", "validation"]).round(3), hide_index=True)
    with st.expander("All selected metrics"):
        st.dataframe(metrics.drop(columns=["cohort", "scale", "validation"]).round(3), hide_index=True)
    st.download_button("Download selected comparisons", comparisons.to_csv(index=False),
                       "nitrate_model_comparisons.csv", "text/csv")

with details_tab:
    model = st.selectbox("Algorithm", metrics.model.unique())
    sample = filter_table(read_table("predictions_dashboard.csv.gz")).query("model == @model")
    st.subheader("Observed and predicted concentrations")
    st.caption("The chart shows a matched held-out sample. The error metrics use all held-out observations.")
    fig = px.scatter(sample, x="observed", y="predicted", color="feature_set",
                     hover_data=["station_id", "year", "annual_precip_in"],
                     category_orders={"feature_set": CONFIGS}, color_discrete_map=COLORS,
                     labels={"observed": "Observed (mg/L as N)", "predicted": "Predicted (mg/L as N)",
                             "feature_set": "Predictors", "annual_precip_in": "Annual rainfall (in)"})
    low, high = sample[["observed", "predicted"]].min().min(), sample[["observed", "predicted"]].max().max()
    fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line=dict(color="gray", dash="dot"))
    st.plotly_chart(fig, width="stretch")
    importance = filter_table(read_table("feature_importance.csv")).query("model == @model")
    st.subheader("Held-out feature importance")
    st.caption("Values are the mean increase in MAE after shuffling a feature. Correlated predictors can share importance.")
    labels = {"som_mean": "Mean soil organic matter", "annual_precip_in": "Annual upstream rainfall",
              "cropped_pct": "Cropped area (%)", "manured_pct": "Manured area (%)"}
    importance = importance.groupby(["feature_set", "feature"], as_index=False).importance.mean()
    importance["feature"] = importance.feature.map(labels)
    st.dataframe(importance.round(3), hide_index=True)
