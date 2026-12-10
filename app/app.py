# Step 6: Streamlit app with two tabs.
# Run from the project root:  .venv\Scripts\streamlit run app\app.py
import glob
import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.append(os.path.join(ROOT, "src"))   # so we can import src/pipeline.py
from pipeline import load_models, predict

# Chart colours, defined once. BLUE is the theme's primaryColor (.streamlit/config.toml).
# Mid-tone shades, so bars stay visible in both light and dark mode.
BLUE = "#2563EB"     # known attack / main series
GREY = "#64748B"     # Normal / secondary series
ORANGE = "#D97706"   # Unknown attack
QUALITY_COLORS = [BLUE, "#60A5FA", GREY, "#94A3B8"]   # accuracy, precision, recall, F1: dark/light blue, dark/light grey


@st.cache_resource   # load the models once, not on every click
def get_models():
    return load_models()


st.set_page_config(page_title="Network intrusion detection", layout="wide")
models = get_models()
if models[3].get("standin"):
    st.info("Stand-in models loaded: team K-means detector with a temporary Random Forest classifier. "
            "Results are provisional; final model selection is pending.")

st.title("Network intrusion detection")
st.caption("Two-stage system: an anomaly detector flags unusual traffic, then a classifier names the attack type.")

tab_detect, tab_compare = st.tabs(["Detect attacks", "Model comparison"])

# ---------------- Tab 1: upload a CSV, get a result per record ----------------
with tab_detect:
    st.write("Each record is labeled **Normal**, an **attack type**, or **Unknown attack**.")
    file = st.file_uploader("Upload flow records (CSV, UNSW-NB15 format)", type="csv",
                            help="Try data/sample_demo.csv: 200 test records that include their true attack type.")

    pred = None
    if file is not None:
        try:
            df = pd.read_csv(file)
            pred = predict(df, models)
        except Exception as e:   # wrong columns, empty file, text in a number column, ...
            st.error("Couldn't read this file as UNSW-NB15 flow records. "
                     f"See data/sample_demo.csv for the expected columns.\n\nDetails: {e}")

    if pred is not None:
        counts = pd.Series(pred).value_counts()
        n_normal = counts.get("Normal", 0)
        n_unknown = counts.get("Unknown attack", 0)

        st.subheader("Summary")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Records", len(df), border=True)
        col2.metric("Normal", n_normal, border=True)
        col3.metric("Known attacks", len(df) - n_normal - n_unknown, border=True)
        col4.metric("Unknown attack", n_unknown, border=True)

        # one bar per prediction, coloured by meaning: grey = Normal, blue = known attack, orange = Unknown.
        # One column per kind, so each kind gets its colour from the list (and a legend entry).
        is_normal = counts.index == "Normal"
        is_unknown = counts.index == "Unknown attack"
        chart = pd.DataFrame({
            "Normal": counts.where(is_normal),
            "Known attack": counts.where(~is_normal & ~is_unknown),
            "Unknown attack": counts.where(is_unknown),
        })
        # horizontal chart: x_label is the left (category) axis, y_label the bottom (value) axis.
        # sort=False keeps value_counts order: most common prediction on top.
        st.bar_chart(chart, horizontal=True, sort=False, color=[GREY, BLUE, ORANGE],
                     x_label="Prediction", y_label="Records", height=260)

        st.subheader("Result per record")
        result = df.copy()
        if "attack_cat" in result.columns:   # true type known (e.g. sample_demo.csv): show it next to the prediction
            result.insert(0, "true type", result.pop("attack_cat"))
        result.insert(0, "prediction", pred)
        st.dataframe(result, hide_index=True, column_config={
            "prediction": st.column_config.TextColumn("Prediction", pinned=True, width="medium"),   # stays visible when scrolling sideways
            "true type": st.column_config.TextColumn("True type", pinned=True, width="medium"),
        })

# ---------------- Tab 2: compare the models from results/*.csv ----------------
with tab_compare:
    files = sorted(glob.glob(os.path.join(ROOT, "results", "*.csv")))
    if not files:
        st.warning("No model results yet. Add the team's measured results CSVs to results/.")
    else:
        table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        show_standins = st.checkbox("Include historical stand-in results", value=False)
        if show_standins:
            st.caption("Stand-in rows describe earlier prototype runs and may use different models "
                       "from the currently loaded configuration.")
        else:
            table = table[~table["model"].str.contains("(stand-in)", regex=False, na=False)]

        # Stage 1 (normal vs attack) and Stage 2 (attack type) are different tasks, so compare within one stage
        stage = st.radio("Stage", [1, 2], horizontal=True,
                         format_func=lambda s: "Stage 1: is it normal?" if s == 1 else "Stage 2: which attack?")
        chosen = table[table["stage"] == stage]
        if chosen.empty:
            st.info("No team results are available for this stage yet.")
            st.stop()

        st.dataframe(chosen, hide_index=True,
                     column_order=["model", "accuracy", "precision", "recall", "f1",
                                   "train_time_s", "predict_time_s", "size_mb"],
                     column_config={
                         "model": st.column_config.TextColumn("Model"),
                         "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                         "precision": st.column_config.NumberColumn("Precision", format="percent"),
                         "recall": st.column_config.NumberColumn("Recall", format="percent"),
                         "f1": st.column_config.NumberColumn("F1", format="percent"),
                         "train_time_s": st.column_config.NumberColumn("Training time", format="%.2f s"),
                         "predict_time_s": st.column_config.NumberColumn("Prediction time", format="%.2f s"),
                         "size_mb": st.column_config.NumberColumn("Size", format="%.2f MB"),
                     })

        chosen = chosen.set_index("model")
        st.subheader("Quality")
        st.caption("Precision, recall and F1 are macro-averaged (every class counts equally).")
        quality = chosen[["accuracy", "precision", "recall", "f1"]].rename(
            columns={"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1"})
        st.bar_chart(quality, stack=False, horizontal=True, color=QUALITY_COLORS, x_label="Model", y_label="Score (0 to 1)")

        st.subheader("Time")
        times = chosen[["train_time_s", "predict_time_s"]].rename(
            columns={"train_time_s": "Training", "predict_time_s": "Prediction"})
        st.bar_chart(times, stack=False, horizontal=True, color=[BLUE, GREY], x_label="Model", y_label="Seconds")

        st.subheader("Model size")
        st.bar_chart(chosen["size_mb"], horizontal=True, color=BLUE, x_label="Model", y_label="MB")
