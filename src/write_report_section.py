# Writes report/mohamed_section.md for Ali: the two-stage system, model selection, end-to-end and
# zero-day (Backdoor) results, deployment and limitations. Every number is read from the results
# files or computed from the installed models; none is typed in. Run after src/integrate.py and
# src/evaluate.py:
#   .venv\Scripts\python.exe src\write_report_section.py
import glob
import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline import load_models

ROOT = os.path.join(os.path.dirname(__file__), "..")


def path(p):
    return os.path.join(ROOT, p)


def pct(x):
    return f"{100 * x:.1f} %"


def table(df):   # a DataFrame as a markdown table
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.values]
    return "\n".join(lines)


sel = pd.read_csv(path("results/eval/selection.csv"))
ver = pd.read_csv(path("results/eval/verification.csv"))
summary = pd.read_csv(path("results/eval/summary.csv"), index_col="metric")["value"]
cm = pd.read_csv(path("results/eval/confusion_matrix.csv"), index_col=0)
report = pd.read_csv(path("results/eval/classification_report.csv"), index_col=0)
config = json.load(open(path("models/config.json")))
owners = pd.concat([pd.read_csv(f) for f in glob.glob(path("results/*.csv"))]).set_index("model")
sel["train_time_s"] = sel["model"].map(owners["train_time_s"])   # measured by each owner

w1 = sel[(sel["stage"] == 1) & sel["selected"]].iloc[0]
w2 = sel[(sel["stage"] == 2) & sel["selected"]].iloc[0]
s1 = sel[sel["stage"] == 1].sort_values("val_f1", ascending=False)
s2 = sel[sel["stage"] == 2].sort_values("val_f1", ascending=False)
other1 = s1[s1["model"] != w1["model"]].iloc[0]
runner2 = s2[s2["model"] != w2["model"]].iloc[0]
n_match = int(ver["match"].sum())


def model_table(df, stage):
    out = pd.DataFrame({
        "Model": df["model"] + df["selected"].map({True: " (selected)", False: ""}),
        "Val macro-F1": df["val_f1"].map("{:.3f}".format),
        "Test accuracy": df["accuracy"].map("{:.3f}".format),
        "Test macro-F1": df["f1"].map("{:.3f}".format),
    })
    if stage == 1:
        out["Val detection / false alarm"] = (df["val_detection_rate"].map(pct) + " / "
                                              + df["val_false_alarm_rate"].map(pct))
    out["Training time (s)"] = df["train_time_s"].map("{:.1f}".format)
    out["Prediction time (s)"] = df["predict_time_s"].map("{:.2f}".format)
    out["Size (MB)"] = df["size_mb"].map("{:.2f}".format)
    return table(out)


# per-class results of the whole system (known classes) and the Backdoor row of the confusion matrix
classes = ["Normal"] + config["class_names"]
per_class = report.loc[classes]
per_class_table = table(pd.DataFrame({
    "Class": classes,
    "Precision": per_class["precision"].map("{:.3f}".format).values,
    "Recall": per_class["recall"].map("{:.3f}".format).values,
    "F1": per_class["f1-score"].map("{:.3f}".format).values,
    "Test rows": per_class["support"].astype(int).values,
}))
backdoor = cm.loc["Backdoor"]
backdoor = backdoor[backdoor > 0].sort_values(ascending=False)
backdoor_labels = ", ".join(f"{label} {count}" for label, count in backdoor.items())
weakest = per_class.drop(index="Normal").sort_values("f1-score").head(3)
weakest_text = ", ".join(f"{c} (F1 {f:.2f})" for c, f in weakest["f1-score"].items())
smallest = per_class.drop(index="Normal").sort_values("support").head(3)
smallest_text = ", ".join(f"{c} ({int(r['support'])} test rows, F1 {r['f1-score']:.2f})" for c, r in smallest.iterrows())
to_exploits = {c: cm.loc[c, "Exploits"] / cm.loc[c].sum() for c in ["Analysis", "DoS"]}
if summary["backdoor_unknown_rate"] < 0.5:
    backdoor_note = ("Most flagged Backdoor records still get one of the 8 known type names instead of "
                     '"Unknown attack": the alert is raised, but the attack name is wrong.')
else:
    backdoor_note = 'Most flagged Backdoor records end up as "Unknown attack", as intended.'
# share of validation known attacks below the Stage 2 cutoff (sent to "Unknown attack" by design).
# Not exactly 5 % when the top probabilities have ties, e.g. a Decision Tree's few leaf values.
pre, _, stage2, _ = load_models()
train = pd.read_csv(path("data/UNSW_NB15_training-set.csv"))
train = train[train["attack_cat"] != "Backdoor"]
_, val = train_test_split(train, test_size=0.15, stratify=train["attack_cat"], random_state=42)   # the S3 split
X_val = pre.transform(val[val["label"] == 1])
proba = stage2.predict_proba(X_val) if config["stage2_type"] == "sklearn" else stage2.predict(X_val, verbose=0)
val_unknown_share = (proba.max(axis=1) < config["stage2_conf_threshold"]).mean()

ext1 = ".keras" if config["stage1_type"] == "autoencoder" else ".joblib"
ext2 = ".keras" if config["stage2_type"] == "keras" else ".joblib"
uses_keras = ".keras" in (ext1, ext2)

text = f"""# Two-stage system, model selection and deployment (Mohamed)

*Generated by `src/write_report_section.py` from `results/*.csv`, `results/eval/` and
`models/config.json`. Re-run it after any change; do not edit the numbers by hand.*

## 1. The two-stage system

Every flow record goes through the shared preprocessor (one-hot `proto`/`service`/`state`,
`log1p` + Max-Min scaling of the numeric columns). Then:

1. **Stage 1 ({w1['model']})** gives an anomaly score
   ({"reconstruction error, the mean squared error between the record and its reconstruction" if config['stage1_type'] == 'autoencoder' else "distance to the nearest K-means centroid"}).
   Score at or below the threshold **{config['stage1_threshold']:.6g}** → **Normal**. The threshold is the
   95th percentile of the scores of the validation Normal records, so about 5 % of normal validation
   traffic is flagged by design.
2. **Stage 2 ({w2['model']})** only sees the flagged records and gives a probability for each of the
   8 known attack types. If the highest probability is below **{config['stage2_conf_threshold']:.4f}**, the record
   is labeled **Unknown attack**; otherwise it gets the most likely type. The cutoff is the 5th
   percentile of the top probability on the validation known-attack records, so {pct(val_unknown_share)} of known
   attacks in validation fall below it and are sent to "Unknown" by design{" (not exactly 5 %, because many records share the same top probability)" if abs(val_unknown_share - 0.05) > 0.005 else ""}.

Backdoor records were removed before the train/validation split and never used for training, fitting
or tuning, so they act as an unseen (zero-day) attack in the test set. Both cutoffs were set on the
validation set only; the test set is used only for the final numbers below.

## 2. Model selection

All 7 models were reloaded and re-scored with the shared preprocessor and split
({n_match} of {len(ver)} checks of the owners' reported numbers matched within 0.0001; see
`results/eval/verification.csv`). The best model per stage was chosen on **validation macro-F1**
(SPECS S7); if two models were within 0.01, the faster one would win. Training times were measured
by each owner on their own machine; prediction times were all measured on the same laptop, for the
full test rows of each stage ({int(summary['test_rows']):,} records for Stage 1, {int(summary['known_attack_rows']):,} known-attack records for Stage 2).

**Stage 1 (is it normal?)**, test truth = Normal vs Attack on all {int(summary['test_rows']):,} test records:

{model_table(s1, 1)}

**Stage 2 (which attack?)**, test = the 8 known attack types:

{model_table(s2, 2)}

**Justification.**
- *Stage 1: {w1['model']}.* Accuracy: higher validation macro-F1 ({w1['val_f1']:.3f} vs {other1['val_f1']:.3f}
  for {other1['model']}), and also higher on test ({w1['f1']:.3f} vs {other1['f1']:.3f}). Execution time:
  {w1['predict_time_s']:.2f} s vs {other1['predict_time_s']:.2f} s to score the whole test set, both fast enough for the app.
  Model complexity: {w1['size_mb']:.2f} MB vs {other1['size_mb']:.2f} MB. Selection reason: {w1['reason']}.
- *Stage 2: {w2['model']}.* Accuracy: highest validation macro-F1 ({w2['val_f1']:.3f}; next is
  {runner2['model']} with {runner2['val_f1']:.3f}). Execution time: {w2['predict_time_s']:.2f} s to classify all
  known-attack test records, vs {runner2['predict_time_s']:.2f} s for {runner2['model']}. Model complexity:
  {w2['size_mb']:.2f} MB vs {runner2['size_mb']:.2f} MB. Selection reason: {w2['reason']}.

## 3. End-to-end results on the test set

The complete system ({w1['model']} + {w2['model']}) on all {int(summary['test_rows']):,} test records:

- Stage 1 detection rate (attacks flagged, Backdoor included): **{pct(summary['stage1_detection_rate'])}**;
  false alarm rate (normal records flagged): **{pct(summary['stage1_false_alarm_rate'])}**.
- On the Normal + 8 known-type records: accuracy **{pct(summary['known_rows_accuracy'])}**,
  macro-F1 **{summary['known_rows_macro_f1']:.3f}** (a known attack labeled "Unknown attack" counts as wrong).
- Known attacks labeled "Unknown attack": **{int(summary['known_attacks_unknown']):,}** of
  {int(summary['known_attack_rows']):,} (**{pct(summary['known_attacks_unknown_rate'])}**).

Per class (whole system, known classes):

{per_class_table}

Confusion matrix: `results/eval/confusion_matrix.png` (rows = true class including Backdoor,
columns = prediction including "Unknown attack").

## 4. Zero-day test: Backdoor

The test set has **{int(summary['backdoor_rows'])}** Backdoor records, a type the models never saw.

- Detection rate (flagged by Stage 1 as not normal): **{pct(summary['backdoor_detection_rate'])}**.
- Unknown rate (labeled "Unknown attack"): **{pct(summary['backdoor_unknown_rate'])}**.
- What the Backdoor records were labeled as: {backdoor_labels}.

{backdoor_note}

## 5. Deployment

The system runs as a Streamlit web app (`app/app.py`), run locally on Windows with Python 3.12
(steps in `README.md`). The app loads `models/preprocessor.joblib`, `models/stage1{ext1}`,
`models/stage2{ext2}` and `models/config.json` (stage types, the two cutoffs and the
class order) through `src/pipeline.py`; no model is hard-coded, so the selected models were dropped in
without code changes.{" The Keras model needs TensorFlow 2.22.0 / Keras 3.16.0, pinned in `requirements.txt`." if uses_keras else ""}

- **Detect attacks** tab: upload a CSV of flow records in UNSW-NB15 format (e.g. `data/sample_demo.csv`,
  a curated 200-record sample of the test set) → a result per record (Normal / attack type /
  Unknown attack) and a summary chart (`figures/app_detect.png`).
- **Model comparison** tab: the table and charts of all 7 models from `results/*.csv`, per stage
  (`figures/app_comparison_stage1.png`, `figures/app_comparison_stage2.png`).

## 6. Limitations

- Weak classes: the lowest per-class F1 scores of the whole system are {weakest_text}. The smallest
  classes are {smallest_text}.
- Analysis and DoS get confused with Exploits: {pct(to_exploits['Analysis'])} of Analysis and
  {pct(to_exploits['DoS'])} of DoS test records are labeled Exploits.
- The test set is distributed differently from the training data: Stage 1 flags
  {pct(w1['val_false_alarm_rate'])} of normal validation records (by design) and {pct(w1['test_false_alarm_rate'])} of normal test records.
- Backdoor: {pct(summary['backdoor_detection_rate'])} detected, but only {pct(summary['backdoor_unknown_rate'])} labeled "Unknown attack".
  "Unknown attack" means low classifier confidence; it does not prove that an attack is new.
- {pct(summary['known_attacks_unknown_rate'])} of known test attacks are labeled "Unknown attack" ({pct(val_unknown_share)} on validation),
  the price of the Stage 2 cutoff.
- The Autoencoder, MLP and SVM were trained on a local CPU rather than in Colab; the MLP used class weights,
  and the Autoencoder received follow-up tuning after its first test scores were published (selection
  stayed on validation; see `report/member4_handoff.md`).
"""

with open(path("report/mohamed_section.md"), "w", encoding="utf-8") as f:
    f.write(text)
print("wrote report/mohamed_section.md")
