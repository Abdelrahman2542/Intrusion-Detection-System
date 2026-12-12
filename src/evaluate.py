from pathlib import Path
import argparse

# Step 4: end-to-end evaluation of the two-stage system on the TEST set.
# The cutoffs were fixed on validation data in src/integrate.py; here we only measure.
# Run from the project root:  .venv\Scripts\python.exe src\evaluate.py
import matplotlib
matplotlib.use("Agg")   # Save figures without requiring a desktop GUI.
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report

from pipeline import load_models, predict

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser(description="Evaluate the currently configured two-stage system.")
parser.add_argument("--output-dir", type=Path, default=ROOT / "results/eval",
                    help="Where to save the confusion matrix (default: results/eval)")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

models = load_models()
config = models[3]
if config.get("standin"):
    print("PROVISIONAL: the active system includes a temporary Stage 2 classifier.")
known = config["class_names"]          # the 8 known attack types

test = pd.read_csv(ROOT / "data/UNSW_NB15_testing-set.csv")
pred = predict(test, models)           # Normal / known type / Unknown attack
true = test["attack_cat"].values       # Normal / 9 attack types (incl. Backdoor)

# 1) End-to-end confusion matrix (rows = true, columns = predicted)
rows = ["Normal"] + known + ["Backdoor"]
cols = ["Normal"] + known + ["Unknown attack"]
cm = pd.crosstab(pd.Series(true, name="true"), pd.Series(pred, name="predicted"))
cm = cm.reindex(index=rows, columns=cols, fill_value=0)
cm.to_csv(args.output_dir / "confusion_matrix.csv")
print("End-to-end confusion matrix")
print(cm.to_string(), "\n")   # to_string: print every column

# PNG: number = count, colour = share of the true row (so small classes are visible too)
share = cm.div(cm.sum(axis=1), axis=0)
plt.figure(figsize=(11, 8))
plt.imshow(share, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="share of true row")
plt.xticks(range(len(cols)), cols, rotation=45, ha="right")
plt.yticks(range(len(rows)), rows)
for i in range(len(rows)):
    for j in range(len(cols)):
        plt.text(j, i, cm.iloc[i, j], ha="center", va="center", fontsize=8,
                 color="white" if share.iloc[i, j] > 0.5 else "black")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Two-stage system on the test set")
plt.tight_layout()
plt.savefig(args.output_dir / "confusion_matrix.png", dpi=120)
plt.close()

# 2) classification_report for the known classes (Normal + 8 known types, Backdoor left out)
# a known attack predicted as "Unknown attack" counts as a miss
is_known = pd.Series(true).isin(["Normal"] + known).values
print("Classification report, known classes")
print(classification_report(true[is_known], pred[is_known], labels=["Normal"] + known, zero_division=0))
report = classification_report(true[is_known], pred[is_known], labels=["Normal"] + known, zero_division=0,
                               output_dict=True)
pd.DataFrame(report).T.to_csv(args.output_dir / "classification_report.csv")
summary = {"test_rows": len(test),
           "known_rows_accuracy": accuracy_score(true[is_known], pred[is_known]),
           "known_rows_macro_f1": f1_score(true[is_known], pred[is_known], labels=["Normal"] + known,
                                           average="macro", zero_division=0)}

# 3) Stage 1 on its own: Normal (0) vs Attack (1), Backdoor counted as attack
s1_true = test["label"].values
s1_pred = (pred != "Normal").astype(int)   # anything not "Normal" was flagged by Stage 1
print("Stage 1 alone, Normal vs Attack (attack = positive class)")
print("accuracy :", round(accuracy_score(s1_true, s1_pred), 4))
print("precision:", round(precision_score(s1_true, s1_pred), 4))
print("recall   :", round(recall_score(s1_true, s1_pred), 4))
print("f1       :", round(f1_score(s1_true, s1_pred), 4))
summary["stage1_detection_rate"] = s1_pred[s1_true == 1].mean()     # % of attacks flagged (Backdoor included)
summary["stage1_false_alarm_rate"] = s1_pred[s1_true == 0].mean()   # % of normal traffic flagged
print("detection rate  :", round(100 * summary["stage1_detection_rate"], 1), "%")
print("false alarm rate:", round(100 * summary["stage1_false_alarm_rate"], 1), "%\n")

# 3b) Known attacks (the 8 trained types) that the system calls "Unknown attack"
known_attack = pd.Series(true).isin(known).values
summary["known_attack_rows"] = known_attack.sum()
summary["known_attacks_unknown"] = (pred[known_attack] == "Unknown attack").sum()
summary["known_attacks_unknown_rate"] = summary["known_attacks_unknown"] / summary["known_attack_rows"]
print("known attacks labeled Unknown attack:", summary["known_attacks_unknown"], "of", summary["known_attack_rows"],
      f"({100 * summary['known_attacks_unknown_rate']:.1f} %)\n")

# 4) Backdoor = the unseen ("zero-day") attack
bd_pred = pd.Series(pred[true == "Backdoor"])
print("Backdoor rows in test:", len(bd_pred))
print("detection rate (flagged by Stage 1):", round(100 * (bd_pred != "Normal").mean(), 1), "%")
print("Unknown rate (labeled Unknown attack):", round(100 * (bd_pred == "Unknown attack").mean(), 1), "%")
print("what the Backdoor rows were labeled as:")
print(bd_pred.value_counts())
summary["backdoor_rows"] = len(bd_pred)
summary["backdoor_detection_rate"] = (bd_pred != "Normal").mean()
summary["backdoor_unknown_rate"] = (bd_pred == "Unknown attack").mean()

# 5) Save the key numbers (the report reads them from here)
pd.Series(summary, name="value").rename_axis("metric").to_csv(args.output_dir / "summary.csv")
