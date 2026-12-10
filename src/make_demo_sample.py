# Step 5: build data/sample_demo.csv, a small file to upload in the app / demo video.
# 200 TEST rows: 80 Normal, 12 of each of the 8 known attack types, 24 Backdoor (unseen attack).
# All original columns are kept (incl. attack_cat), so the app can show the true type next to the prediction.
# Run from the project root:  .venv\Scripts\python.exe src\make_demo_sample.py
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

test = pd.read_csv(ROOT / "data/UNSW_NB15_testing-set.csv")

counts = {"Normal": 80, "Backdoor": 24}
for cat in ["Analysis", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]:
    counts[cat] = 12

parts = [test[test["attack_cat"] == cat].sample(n, random_state=42) for cat, n in counts.items()]
demo = pd.concat(parts).sample(frac=1, random_state=42)   # shuffle so the types are mixed like real traffic

demo.to_csv(ROOT / "data/sample_demo.csv", index=False)
print(demo.shape)
print(demo["attack_cat"].value_counts())
