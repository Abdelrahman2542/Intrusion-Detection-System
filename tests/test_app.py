# Checks for the Streamlit app (app/app.py), run headless with Streamlit's AppTest.
# Run from the project root:  .venv\Scripts\python.exe tests\test_app.py
# AppTest can't upload files, so run() replaces st.file_uploader with a stub
# that returns the given bytes (or None = nothing uploaded).
import io
import os
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
APP = os.path.join(ROOT, "app", "app.py")
with open(os.path.join(ROOT, "data", "sample_demo.csv"), "rb") as f:
    demo = f.read()


def run(upload):
    at = AppTest.from_file(APP, default_timeout=180)
    with patch.object(st, "file_uploader", side_effect=lambda *a, **k: None if upload is None else io.BytesIO(upload)):
        at.run()
    assert not at.exception, at.exception
    return at


# 1) No upload: the app starts and shows the stand-in banner
at = run(None)
assert "Stand-in models loaded" in at.info[0].value
print("1 no upload: OK, banner shown")

# 2) Demo file: 200 records, metrics add up, prediction + true type are the first columns
at = run(demo)
metrics = {m.label: m.value for m in at.metric}
assert metrics["Records"] == "200", metrics
assert int(metrics["Normal"]) + int(metrics["Known attacks"]) + int(metrics["Unknown attack"]) == 200, metrics
df = at.dataframe[0].value
assert list(df.columns[:2]) == ["prediction", "true type"], list(df.columns[:3])
assert len(df) == 200
print("2 demo upload: OK |", metrics)

# 3) Missing columns: clear error message, no crash
bad = pd.read_csv(io.BytesIO(demo)).drop(columns=["proto", "sbytes"]).to_csv(index=False).encode()
at = run(bad)
assert "Missing columns" in at.error[0].value, at.error
print("3 missing columns: OK |", at.error[0].value.splitlines()[0])

# 4) Empty file: error message, no crash
at = run(b"")
assert at.error, "empty file not caught"
print("4 empty file: OK")

# 5) Upload without attack_cat (real traffic has no labels): no true-type column
nolabel = pd.read_csv(io.BytesIO(demo)).drop(columns=["attack_cat", "label"]).to_csv(index=False).encode()
at = run(nolabel)
assert "true type" not in at.dataframe[0].value.columns
print("5 upload without attack_cat: OK, no true-type column")

# 6) Comparison tab: both tabs exist, the table shows only the chosen stage
at = run(None)
assert [t.label for t in at.tabs] == ["Detect attacks", "Model comparison"]
table = at.dataframe[0].value          # no upload, so the only table is the comparison table
assert (table["stage"] == 1).all() and len(table) >= 1, table
assert not table["model"].str.contains("(stand-in)", regex=False).any()
at.radio[0].set_value(2).run()
assert not at.exception, at.exception
result_files = sorted(Path(ROOT, "results").glob("*.csv"))
all_results = pd.concat([pd.read_csv(path) for path in result_files], ignore_index=True)
team_stage2 = all_results[(all_results.stage == 2) & ~all_results.model.str.contains("(stand-in)", regex=False)]
if team_stage2.empty:
    assert any("No team results" in msg.value for msg in at.info)
else:
    table = at.dataframe[0].value
    assert (table["stage"] == 2).all(), table
    assert set(table.model) == set(team_stage2.model), table
at.checkbox[0].check().run()
assert not at.exception, at.exception
table = at.dataframe[0].value
assert (table["stage"] == 2).all() and len(table) >= 1, table
assert set(table.model) == set(all_results.loc[all_results.stage == 2, "model"]), table
print("6 comparison tab, both stages: OK |", list(table["model"]))

print("all 6 checks passed")
