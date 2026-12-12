# Two-Stage Network Intrusion Detection

ML course team project on the UNSW-NB15 dataset. Stage 1, an anomaly detector trained only on normal traffic, flags suspicious flow records. Stage 2, a classifier trained on the 8 known attack types, names the attack, or answers **Unknown attack** when it is not confident. Backdoor records are never used in training: they are the unseen ("zero-day") attack in the test set.

The final models, chosen on validation macro-F1 (SPECS S7), are listed in `models/config.json` and explained in `report/mohamed_section.md`.

## Run the app on a fresh laptop

You need Python 3.12 and Git.

Windows (Python from python.org, with the "py" launcher), in PowerShell:

```powershell
git clone https://github.com/Abdelrahman2542/Intrusion-Detection-System.git
cd Intrusion-Detection-System
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app\app.py
```

macOS / Linux, in a terminal:

```bash
git clone https://github.com/Abdelrahman2542/Intrusion-Detection-System.git
cd Intrusion-Detection-System
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/app.py
```

On a Mac this needs Apple Silicon (M1 or later) with macOS 12 or newer: TensorFlow 2.22.0 has no build for Intel Macs.

`requirements.txt` includes TensorFlow 2.22.0 (about 400 MB to download), because the selected Stage 1 model is a Keras autoencoder. The install takes a few minutes. The versions are pinned so that the teammates' saved models load correctly: don't upgrade them.

Streamlit opens the app in the browser (http://localhost:8501).

- **Detect attacks** tab: upload `data/sample_demo.csv`, a curated 200-record sample of the test set. You get a result per record (Normal / attack type / Unknown attack) and a summary chart. Any CSV in UNSW-NB15 format works; `id`, `attack_cat` and `label` are optional.
- **Model comparison** tab: all 7 models from `results/*.csv`, per stage.

## Check that everything works

The commands in this section and the next are for Windows. On macOS / Linux, use `.venv/bin/python` and forward slashes (e.g. `.venv/bin/python tests/test_app.py`).

```powershell
.venv\Scripts\python.exe tests\test_app.py
.venv\Scripts\python.exe tests\test_pipeline.py
.venv\Scripts\python.exe src\evaluate.py
```

- `test_app.py`: 6 headless checks of the app.
- `test_pipeline.py`: input and model checks of `src/pipeline.py`.
- `evaluate.py`: scores the full test set with the installed models. It writes the end-to-end confusion matrix, the per-class report and the Stage 1 / Backdoor rates to `results/eval/`.

## How the final models were chosen

```powershell
.venv\Scripts\python.exe src\integrate.py
.venv\Scripts\python.exe src\evaluate.py
.venv\Scripts\python.exe src\write_report_section.py
```

1. `integrate.py` checks the shared split (147,555 train / 26,040 validation rows). It loads every teammate model safely: `.joblib` files through an unpickler that only accepts scikit-learn and numpy objects, and `.keras` files only with built-in layers. Then it:
   - recomputes validation macro-F1 and test metrics, and compares them with the owners' results (`results/eval/verification.csv`);
   - picks the best model per stage on validation (`results/eval/selection.csv`);
   - copies the winners to `models/stage1.*` / `models/stage2.*`;
   - writes `models/config.json`: the Stage 1 threshold (95th percentile of validation Normal scores) and the Stage 2 cutoff (5th percentile of the top probability on validation attacks).
2. `evaluate.py` measures the whole system on the test set.
3. `write_report_section.py` writes `report/mohamed_section.md` from those result files.

## Repository layout

```text
app/        Streamlit app (app.py)
src/        pipeline.py (load_models, predict), integrate.py, evaluate.py, write_report_section.py
tests/      test_app.py (app), test_pipeline.py (pipeline), test_member4_models.py (Keras models)
data/       UNSW-NB15 training / testing CSVs and sample_demo.csv
notebooks/  one notebook per task (EDA, preprocessing, K-means, classical models, deep learning, SVM)
models/     shared preprocessor, each owner's named model, the installed stage1.* / stage2.*, config.json
results/    one model-metric CSV per owner; eval/ holds the system evaluation and integration checks
figures/    EDA, model and app figures
report/     report sections
reference/  original team specification and code snapshots
docs/       proposal, team plan, member 4 guide
```

`src/train_standin.py` generated the temporary models used before the team's models were ready. It needs `--overwrite` and would replace the installed models, so don't run it.
