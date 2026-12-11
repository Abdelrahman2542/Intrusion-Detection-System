# Two-Stage Network Intrusion Detection

A university machine learning project using UNSW-NB15 to distinguish normal traffic, known attack types, and low-confidence **Unknown attack** predictions.

**Current status: working prototype, not the final model selection.** The app uses Karim's completed K-means detector and a temporary Random Forest classifier. The configuration intentionally keeps `"standin": true`. An Unknown prediction means low classifier confidence; it does not prove a previously unseen attack was identified.

## Run locally

Use **Python 3.12** and run these commands from the repository root. The committed datasets and models are sufficient to run the app; training is not required.

Windows PowerShell:

```powershell
git clone https://github.com/Abdelrahman2542/Intrusion-Detection-System.git
cd Intrusion-Detection-System
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app/app.py
```

If the Python launcher is unavailable, use the path to your Python 3.12 executable instead of `py -3.12`.

macOS / Linux:

```bash
git clone https://github.com/Abdelrahman2542/Intrusion-Detection-System.git
cd Intrusion-Detection-System
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/app.py
```

Open the local URL printed by Streamlit and upload `data/sample_demo.csv`. It is a curated **200-record demonstration sample**, not an evaluation set. The app accepts the 42 feature columns; `id`, `attack_cat`, and `label` are optional. The Detect attacks tab shows a prediction per row and a summary chart. The Model comparison tab defaults to team results; historical stand-in results are available through an explicit checkbox.

## Implemented work

| Area | Committed work | Status |
| --- | --- | --- |
| Data and EDA | Both CSVs, `01_eda.ipynb`, eight EDA figures, ten insights | Completed |
| Preprocessing | `02_preprocessing.ipynb`, shared fitted preprocessor | Completed |
| Feature importance and detector | `03_kmeans_detector.ipynb`, RF top-20 plot, elbow plot, K-means and results | Completed |
| App and pipeline | CSV upload, two-stage inference, comparison tab, app checks | Prototype with temporary Stage 2 |
| Evaluation | Evaluation script and existing confusion matrix | Provisional system results |
| Member 4 models | Autoencoder, MLP and SVM notebooks, named models and measured results | Handoff candidates; see member 4 guide |
| Member 3 models | KNN, Decision Tree and final Random Forest submissions | Pending |
| Final comparison notebook, report and video | No completed deliverables committed yet | Pending |

Installation, tests and app startup do not train models. The RF used for feature importance is separate from the temporary Stage 2 classifier.

## Prediction flow

```text
42 flow features -> shared preprocessing -> Stage 1 anomaly score
                                             |
                           score <= threshold -> Normal
                           score > threshold  -> Stage 2 probabilities
                                                  |
                              confident -> known attack type
                              low confidence -> Unknown attack
```

The shared preprocessor one-hot encodes `proto`, `service`, and `state`, then applies `log1p` and MinMax scaling to numeric columns, producing 194 features. K-means scores distance to the nearest centroid. The active detector has 10 clusters and threshold `1.1531702038903258`, determined from validation Normal records.

Backdoor is removed **before** splitting the official training CSV into 147,555 training and 26,040 validation records. The complete test CSV retains all 583 Backdoor records. Models fit on training only; validation is used for selection and thresholds; test data is used for measurement.

## Repository layout

```text
app/           Streamlit interface
src/           Active prediction, evaluation and prototype utilities
tests/         Pipeline integration checks and headless app checks
data/          Full training/test CSVs and curated sample_demo.csv
notebooks/     EDA and model-training notebooks, with saved outputs
models/        Shared preprocessor, named detector, active models, config
results/       Model-metric CSVs; eval/ holds system confusion matrices
figures/       EDA, feature importance and K-means plots
reference/     Original team specification and reference code snapshots
docs/          Supplied proposal, updated team plan and repository guidance
report/        Destination for the team's report; currently a placeholder
```

See [repository guidance](docs/repository-guide.md) for artifact provenance, Colab setup and team handoffs. Executable code lives in `src/`; original copies in `reference/` are retained as snapshots.

## Verify the existing system

Windows commands (use `.venv/bin/python` on macOS / Linux):

```powershell
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe tests/test_pipeline.py
.venv/Scripts/python.exe tests/test_app.py
.venv/Scripts/python.exe src/evaluate.py --output-dir .tmp/evaluation
```

Tests load existing models without training. Evaluation scores the full test set and reports known-class metrics plus Backdoor detection and Unknown rates. `--output-dir` keeps a verification run separate from committed results; omitting it writes to `results/eval/`. These are prototype results while the stand-in flag is enabled.

`src/make_demo_sample.py` recreates the curated demo CSV. `src/diag_log1p.py` runs an existing exploratory K-means comparison and is not part of installation or verification.

`src/train_standin.py` is a historical prototype generator, not the team's final training notebook. It requires `--overwrite` because it replaces active models, configuration and `results/standin.csv`, including replacing the active team detector with the earlier five-cluster prototype. Do not run it to launch or test the current app.

## Data and environment

Both full CSVs are tracked: 175,341 training rows and 82,332 test rows, each with 45 columns. Raw files are unchanged. See [data/README.md](data/README.md) for the source and checksums.

Model-library versions in `requirements.txt` match those recorded in the saved notebooks. Streamlit and Seaborn are pinned for the local app and EDA environment. TensorFlow/Keras are optional in `requirements-deep-learning.txt`; the member 4 handoff records TensorFlow 2.22.0 and Keras 3.16.0 for its local CPU run. The current sklearn-only app still needs only `requirements.txt`. Local installation does not change Colab.

## Project documents and scope

- [Original proposal](docs/proposal.pdf)
- [Updated team plan](docs/team-plan-updated.txt), which replaces the old dates
- [Team specification](reference/SPECS.md), preserved unchanged

Member 4 includes SVM as assigned in the shared specification. The original proposal and updated plan remain unchanged, including their earlier six-model list. No other member's unfinished work is implemented on this branch.

## Member 4 training and handoff

See [the member 4 guide](docs/member4.md) for Autoencoder/MLP/SVM notebook links, local and Colab setup, artifact contracts and validation commands. These models are delivered under their own filenames; the active app configuration remains unchanged until Mohamed selects the final models.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-notebooks.txt
.venv/Scripts/python.exe src/run_member4_notebooks.py
.venv/Scripts/python.exe src/write_member4_handoff.py
.venv/Scripts/python.exe tests/test_member4_models.py
```

The runner trains the full specified models and updates their own notebook outputs and artifacts. It does not train any other member's models.
