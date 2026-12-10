# Project: Two-Stage Hybrid Network Intrusion Detection (ML course, team project)

I'm Mohamed, responsible for **part 5: the two-stage system + Streamlit app**.
Teammates build the other parts in Google Colab and will hand me their files later.
Until then, I use simple **stand-in** models so the app works end to end.

## Read first
- `docs/proposal.pdf`: what we promised. Build everything it promises and nothing extra. Anything promised but missing loses marks.
- `docs/guidelines.md`: course requirements and grading.
- `docs/SPECS.md`: the team plan (roles, split, preprocessor, results format). If this file and SPECS disagree, SPECS wins.
- `docs/labs/*.ipynb`: course lab notebooks. Match their code style.

## The system
- Dataset: UNSW-NB15 official split, `data/UNSW_NB15_training-set.csv` (175,341 rows) and `data/UNSW_NB15_testing-set.csv` (82,332 rows). Check the row counts; some copies online have the two names swapped.
- Label columns: `label` (0 normal / 1 attack) and `attack_cat` (attack type). Drop `id`.
- **Backdoor** rows are removed from ALL training. They are only used in testing, as an unseen ("zero-day") attack.
- **Validation split**: after removing Backdoor, hold out a stratified 15% of the training CSV:
  `train_test_split(df, test_size=0.15, stratify=df["attack_cat"], random_state=42)`.
  Both cutoffs are tuned on it, NEVER on the test set:
  - Stage 1 cutoff: 95th percentile of the score on validation **normal** rows.
  - Stage 2 confidence cutoff: tuned on validation known-attack rows.
- **Stage 1 (is it normal?)**: anomaly detector trained on normal traffic only. Score > threshold → go to Stage 2, else "Normal".
  - Final: Keras autoencoder (reconstruction error) or K-means (distance to nearest centroid), whichever the team finds better.
  - Stand-in: K-means.
- **Stage 2 (which attack?)**: classifier trained on known attack types only (no Normal, no Backdoor).
  - Max predicted probability < confidence threshold → "Unknown attack", else the predicted type.
  - Final: best of KNN / Decision Tree / Random Forest / MLP / SVM (7 models total). Stand-in: Random Forest.

## Handoff contract (real models must drop in with NO code changes)
- `models/preprocessor.joblib`: ONE fitted sklearn `ColumnTransformer` (Karim fits it, as in SPECS 2A),
  fit on the 42 feature columns (`df.drop(columns=['id', 'attack_cat', 'label'])` of `tr`):
  `OneHotEncoder(handle_unknown='ignore')` on proto/service/state; `np.log1p` then `MinMaxScaler` (Max-Min normalization, slides Ch1/Ch6) on the numeric columns.
  Fit on a DataFrame, it picks its columns by name, so `predict()` can pass a df that still has `id`/`attack_cat`/`label`.
  Since 2026-12-08 `models/preprocessor.joblib` is Karim's (verified); `train_standin.py` loads it and only transforms.
  The old stand-in preprocessor (MinMax only) is kept as `models/preprocessor_old.joblib`, unused.
- `models/stage1.*`: `.joblib` (K-means) or `.keras` (autoencoder).
  The `stage1_threshold` must use the same score `src/pipeline.py` computes:
  K-means = `kmeans.transform(X).min(axis=1)`; autoencoder = `np.mean((X - ae.predict(X)) ** 2, axis=1)` (per-row MSE on preprocessed X).
- `models/stage2.*`: `.joblib` (sklearn classifier, probabilities from `predict_proba`)
  or `.keras` (Keras MLP, probabilities = its softmax output from `predict`).
- `models/config.json`: `stage1_type` (`"kmeans"` / `"autoencoder"`), `stage1_threshold`,
  `stage2_type` (`"sklearn"` / `"keras"`), `stage2_conf_threshold`, `class_names`.
  `class_names` is never typed by hand; its order must match the probability columns:
  sklearn → `list(clf.classes_)`; keras → `list(label_encoder.classes_)` of the LabelEncoder used to encode y.
  `keras` is only imported when a stage's type needs it.
  Only the stand-in config has `"standin": true` (the app then shows a "Stand-in models loaded" banner); real configs leave it out.
- `results/*.csv`: metrics with columns `model, stage, accuracy, precision, recall, f1, train_time_s, predict_time_s, size_mb`
  (precision / recall / f1 are macro-averaged).

## Evaluation (step 4) must report
- Backdoor **detection rate**: % of test Backdoor rows flagged by Stage 1.
- Backdoor **Unknown rate**: % of test Backdoor rows that end up as "Unknown attack".

## Folder layout
```
data/      raw CSVs + sample_demo.csv
models/    saved models + config.json
results/   model-metric CSVs only (the comparison page reads results/*.csv)
  eval/    evaluation outputs (confusion matrix CSV/PNG, ...), never read by the comparison page
src/       train_standin.py, pipeline.py (load_models(), predict(df, models))
app/       app.py (Streamlit)
tests/     test_app.py (6 headless AppTest checks of the app)
docs/      proposal.pdf, guidelines.md, SPECS.md, labs/
```

## Commands (run from the project root)
- Train stand-ins: `.venv\Scripts\python.exe src\train_standin.py`
- Test-set evaluation: `.venv\Scripts\python.exe src\evaluate.py`
- Run the app: `.venv\Scripts\streamlit run app\app.py`
- App checks: `.venv\Scripts\python.exe tests\test_app.py` (run after every app.py change; all 6 must pass)

## App (only what the proposal promises)
- Page 1: upload a CSV of flow records (UNSW-NB15 format) → result per record (Normal / attack type / Unknown) + summary chart.
- Page 2: model comparison table + chart from `results/*.csv`.

## Rules for working with me
- Python 3.12 in `.venv`. Colab is on Python 3.13; we stay on 3.12.
- Library versions in `requirements.txt` match Colab, so models saved there load here.
  When we install TensorFlow, pin the exact version my teammate's Colab reports (`tf.__version__`).
- Code style like the labs: plain pandas + scikit-learn, `fit` / `predict`, `confusion_matrix`, `classification_report`, short comments, no heavy abstractions.
- Keep it simple. I must be able to explain every line to my TA, so explain each part as you build it.
- Ask me before installing anything big or changing the plan.
- Keep saved models small (Random Forest: limit trees/depth, joblib compress).
