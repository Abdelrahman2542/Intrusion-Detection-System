# SPECS — ML IDS Project

**Note for AI assistants:** follow these specs exactly. Do not change file names, the data split, the preprocessing, the score formulas or the results CSV format. Write simple lab-style code (plain pandas + scikit-learn / Keras, fit/predict, confusion_matrix, classification_report, short comments); the student must be able to explain every line. If something here seems wrong or impossible, tell the student to ask Mohamed before changing it.

The TA rule: everything in the proposal must be implemented. The checklist at the end lists every promise and its owner.

---

## Shared specs (everyone)

**S1. Environment**
- Train in Google Colab. Save every file to the shared Drive folder "ML IDS Project", never only in the Colab session.
- Drive folder: https://drive.google.com/drive/folders/13KO6FwQfFPEynBBhcTlv64C5m753ptEG?usp=sharing
- Access in Colab: open the link → click the folder name at the top → Organize → Add shortcut → My Drive. Then in every notebook:
```python
from google.colab import drive
drive.mount('/content/drive')
BASE = '/content/drive/MyDrive/ML IDS Project'   # read and save every file under BASE
```
- Don't pip install or upgrade scikit-learn, numpy, pandas or joblib.
- Before saving any model, print `sklearn.__version__`, `numpy.__version__`, `pandas.__version__` (and `tensorflow.__version__` for Keras) and include them in your handoff message. Mohamed's app is pinned to scikit-learn 1.6.1, pandas 2.2.3, numpy 2.4.6, joblib 1.6.0; if Colab's scikit-learn differs, tell Mohamed before saving models.

**S2. Data**
- `data/UNSW_NB15_training-set.csv` (175,341 rows), `data/UNSW_NB15_testing-set.csv` (82,332 rows). Columns: `id`, 42 feature columns, `attack_cat`, `label`.
- Don't drop duplicates or any rows. Don't change the official train/test split.

**S3. Split (exactly this, never your own)**
```python
import pandas as pd
from sklearn.model_selection import train_test_split
train = pd.read_csv(f'{BASE}/data/UNSW_NB15_training-set.csv')
test = pd.read_csv(f'{BASE}/data/UNSW_NB15_testing-set.csv')
train = train[train['attack_cat'] != 'Backdoor']   # Backdoor = zero-day, never in training
tr, val = train_test_split(train, test_size=0.15, stratify=train['attack_cat'], random_state=42)
```
- Check: `tr` = 147,555 rows, `val` = 26,040 rows. If different, stop and ask.
- The test set keeps all rows, including 583 Backdoor rows.

**S4. Preprocessor**
- Only Karim fits it. Everyone else loads `models/preprocessor.joblib` and only calls `.transform()`.
- Input: the 42 feature columns: `X = df.drop(columns=['id', 'attack_cat', 'label'])`.
- Output: dense numpy array, about 194 columns.

**S5. No leakage**
- Never fit anything (preprocessor, model, threshold) on val or test. Tune and choose on val; report final numbers on test.

**S6. Stages**
- **Stage 1 (detector):** train on `tr` rows with `attack_cat == 'Normal'` only.
  - Score: K-means = `kmeans.transform(X).min(axis=1)`; Autoencoder = `np.mean((X - ae.predict(X))**2, axis=1)`.
  - Threshold = 95th percentile of scores on `val` Normal rows. Score > threshold → attack.
- **Stage 2 (classifier):** train on `tr` rows with `attack_cat != 'Normal'` (8 known types). Target = `attack_cat` text. Must output probabilities (`predict_proba` / softmax).
- Save only the model, never a Pipeline containing the preprocessor.
- Final models are trained on `tr` only. Don't retrain on `tr + val`.

**S7. Evaluation and selection**
- Stage 1 models: evaluate on the full test set, truth = `label` (Backdoor counts as attack). Also report detection rate (% attacks flagged) and false alarm rate (% normals flagged) on val and test.
- Stage 2 models (KNN, Decision Tree, Random Forest, MLP, SVM): evaluate on test rows of the 8 known types only. Include `classification_report` and confusion matrix.
- Best model per stage, decided on **val**: Stage 1 = higher val macro-F1 (Normal vs Attack); Stage 2 = higher val macro-F1 (8 types). If close, the faster/smaller model wins.

**S8. Results CSV** (one per person, in `results/`)
- Columns, in this order: `model, stage, accuracy, precision, recall, f1, train_time_s, predict_time_s, size_mb`
- `stage` = 1 or 2. Scores as decimals 0–1. precision/recall/f1 macro-averaged.
- `train_time_s` = seconds for `.fit()`; `predict_time_s` = seconds to score the full test rows the model is evaluated on; `size_mb` = saved file size in MB: `os.path.getsize(path) / 1024**2`. Use `time.perf_counter()`.
- Model names exactly: `K-means`, `Autoencoder`, `KNN`, `Decision Tree`, `Random Forest`, `MLP`, `SVM`.
- Real measurements only; never edit by hand.

**S9. Code style**
- `random_state=42` everywhere; Keras: `keras.utils.set_random_seed(42)`.
- One notebook per task, runs top to bottom without errors.

**S10. Drive folder**
- `data/`, `models/`, `results/`, `notebooks/`, `figures/`, `report/`, `reference/`
- All paths in this file (`data/...`, `models/...`, `results/...`) are inside BASE.
- `reference/` has this file plus Mohamed's app code (pipeline.py, train_standin.py, diag_log1p.py, CLAUDE.md). If anything there disagrees with this file, this file wins.

---

## Per-role details

### 1. Yaseen — EDA + final comparison charts
- Raw CSVs: shapes, dtypes, missing values, duplicate count (report only).
- Class balance: `attack_cat` counts and % for train and test (bar charts); Normal vs Attack.
- Top values of `proto`, `service`, `state` (`'-'` in service = no service).
- Histograms of key numeric features (e.g. dur, sbytes, dbytes, rate, sload, smean, sttl, ct_srv_src), raw vs log scale.
- Box plots of key features grouped by `attack_cat`.
- Seaborn correlation heatmap of numeric features + list of pairs with |r| > 0.9.
- Train vs test: class proportions and a few feature distributions.
- 8–10 numbered insights in markdown.
- Top features: use Karim's feature importance plot (don't recompute).
- Comparison charts (after all results CSVs arrive): per stage, bar charts of accuracy, macro-F1, train time, predict time, model size; one summary table of all 7 models. Skip rows whose model name contains "(stand-in)". Label size as "Model complexity (model size, MB)".
- Files: `01_eda.ipynb`, `figures/eda_*.png`, `06_model_comparison.ipynb`, `figures/comparison_*.png`, `report/comparison_table.csv` (not in `results/`, which only holds model results).

### 2. Karim — preprocessor, feature importance, K-means
**A. Preprocessor (deadline Tue 1 Dec, 11 PM)**
- Split as S3; confirm 147,555 / 26,040.
- Check no numeric column has negative values.
```python
import numpy as np, joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, FunctionTransformer

cat_cols = ['proto', 'service', 'state']
X_tr = tr.drop(columns=['id', 'attack_cat', 'label'])
num_cols = [c for c in X_tr.columns if c not in cat_cols]
num_pipe = Pipeline([('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
                     ('scale', MinMaxScaler())])
pre = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
    ('num', num_pipe, num_cols)])
pre.fit(X_tr)
joblib.dump(pre, f'{BASE}/models/preprocessor.joblib')
```
- Use `np.log1p` directly (no lambda). Keep `feature_names_out='one-to-one'`.
- Checks: about 194 output columns; val and test transform without errors; a row with an unseen `proto` value doesn't crash.
- Post "preprocessor ready" + versions in the group.

**B. Feature importance + K-means (deadline Fri 4 Dec)**
- `RandomForestClassifier` on preprocessed `tr`, target `attack_cat` (9 classes incl. Normal). Plot top 20 with `pre.get_feature_names_out()`. Send to Yaseen.
- K-means on `tr` Normal rows: `KMeans(n_clusters=k, n_init=10, random_state=42)`; elbow plot (inertia, k = 2..15) to choose k.
- Score + threshold as S6. Evaluate as S7.
- log1p comparison: fit a MinMax-only preprocessor on `tr` (throwaway, don't save), run K-means with it, compare val detection rate. (Mohamed's quick test, k=5: 38.4% without → 45.4% with log1p.)
- Files: `02_preprocessing.ipynb`, `03_kmeans_detector.ipynb`, `models/preprocessor.joblib`, `models/stage1_kmeans.joblib`, `results/karim_results.csv` (1 row).
- Handoff message: k, threshold, val macro-F1 (Normal vs Attack), val detection rate, val false alarm rate, versions.

### 3. Abdelrahman Mahmoud — KNN, Decision Tree, Random Forest (Stage 2)
- Data and target as S6; preprocessor transform only.
- KNN: cap training at 10,000 rows per attack type (random_state=42). Try k = 5, 7, 9, 11; choose by val macro-F1.
- Decision Tree: try `max_depth` in {10, 15, 20} × `min_samples_leaf` in {5, 20}; choose by val macro-F1. Never leave the tree fully grown.
- Random Forest: `n_estimators=100`, `max_depth` in {15, 20}; save with `joblib.dump(model, path, compress=3)`.
- Try `class_weight='balanced'` once for DT and RF; keep the better val macro-F1.
- Per model: val macro-F1, test metrics (S7), classification_report, confusion matrix (8 classes), timings and size (S8).
- Files: `04_classical_models.ipynb`, `models/stage2_knn.joblib`, `models/stage2_dt.joblib`, `models/stage2_rf.joblib`, `results/abdelrahman_m_results.csv` (3 rows).
- Handoff message: chosen hyperparameters + val macro-F1 per model, versions.

### 4. Abdelrahman Ehab — Autoencoder (Stage 1) + MLP + SVM (Stage 2)
- Mon 30 Nov: post `tensorflow.__version__` from Colab in the group.
- `keras.utils.set_random_seed(42)`.
- **Autoencoder:** train on `tr` Normal rows, validate on `val` Normal rows, `EarlyStopping(restore_best_weights=True)`. Dense hourglass, e.g. input → 64 → 16 → 64 → input, relu, sigmoid output, loss mse, adam. Score + threshold as S6, evaluate as S7. Save `model.save('stage1_ae.keras')`.
- **MLP:** Keras Dense(128, relu) → Dense(64, relu) → Dense(8, softmax). Labels with `LabelEncoder` fitted on `tr` attack labels; `sparse_categorical_crossentropy`; EarlyStopping on val. Evaluate as S7. Save `model.save('stage2_mlp.keras')`.
- **SVM (in `07_svm.ipynb`):**
  - Data and target as S6; preprocessor `.transform()` only.
  - Cap training at 3,000 rows per attack type (random_state=42); smaller classes keep all their rows. The cap applies to `tr` only; val and test stay complete.
  - `SVC(kernel='rbf', probability=True, random_state=42)`; try C in {1, 10}; choose by val macro-F1.
  - Predictions = `svm.classes_[proba.argmax(axis=1)]` with `proba = svm.predict_proba(X)`, never `.predict()` (with `probability=True` the two can disagree, and the app uses `predict_proba`). Use these predictions for the val macro-F1 and all test metrics.
  - Evaluate as S7 (classification_report + 8-class confusion matrix on test known types); timings and size as S8. Model name exactly `SVM`.
- Files: `05_deep_learning.ipynb` (with loss curves), `07_svm.ipynb`, `models/stage1_ae.keras`, `models/stage2_mlp.keras`, `models/stage2_svm.joblib`, `results/abdelrahman_e_results.csv` (3 rows).
- Handoff message: TF version, AE threshold, AE val macro-F1 (Normal vs Attack), AE val detection + false alarm rate, MLP val macro-F1, MLP class order `list(le.classes_)`, chosen C + SVM val macro-F1, versions.

### 5. Mohamed — integration
- Choose best per stage (S7); write the selection justification (accuracy, execution time, model complexity).
- Copy winners to `models/stage1.*` / `models/stage2.*`; write `config.json` (stage types, Stage 1 threshold, class names, no `"standin"` flag).
- Stage 2 confidence cutoff = 5th percentile of the top predicted probability on val known-attack rows.
- Remove stand-in results; run `src/evaluate.py` and `tests/test_app.py`; confirm the stand-in banner is gone.

### 6. Ali — report and video
- Report (A4, numbered figures/tables): 1 Introduction & problem, 2 Dataset & EDA, 3 Preprocessing, 4 Stage 1 models, 5 Stage 2 models, 6 Model comparison & selection (accuracy, execution time, model complexity), 7 Two-stage system & zero-day test, 8 Deployment, 9 Conclusion & limitations, References.
- Check every number against the results CSVs. Tick off the checklist below.
- Limitations: weak small classes (Worms, Shellcode, Analysis); Analysis/DoS confused with Exploits; test set distributed differently from training (more false alarms on test); Backdoor detection and Unknown rates as measured.
- Video (~5 min unless the TA says otherwise): problem → dataset → two-stage idea → model comparison → app demo (upload `sample_demo.csv`) → zero-day result → conclusion. Say the demo file is a curated sample. Never show the "Stand-in models loaded" banner.

---

## Proposal checklist (promise → owner)
- EDA: class balance, feature distributions, correlations → Yaseen
- Top features (RF feature importance) → Karim
- EDA notebook with histograms, box plots, correlation heatmap → Yaseen
- One preprocessing pipeline for training and the app; drop ID, one-hot proto/service/state, scale numeric → Karim
- Backdoor removed from training, kept as the "new" attack → everyone (S3)
- 7 trained models: K-means → Karim; Autoencoder (Keras) + MLP + SVM → Abdelrahman Ehab; KNN, Decision Tree, Random Forest → Abdelrahman Mahmoud
- Accuracy, precision, recall, F1, confusion matrix, training and prediction time, model size per model → each model's owner
- Comparison table + best model per stage → Yaseen (charts/table), Mohamed (selection)
- Best detector + best classifier combined; low confidence → "unknown attack" → Mohamed
- Backdoor detection measured → Mohamed
- Streamlit app: upload CSV, result per record, summary chart, model comparison page → Mohamed (done)
- Report + demo video → Ali
- Tools: Colab, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, TensorFlow/Keras, Streamlit → everyone
