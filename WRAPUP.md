# WRAPUP: final integration (overnight run, 12 Dec 2026)

Branch `final-integration`, opened as a **draft PR** against `main`. Nothing was merged, nothing was pushed to `main`, and nothing in Drive was changed.

## In short

- **All 7 models check out.** Each one loads safely, takes 194 features and outputs the right classes. **44/44** of the owners' reported numbers reproduce (val macro-F1, test accuracy/precision/recall/F1, size, thresholds).
- **Selected per SPECS S7, on validation macro-F1:**
  - **Stage 1: Autoencoder**, 0.835 vs K-means 0.728.
  - **Stage 2: Decision Tree**, 0.674; next are MLP 0.661 and RF 0.659. No other model was within 0.01, so the tie-break was never needed. The Decision Tree is also the fastest and smallest.
- **The app now uses them**, no "standin" flag:
  - Stage 1 threshold: 1.387e-05 (identical to Ehab's).
  - Stage 2 cutoff: 0.403.
  - The stand-in results and the stand-in checkbox are gone.
- **Zero-day test:** Backdoor detection rate **95.7 %**, Backdoor Unknown rate **17.8 %**. That is not near 0, so no red flag.
- **All of it is tested:**
  - `test_app.py` 6/6 pass, `test_pipeline.py` 7/7 pass.
  - Ehab's `test_member4_models.py` 7/7 pass.
  - Headless smoke run with `sample_demo.csv` and screenshots: OK.
  - Fresh-clone test of the pushed branch: OK (details in step 10).
- **The app now needs TensorFlow 2.22.0** (because the Stage 1 winner is a Keras model). It's pinned in `requirements.txt`, and the README has the run steps for a fresh Windows laptop.

## What I did, step by step

1. **Inventory** (repo + Drive, Drive copies downloaded read-only and compared by SHA-256): table below. Nothing in Drive was missing from the repo or newer than it, so no files were brought over.
2. **TensorFlow**: `pip install -r requirements-deep-learning.txt` (Ehab's file: TF 2.22.0 + Keras 3.16.0 + our pins). numpy 2.4.6 / pandas 2.2.3 / scikit-learn 1.6.1 / joblib 1.6.0 are unchanged, and `pip check` is clean. Both `.keras` files load (built-in Dense layers only).
3. **Verification**: `src/integrate.py` does the following, with outputs in `results/eval/verification.csv` and `selection.csv`:
   - checks the S3 split (147,555 / 26,040; test 82,332 with 583 Backdoor);
   - checks the preprocessor's SHA-256 (it equals the one Ehab recorded) and its 194 output columns;
   - safe-loads each model, then recomputes its threshold, val macro-F1 and test metrics.
4. **Selection** per S7 (justification below and in `report/mohamed_section.md`).
5. **Install**:
   - `models/stage1.keras` = `stage1_ae.keras`, `models/stage2.joblib` = `stage2_dt.joblib` (SHA-256 checked). The old `models/stage1.joblib` alias was removed.
   - `config.json`: `autoencoder` / `sklearn`, the recomputed threshold, `class_names` = `list(dt.classes_)`, cutoff = 5th percentile of the top val probability on val known-attack rows.
6. **Results folder**: `results/standin.csv` was removed. Every results CSV uses `size_mb` = bytes / 1024² (checked against each model file, 7/7).
7. **Evaluation**: `src/evaluate.py` on all 82,332 test rows. It now also saves the Stage 1 detection/false-alarm rates, the known-attacks→Unknown count, `summary.csv` and `classification_report.csv` to `results/eval/`.
8. **App**:
   - Removed the dead stand-in checkbox (your answer).
   - Test 1 now asserts the banner is absent; test 6 lost its checkbox lines.
   - Screenshots: `figures/app_detect.png`, `figures/app_comparison_stage1.png`, `figures/app_comparison_stage2.png`.
9. **Report section**: `src/write_report_section.py` → `report/mohamed_section.md`. Every number in it is read from the results files.
10. **README** rewritten: fresh Windows laptop steps, checks, and how the models were chosen. Then a fresh-clone test of the pushed branch: `git clone --branch final-integration`, `py -3.12 -m venv .venv`, `pip install -r requirements.txt`. Results: `pip check` clean; numpy 2.4.6 / pandas 2.2.3 / scikit-learn 1.6.1 / joblib 1.6.0 / TF 2.22.0 / Keras 3.16.0 / streamlit 1.68.0; `test_app.py` 6/6, `test_pipeline.py` 7/7, `src/pipeline.py` self-check passed.
11. **Checklist**: below.
12. **Commits**: in logical steps, no AI attribution lines, then a push of `final-integration` and the draft PR.

## Inventory (SPECS deliverables)

| Owner | File | Repo | Drive | Size (bytes) | Repo vs Drive |
|---|---|---|---|---:|---|
| Karim | `notebooks/02_preprocessing.ipynb` | present | present | 28759 | identical (SHA-256) |
| Karim | `notebooks/03_kmeans_detector.ipynb` | present | present | 107947 | identical (SHA-256) |
| Karim | `models/preprocessor.joblib` | present | present | 8053 | identical (SHA-256) |
| Karim | `models/stage1_kmeans.joblib` | present | present | 206647 | identical (SHA-256) |
| Karim | `results/karim_results.csv` | present | present | 220 | identical (SHA-256) |
| Karim | `figures/rf_feature_importance_top20.png` | present | present | 72158 | identical (SHA-256) |
| Karim | `figures/kmeans_elbow.png` | present | present | 46127 | identical (SHA-256) |
| Abdelrahman M. | `notebooks/04_classical_models.ipynb` | present | MISSING | 206249 | repo only |
| Abdelrahman M. | `models/stage2_knn.joblib` | present | present | 5473199 | identical (SHA-256) |
| Abdelrahman M. | `models/stage2_dt.joblib` | present | present | 82311 | identical (SHA-256) |
| Abdelrahman M. | `models/stage2_rf.joblib` | present | present | 28538978 | identical (SHA-256) |
| Abdelrahman M. | `results/abdelrahman_m_results.csv` | present | present | 515 | identical (SHA-256) |
| Abdelrahman E. | `notebooks/05_deep_learning.ipynb` | present | MISSING | 286835 | repo only |
| Abdelrahman E. | `notebooks/07_svm.ipynb` | present | MISSING | 92381 | repo only |
| Abdelrahman E. | `models/stage1_ae.keras` | present | MISSING | 829127 | repo only |
| Abdelrahman E. | `models/stage2_mlp.keras` | present | MISSING | 430461 | repo only |
| Abdelrahman E. | `models/stage2_svm.joblib` | present | MISSING | 1211251 | repo only |
| Abdelrahman E. | `results/abdelrahman_e_results.csv` | present | MISSING | 496 | repo only |
| Yaseen | `notebooks/01_eda.ipynb` | present | present | 1076447 | identical (SHA-256) |
| Yaseen | `figures/eda_boxplots_by_attack.png` | present | present | 272663 | identical (SHA-256) |
| Yaseen | `figures/eda_class_balance.png` | present | present | 84592 | identical (SHA-256) |
| Yaseen | `figures/eda_correlation_heatmap.png` | present | present | 149688 | identical (SHA-256) |
| Yaseen | `figures/eda_histograms_raw_vs_log.png` | present | present | 175397 | identical (SHA-256) |
| Yaseen | `figures/eda_normal_vs_attack.png` | present | present | 54428 | identical (SHA-256) |
| Yaseen | `figures/eda_top_categoricals.png` | present | present | 92165 | identical (SHA-256) |
| Yaseen | `figures/eda_train_vs_test_classes.png` | present | present | 62140 | identical (SHA-256) |
| Yaseen | `figures/eda_train_vs_test_features.png` | present | present | 65496 | identical (SHA-256) |
| Yaseen | `notebooks/06_model_comparison.ipynb` | **MISSING** | **MISSING** | | - |
| Yaseen | `figures/comparison_*.png` | **MISSING** | **MISSING** | | - |
| Yaseen | `report/comparison_table.csv` | **MISSING** | **MISSING** | | - |

Also in Drive, though not a deliverable: `models/config.json`, uploaded by Abdelrahman M. It is byte-identical to the old stand-in config. It's harmless, but it could confuse someone.

### Verification (`results/eval/verification.csv`)

All 7 models load safely, take 194 features and output the right classes (Stage 2 = the 8 known types in sorted order).

| Model | Stage | Safe load, 194 features, classes | Checks matched | Val macro-F1 reported → recomputed | Test macro-F1 reported → recomputed | Largest abs. difference (scores) |
|---|---|---|---|---|---|---|
| K-means | 1 | OK | 7/7 | 0.7278 → 0.7278 | 0.7684 → 0.7684 | 5.6e-17 |
| Autoencoder | 1 | OK | 7/7 | 0.8348 → 0.8348 | 0.8677 → 0.8677 | 0.0e+00 |
| KNN | 2 | OK | 6/6 | 0.6004 → 0.6004 | 0.5355 → 0.5355 | 1.7e-10 |
| Decision Tree | 2 | OK | 6/6 | 0.6743 → 0.6743 | 0.5961 → 0.5961 | 4.5e-05 |
| Random Forest | 2 | OK | 6/6 | 0.6589 → 0.6589 | 0.5965 → 0.5965 | 3.1e-05 |
| MLP | 2 | OK | 6/6 | 0.6615 → 0.6615 | 0.5591 → 0.5591 | 0.0e+00 |
| SVM | 2 | OK | 6/6 | 0.5791 → 0.5791 | 0.5150 → 0.5150 | 0.0e+00 |

### Selection (validation macro-F1, SPECS S7)

| Stage | Model | Val macro-F1 | Test macro-F1 | Predict time here (s) | Size (MB) |
|---|---|---|---|---|---|
| 1 | Autoencoder (selected) | 0.8348 | 0.8677 | 4.78 | 0.79 |
| 1 | K-means | 0.7278 | 0.7684 | 0.17 | 0.20 |
| 2 | Decision Tree (selected) | 0.6743 | 0.5961 | 0.06 | 0.08 |
| 2 | MLP | 0.6615 | 0.5591 | 2.53 | 0.41 |
| 2 | Random Forest | 0.6589 | 0.5965 | 1.05 | 27.22 |
| 2 | KNN | 0.6004 | 0.5355 | 18.67 | 5.22 |
| 2 | SVM | 0.5791 | 0.5150 | 172.20 | 1.16 |

### Info only (your request; the selection stays per S7): each Stage 2 candidate behind the Autoencoder, own 5th-pct cutoff (test set)

| Stage 2 model | Cutoff | Backdoor detected | Backdoor → Unknown | Known attacks → Unknown |
|---|---|---|---|---|
| Random Forest | 0.361 | 95.7% | 44.6% | 5.6% |
| MLP | 0.385 | 95.7% | 18.0% | 5.5% |
| Decision Tree (selected) | 0.403 | 95.7% | 17.8% | 2.3% |
| SVM | 0.461 | 95.7% | 11.5% | 4.2% |
| KNN | 0.571 | 95.7% | 2.1% | 1.9% |

### End-to-end (results/eval/summary.csv)

| Metric | Value |
|---|---|
| test_rows | 82,332 |
| known_rows_accuracy | 76.8% |
| known_rows_macro_f1 | 0.490 |
| stage1_detection_rate | 83.7% |
| stage1_false_alarm_rate | 9.4% |
| known_attack_rows | 44,749 |
| known_attacks_unknown | 1,013 |
| known_attacks_unknown_rate | 2.3% |
| backdoor_rows | 583 |
| backdoor_detection_rate | 95.7% |
| backdoor_unknown_rate | 17.8% |

## Selection justification (accuracy, execution time, model complexity)

- **Stage 1: Autoencoder.**
  - Accuracy: higher val macro-F1 (0.835 vs 0.728); also higher on test (0.868 vs 0.768). Val detection rate 79.3 % vs 62.8 % at the same 5 % val false-alarm rate.
  - Execution time: 4.8 s vs 0.2 s to score all 82,332 test rows here. Both are fine for the app.
  - Model complexity: 0.79 MB (194→128→64→128→194 dense layers) vs 0.20 MB (10 centroids).
  - Not close (gap 0.107), so speed and size don't decide.
- **Stage 2: Decision Tree.**
  - Accuracy: highest val macro-F1 (0.674). MLP 0.661 and RF 0.659 are 0.013 and 0.015 behind, so not within the 0.01 "close" rule.
  - Execution time: 0.06 s for the 44,749 test attacks, the fastest of the five.
  - Model complexity: 0.08 MB, the smallest of the five (max_depth 15). It would also have won any tie-break.

## Decisions I made on my own

1. **Branch:** branched from `origin/main` at 2ab22ee, which includes Ehab's merged PR #1 and Abdelrahman M.'s uploads. I removed the branch's upstream (`origin/main`) so a plain `git push` can't hit `main`; it now tracks `origin/final-integration`. Local `main` is untouched, and it is behind `origin/main`.
2. **Local proposal file:** your local untracked `docs/proposal.pdf` blocked the checkout, because Ehab committed another export of the proposal under that name.
   - I renamed yours to `docs/proposal_local.pdf`.
   - I listed your local-only docs (`docs/SPECS.md`, `docs/guidelines.md`, `docs/labs/`, `docs/proposal_local.pdf`) in `.git/info/exclude`, so they can't be committed by accident.
   - The two PDFs differ only in template help text and member emails; the promises are the same.
3. **Install side effects:** installing TF from Ehab's `requirements-deep-learning.txt` also moved streamlit 1.67.0 → 1.68.0 and added seaborn 0.13.2, as his `requirements.txt` pins them.
4. **Requirements:** added `tensorflow==2.22.0` and `keras==3.16.0` to `requirements.txt`, so one `pip install -r requirements.txt` runs the app. Ehab's `requirements-deep-learning.txt` is left as is; it is now redundant but harmless.
5. **Safe loading:**
   - `.joblib` files go through a restricted unpickler: only scikit-learn classes, numpy arrays/dtypes/scalars/ufuncs, joblib's array wrapper, `builtins.slice`/`object` and `copyreg._reconstructor` are allowed.
   - `.keras` files load only if every layer is a built-in `keras.*` layer and none is a Lambda layer, and then with `safe_mode=True`.
   - Every file loaded under these rules.
6. **Stage 2 predictions** for every model are taken as the argmax of the probabilities, as in the app (SPECS requires this for SVM; for the others it gives the same scores as their `.predict()`).
7. **"Close" in S7** means within 0.01 val macro-F1. The tie-break would have been prediction time measured on this laptop, then file size; the owners' times come from different machines. It never applied.
8. **Match tolerance:** scores within 1e-4 (the notebooks print 4 decimals); thresholds within 0.01 % relative.
9. **Thresholds:** the installed Stage 1 threshold and Stage 2 cutoff were recomputed with the SPECS rules, not copied. The threshold came out bit-identical to Ehab's.
10. **Ehab's edits to our files:** his changes to `pipeline.py` (config checks), `evaluate.py` (`--output-dir`), `train_standin.py` (`--overwrite`) and `test_app.py` (patching) are kept. They don't conflict with SPECS. I replaced his README text, which still described the stand-in prototype.
11. **Ehab's docs:** I did **not** edit `docs/repository-guide.md`, `docs/member4.md` or `reference/README.md`. Their "active artifacts", "pending" and "six models" text is now out of date.
12. **Report section:** it re-uses the times re-measured on this laptop for prediction time. The app's comparison tab shows the owners' own measurements, from Colab vs local CPU.
13. **Screenshots** were taken with Playwright, installed in a throwaway venv in the session scratchpad (not in the project), driving the installed Edge. They show the app with `sample_demo.csv`.

## What failed or did not go to plan

- Nothing blocking. TF installed, and both Keras models load.
- One commit command failed on the first try (`git add` on an already-staged deletion) and was re-run. No effect on the history.
- Minor findings in teammates' work (reported, not fixed):
  - `notebooks/03_kmeans_detector.ipynb`: the first code cell (Drive mount) has no execution count, though all later cells have outputs.
  - Yaseen's comparison deliverables are missing everywhere.
  - Ehab: his three models are only in the repo, not in Drive. He trained locally on CPU, not in Colab (SPECS S1; the proposal says models are trained in Colab). The MLP uses sqrt-balanced class weights (not in SPECS). The AE got follow-up tuning after its first test scores were published (he states selection stayed on validation).

## Proposal checklist (SPECS)

| Promise | Owner | Status |
|---|---|---|
| EDA: class balance, feature distributions, correlations | Yaseen | ✅ `01_eda.ipynb`, 8 `figures/eda_*.png` |
| Top features (RF feature importance) | Karim | ✅ `figures/rf_feature_importance_top20.png`, in `03_kmeans_detector.ipynb` |
| EDA notebook with histograms, box plots, correlation heatmap (+ insights) | Yaseen | ✅ all three plots + 10 numbered insights |
| One preprocessing pipeline for training and the app (drop ID, one-hot, scale) | Karim | ✅ `models/preprocessor.joblib`: used by every model and the app, 194 features, SHA verified |
| Backdoor removed from training, kept as the "new" attack | everyone | ✅ split re-checked (147,555 / 26,040); no Stage 2 model has a Backdoor class; 583 Backdoor rows in test |
| 7 trained models (K-means, AE, MLP, SVM, KNN, DT, RF) | Karim, Ehab, Abdelrahman M. | ✅ all 7 present, safe-loaded, numbers reproduce |
| Accuracy, precision, recall, F1, confusion matrix, train/predict time, size per model | each owner | ✅ in each owner's results CSV + notebook (confusion matrices in 03, 04, 05, 07) |
| Comparison table + best model per stage | Yaseen (charts/table), Mohamed (selection) | ⚠️ selection ✅ (`results/eval/selection.csv`, report section); **Yaseen's `06_model_comparison.ipynb`, `comparison_*.png`, `report/comparison_table.csv` missing** |
| Best detector + best classifier combined; low confidence → "Unknown attack" | Mohamed | ✅ AE + DT installed via `config.json` |
| Backdoor detection measured | Mohamed | ✅ 95.7 % detected, 17.8 % Unknown (`results/eval/summary.csv`) |
| Streamlit app: upload CSV, result per record, summary chart, model comparison page | Mohamed | ✅ tests + screenshots; comparison shows all 7 models, no stand-in rows |
| Report + demo video | Ali | ❌ not in the repo yet (my section is ready: `report/mohamed_section.md`) |
| Tools: Colab, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, TF/Keras, Streamlit | everyone | ⚠️ all used; Ehab's models were trained locally, not in Colab |

## Needs your OK in the morning

1. **Review the draft PR.** When you're happy, mark it *Ready for review* and merge it (or ask Ehab). I did not merge.
2. **Ali's laptop needs Python 3.12 + TensorFlow** (`pip install -r requirements.txt` from the README) before he records the demo. The Stage 1 winner is a Keras autoencoder, so the app won't start without TF. Give him `report/mohamed_section.md` and the `figures/app_*.png` screenshots.
3. **Yaseen's comparison deliverables are missing.** These are `06_model_comparison.ipynb`, `figures/comparison_*.png` and `report/comparison_table.csv`. `results/` now holds exactly the 7 team rows, with no stand-in rows.
4. **Report, video and the Drive app zip are not done yet:**
   - Ali's report and video aren't in the repo.
   - The team plan says to upload the zipped final app to Drive. I changed nothing in Drive, so that's yours to do after the merge.
5. **Ehab's deviations** (local training, MLP class weights, AE follow-up tuning after published test scores). My report section mentions them in Limitations; delete that bullet if you'd rather handle it in the team.
6. **The public repo leaks private information:**
   - The Drive folder's *edit* link is in `reference/SPECS.md` and `docs/team-plan-updated.txt`.
   - `docs/proposal.pdf` contains teammates' emails.

   I changed neither (flag only). The pending fix: add each teammate as Editor on the Drive folder, *then* set General access to Restricted, and/or make the repo private.
7. **Optional cleanups:**
   - Ehab's out-of-date docs (decision 11).
   - The stray `config.json` in Drive `models/`.
   - Choose which prediction times Ali quotes (decision 12).
8. **Local machine:** your `docs/proposal.pdf` is now `docs/proposal_local.pdf`. The checkout is on `final-integration`. TF 2.22.0 is installed in `.venv`. The laptop was set to shut down 10 minutes after this file was pushed.
