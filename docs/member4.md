# Member 4: Autoencoder, MLP and SVM

This branch implements Abdelrahman Ehab's three models from `reference/SPECS.md`.
The original specification and the other members' notebooks/models are preserved.
These are handoff candidates; the deployed app still uses its existing model aliases
and `config.json`. Final cross-team selection is the integration owner's task.

## Notebooks

| Notebook | Work |
| --- | --- |
| [05_deep_learning.ipynb](../notebooks/05_deep_learning.ipynb) | Normal-only Autoencoder and eight-class MLP, loss curves and test evaluation |
| [07_svm.ipynb](../notebooks/07_svm.ipynb) | C=1/10 RBF SVM selection on validation and selected-model test evaluation |

Both notebooks are self-contained. Run all cells in order. They load the same
preprocessor, remove Backdoor before the shared stratified split, and assert the
147,555 / 26,040 / 82,332 row counts and 194-feature width. No new preprocessing,
training+validation refit or test-based model selection is introduced.

SVM is included in member 4's agreed scope and follows the seventh-model entry in
the shared specification; the original six-model proposal is retained unchanged.

## Run in Colab

Open either notebook in Colab, ensure the shared Drive project folder is available,
and run all cells. The default `BASE` is `/content/drive/MyDrive/ML IDS Project`.
Change it if your shared folder has another location, or set `IDS_PROJECT_DIR` to a
checkout in the Colab session to bypass Drive mounting. Session-only files must be
downloaded or copied to shared Drive before the session ends.

The first cells print/check the shared sklearn, NumPy, pandas and joblib versions.
If they differ, coordinate with Mohamed instead of silently upgrading Colab. The
deep-learning notebook records its actual TensorFlow/Keras versions for integration.
A GPU is optional for Keras; sklearn SVM uses CPU.

## Run locally

Use Python 3.12 and the existing `.venv`. The separate optional requirements keep
TensorFlow out of the lightweight app's default installation.

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-notebooks.txt
.venv/Scripts/python.exe src/run_member4_notebooks.py
.venv/Scripts/python.exe src/write_member4_handoff.py
```

This runs both notebooks sequentially and saves executed outputs. To run just one:

```powershell
.venv/Scripts/python.exe src/run_member4_notebooks.py --notebook deep-learning
.venv/Scripts/python.exe src/run_member4_notebooks.py --notebook svm
```

Use `--base-dir PATH` for a separate project/artifact directory. Interactive local
Jupyter/VS Code users can select the same virtual environment and run the notebooks
from the repository or notebooks folder. `IDS_PROJECT_DIR` explicitly overrides
path discovery. Linux/macOS use `.venv/bin/python` in the same commands.

The delivered local run uses TensorFlow 2.22.0 and Keras 3.16.0 on CPU, not Colab.
Its metadata records runtime, device information, library versions and file hashes.
These measured timings describe this machine, not expected GPU/Colab performance.
Share the executed files with the team in Drive as required by the team workflow;
the runner does not upload files or send handoff messages.

## Outputs and reruns

- `models/stage1_ae.keras`, `models/stage2_mlp.keras`, `models/stage2_svm.joblib`
- `results/abdelrahman_e_results.csv`: exactly Autoencoder, MLP and SVM rows once both notebooks finish
- `models/abdelrahman_e_metadata.json`: per-model settings, thresholds/class orders, validation selection, versions, hashes, sample counts and measured results
- `figures/member4_*.png`: loss curves and test confusion matrices
- `report/member4/`: test classification reports and numeric confusion matrices
- `report/member4_handoff.md` and `report/member4_section.md`: the member's handoff and report contribution

Each notebook updates only its own CSV rows and model metadata while preserving
the other notebook's measurements. Run them sequentially when writing to the same
directory. A rerun replaces that notebook's own models and measured results; it
never replaces `preprocessor.joblib`, the active stage aliases or `config.json`.
After a rerun, run `src/write_member4_handoff.py` to regenerate the handoff/report contribution from the new measured
results before sharing them, because those text files describe the recorded run.

The Autoencoder threshold is the 95th percentile of validation Normal MSE. MLP
class names are in the LabelEncoder's probability-column order. SVM predictions
use `classes_[predict_proba(X).argmax(axis=1)]` for validation, test and handoff.
The SVM training cap does not affect validation or test. Classifier metrics are
on known attacks only, not end-to-end metrics including Stage 1 and Unknown rejection.

## Verify delivered artifacts

```powershell
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe tests/test_member4_models.py
.venv/Scripts/python.exe tests/test_pipeline.py
.venv/Scripts/python.exe tests/test_app.py
```

The member 4 checks reload the saved models, verify metadata/schema/training caps,
recompute all published test metrics, and exercise both classifier formats through
the existing pipeline in memory. They do not change deployment files or retrain.

## Earlier bounded neural-network training

The original delivered run remains recorded in `report/member4_baseline_results.csv`
and `report/member4_baseline_metadata.json`, with original code and weights in commit
`1549248`. The extended notebook compares the current incumbent against a small,
predeclared search:

These are historical settings; the current Autoencoder promotion is described below.

| Model | Additional configurations | Best epoch / candidate selection |
| --- | --- | --- |
| Autoencoder | Adam learning rates 0.0003 and 0.003; batch 256, at most 100 epochs | Epoch by Normal validation loss; candidate by validation binary macro-F1 |
| MLP | Learning rate / batch: 0.001/256, 0.0003/256, 0.001/512; at most 120 epochs | Epoch and candidate by validation eight-class macro-F1 |

MLP uses a small callback to calculate full validation macro-F1 each epoch, with
patience 15 and best weights restored. AE keeps its original Normal-only validation
loss stopping rule and 95th-percentile threshold. No architecture, class weighting,
data split or preprocessing changes are made. SVM retains the already completed
C=1/10 search.

An incumbent is retained if no new candidate improves validation macro-F1; ties
also retain it. If retained, its original fit duration and training environment
are preserved. Fit times for new MLP runs include the extra per-epoch validation
callback. Trial settings, measured fit durations, validation scores and selected
flags are in `report/member4/training_experiments.csv`; no trial test scores are
calculated during selection. When rerunning, the current delivered model becomes
the incumbent; the original baseline snapshot remains unchanged. This earlier
learning-rate/batch-size search is retained in commit `d5bcbd4`. The latest MLP
section now runs the separate weighting comparison below rather than repeating
the three earlier MLP configurations.

Only the selected candidate is evaluated on test after the search. The baseline
test results had already been reported before this follow-up, so these are
follow-up measurements rather than a new untouched holdout evaluation. The fixed
search is not extended in response to its test results.

## Two MLP class-weighting experiments

Run only the requested weighting comparison, keeping AE and SVM untouched:

```powershell
.venv/Scripts/python.exe src/run_member4_notebooks.py --notebook mlp-weighting
.venv/Scripts/python.exe src/write_member4_handoff.py
```

The focused runner executes tagged environment/data/helper/MLP cells in the same
`05_deep_learning.ipynb` and retains the previously executed AE cells. The notebook
metadata records this focused execution. A normal Run All also executes the AE
section; use the focused command when only retraining MLP. Colab users can run
the shared setup/helper sections and then the MLP section.

The comparison requires the committed incumbent `stage2_mlp.keras` and its metadata.
It verifies the preprocessor hash and class order and recomputes the incumbent's
validation macro-F1 before fitting exactly two candidates:

- Balanced weights: `n_training_attacks / (8 * n_training_class)`.
- Square-root-balanced weights: the square root of those balanced weights.

Weights are computed only from training attack labels and passed to Keras through
`class_weight` in `.fit()`. No rows are added/removed, and validation/test scores
remain unweighted. Architecture 194→128→64→8, sparse categorical cross-entropy,
Adam learning rate 0.001, batch 512 and seed 42 are unchanged. Both trials use
at most 120 epochs and validation macro-F1 early stopping with patience 15.

Only a strict validation macro-F1 improvement replaces the incumbent. If neither
improves it, the model file, test figures and existing result row are not rewritten
or re-evaluated. The three-row comparison (incumbent plus two trials) is stored in
`report/member4/mlp_class_weight_experiments.csv`; older search records remain in
`training_experiments.csv`. Pre-weighting results/metadata are preserved under
`report/member4_pre_weighting_*`, with the original artifact in commit `d5bcbd4`.
Those pre-weighting snapshots are refreshed before each focused weighting run;
earlier snapshots remain in Git history. The initial weighting run's incumbent
was the unweighted model from `d5bcbd4`.

The selected weighting and exact per-class weights are in model metadata. The
weighted model uses the same ordinary `.keras` inference API; no custom loss or
callback is needed to load it. Loss plots label weighted training loss separately
from unweighted validation loss. This is a follow-up to already published test
results; only validation is used for promotion and test is measured afterward.

## Current Autoencoder-only tuning promotion

The delivered Autoencoder is now **194→128→64→128→194**, with ReLU hidden layers,
sigmoid output, Adam learning rate 0.0003, batch 256 and Normal-only MSE training.
The exact completed local tuning winner was promoted; the current MLP, SVM,
their files/results, Member 3's work and the active app configuration are unchanged.
The later exploratory MLP and classical-model candidates remain local experiments.

Ten AE architecture/learning-rate candidates plus one continuation were compared
against the previous delivered AE using validation binary macro-F1. The selected
recipe ran an initial 300 epochs (restored epoch 297), then reset seed 42 and
continued for up to 300 more. Continuation stopped after 185 epochs and restored
its epoch 160: overall training index 460 across 485 executed epochs. Both phases
used Normal validation loss, patience 25 and min_delta=1e-7. The 95th-percentile
Normal validation threshold rule and shared preprocessing/split remain unchanged.

Validation macro-F1 improved **79.83% → 83.48%**. Test accuracy is **86.81%** and
test macro-F1 **86.77%**. Attack detection improved **77.11% → 83.69%**, with false
alarms increasing **7.42% → 9.37%**. Per-class limitations are recorded in
`report/member4/autoencoder_detection_by_class.csv`; overall scores do not imply
uniform detection across attack types or final end-to-end accuracy.

By default, the AE notebook section loads/evaluates the committed winner without
training. Its loss plot uses the actual selected fit history, with the continuation
and selected checkpoint marked. Run only that section while preserving all MLP
cells and files:

```powershell
.venv/Scripts/python.exe src/run_member4_notebooks.py --notebook autoencoder
.venv/Scripts/python.exe src/write_member4_handoff.py
```

Set `RETRAIN_AUTOENCODER=True` in the AE cell only to reproduce the selected
two-phase recipe. A reproduction is evaluated against the incumbent on validation
and replaces it only on a strict macro-F1 improvement. Run All also executes the
existing MLP comparison; use the focused command to preserve the current MLP.

AE-only trial records and history are committed in
`report/member4/autoencoder_tuning_experiments.csv` and
`report/member4/autoencoder_tuning_history.csv`. Pre-promotion results/metadata
are preserved in `report/member4_pre_ae_tuning_*`; previous weights are in commit
`0c326c5`. The completed AE search was selected before follow-up test evaluation;
earlier test scores were already published, so this is not a fresh untouched
holdout. The metadata records both selected fit phases, actual total fit time,
artifact hashes and the historical local CPU environment.

Integration remains with Mohamed: `stage1_ae.keras` is a named candidate and its
threshold is in the AE metadata. This update does not activate it in the app.
