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
