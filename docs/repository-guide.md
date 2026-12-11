# Repository and team handoff guide

## Existing notebooks

The original three EDA, preprocessing and K-means notebooks are preserved, including recorded outputs. Member 4's new Autoencoder/MLP/SVM notebooks are documented separately in [member4.md](member4.md).

They are designed for Google Colab. Mount Drive as their first cell shows and ensure the shared folder or shortcut is named `ML IDS Project` under My Drive. If your copy is elsewhere, change only your notebook's `BASE` value to that folder. It must contain `data/`, `models/`, `figures/` and the other shared folders. The path is configuration, not a model parameter. Local dependencies do not make `google.colab` available locally.

Follow the shared split in [SPECS.md](../reference/SPECS.md), load Karim's preprocessor for subsequent tasks, and keep the official test set untouched. Maintenance has not selected a different preprocessing variant based on the log1p experiment.

## Active artifacts

| File | Current meaning |
| --- | --- |
| `models/preprocessor.joblib` | Karim's shared fitted preprocessor |
| `models/stage1_kmeans.joblib` | Completed ten-cluster team detector |
| `models/stage1.joblib` | Active detector; currently byte-identical to `stage1_kmeans.joblib` |
| `models/stage2.joblib` | Temporary RF classifier, not the final team RF submission |
| `models/config.json` | Active stage types, thresholds and probability-column class order; `standin` remains true |
| `results/karim_results.csv` | Team K-means measurements from its notebook |
| `results/standin.csv` | Historical prototype measurements; the five-cluster K-means row does not describe the active detector |
| `results/eval/` | Existing provisional two-stage confusion matrix, not final model selection |

Active model aliases are required by `src/pipeline.py`; duplication is intentional. Preserve named handoff models. The loader checks feature widths and sklearn class order to catch incompatible handoffs.

`reference/` code files are original snapshots. Run maintained versions in `src/`. `reference/CLAUDE.md` is historical development context, not the setup guide. Preserve `reference/SPECS.md`; the updated plan supersedes old dates. The root README records the expanded scope: member 4 also implements SVM, as assigned in the shared specification.

## Handing off completed work

1. Use exact filenames and results columns in the shared specification.
2. Include the executed notebook, assigned saved models, measured results CSV and figures.
3. Record library versions, selected settings, validation scores and class order or detector threshold as applicable.
4. Keep Stage 2 training results separate from the feature-importance RF and prototype RF.
5. Review `git diff` before committing; preserve other members' notebooks and measurements.
6. When the integration owner eventually changes active models, rerun checks and evaluation. Remove the stand-in flag only after the temporary classifier is replaced.

Member 4 supplies its own trained candidates and report contribution on this branch. The final cross-team comparison, report assembly and deployment selection remain with their assigned owners.

## Environment and scripts

Use Python 3.12 in `.venv`, with pinned requirements. Local credentials and `.streamlit/secrets.toml` are ignored by Git. Load only trusted team model files because joblib uses Python serialization.

Scripts resolve artifact paths relative to the repository instead of the shell's working directory. Evaluation supports a separate output directory. Prototype regeneration requires explicit `--overwrite`; it is not a setup step.

AppTest checks the interface using the committed sample. Pipeline tests verify label-independent predictions, column reordering, missing/empty/nonfinite input, unseen categorical values and invalid configuration. They do not fit models.
