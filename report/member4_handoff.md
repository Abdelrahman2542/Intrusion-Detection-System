# Member 4 handoff: Autoencoder, MLP and SVM

Generated from `results/abdelrahman_e_results.csv` and `models/abdelrahman_e_metadata.json`.
Training/evaluation ran locally on CPU (AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD), not Colab.
Library versions: python 3.12.16, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.6.0, scipy 1.18.1, tensorflow 2.22.0, keras 3.16.0.

## Validation and settings

- Autoencoder: 194→64→16→64→194, ReLU hidden layers, sigmoid output, Adam/MSE; 47,600 Normal training rows. Ran 94 epochs and restored epoch 84.
- AE threshold: **0.0003145711107927273**, the 95th percentile of validation Normal MSE.
- AE validation macro-F1: **0.79825676**; detection rate **0.73707483**; false alarm rate **0.05000000**.
- MLP: 194→128→64→8, ReLU/ReLU/softmax, Adam/sparse categorical cross-entropy; 99,955 known-attack training rows. Ran 100 epochs and restored epoch 85.
- MLP validation macro-F1: **0.62326183**.
- Selected AE learning rate: 0.0003; batch size: 256; stopping monitor: val_loss.
- Selected MLP learning rate: 0.001; batch size: 512; stopping monitor: val_macro_f1.
- SVM: RBF, probability=True, random_state=42, selected **C=10** by validation macro-F1 **0.57909936**. Training cap: 3,000 per class (17,774 rows total). Candidate scores are in the metadata and notebook.
- MLP/SVM probability-column class order: `["Analysis", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]`.

## Measured test results

| Model | Stage | Test accuracy | Macro precision | Macro recall | Macro-F1 | Train s | Predict s | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoencoder | 1 | 0.8406 | 0.8473 | 0.8484 | 0.8406 | 43.250 | 3.433 | 0.3406 |
| MLP | 2 | 0.7905 | 0.5938 | 0.5219 | 0.5069 | 65.341 | 1.829 | 0.4105 |
| SVM | 2 | 0.7686 | 0.5497 | 0.5655 | 0.5150 | 73.617 | 74.266 | 1.1551 |

AE test attack detection rate: 0.77111092; false alarm rate: 0.07421622.
AE metrics use all 82,332 test records. MLP/SVM metrics use all 44,749 known-attack test records.
The stages solve different tasks; do not rank all three by one combined accuracy column.
Times are actual local wall-clock measurements and size is bytes / 1024².

## Files for the shared Drive

- `notebooks/05_deep_learning.ipynb` and `notebooks/07_svm.ipynb`, with executed outputs.
- `models/stage1_ae.keras`, `models/stage2_mlp.keras`, `models/stage2_svm.joblib`.
- `models/abdelrahman_e_metadata.json` and `results/abdelrahman_e_results.csv`.
- `figures/member4_*.png`, evaluation reports under `report/member4/`, and the member 4 report contribution.

The shared preprocessor SHA-256 is `748f5f037741a74f7e267301d43318f40e7cd6ee4274c34e49f3d36e0bba82c6`. No shared preprocessing was fitted or changed.
Load `.keras` files with the recorded TensorFlow/Keras versions; sklearn uses the shared pinned versions.
Use `src/write_member4_handoff.py` to regenerate this text after retraining.

These are named candidate artifacts, not an app deployment. Mohamed still selects the final detector/classifier,
derives the Stage 2 confidence cutoff from validation, and updates the active aliases/config.
No group message or Drive upload was sent automatically.

## Follow-up training

| Model | Baseline validation F1 | Selected validation F1 | Baseline test F1 | Selected test F1 |
| --- | ---: | ---: | ---: | ---: |
| Autoencoder | 0.7827 | 0.7983 | 0.8194 | 0.8406 |
| MLP | 0.6055 | 0.6233 | 0.4945 | 0.5069 |
| SVM | 0.5791 | 0.5791 | 0.5150 | 0.5150 |

The original measured baseline is preserved in member4_baseline_results.csv and member4_baseline_metadata.json (original code/artifacts: commit 1549248). The fixed search tries two AE learning rates and three MLP learning-rate/batch-size configurations. MLP early stopping now monitors validation macro-F1, while AE still monitors Normal validation loss. Candidates and epochs are selected using validation only; the incumbent wins ties. SVM's prescribed C=1/10 experiment is retained. Trial records are in report/member4/training_experiments.csv and the model metadata.

Baseline test scores were already published before this follow-up. These are follow-up measurements, not a new untouched holdout evaluation. No follow-up test score is used to select a candidate.
