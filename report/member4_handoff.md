# Member 4 handoff: Autoencoder, MLP and SVM

Generated from `results/abdelrahman_e_results.csv` and `models/abdelrahman_e_metadata.json`.
Training/evaluation ran locally on CPU (AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD), not Colab.
Library versions: python 3.12.16, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.6.0, scipy 1.18.1, tensorflow 2.22.0, keras 3.16.0.

## Validation and settings

- Autoencoder: 194→64→16→64→194, ReLU hidden layers, sigmoid output, Adam/MSE; 47,600 Normal training rows. Ran 84 epochs and restored epoch 74.
- AE threshold: **0.00032982784887744895**, the 95th percentile of validation Normal MSE.
- AE validation macro-F1: **0.78270271**; detection rate **0.71303855**; false alarm rate **0.05000000**.
- MLP: 194→128→64→8, ReLU/ReLU/softmax, Adam/sparse categorical cross-entropy; 99,955 known-attack training rows. Ran 87 epochs and restored epoch 77.
- MLP validation macro-F1: **0.60551076**.
- SVM: RBF, probability=True, random_state=42, selected **C=10** by validation macro-F1 **0.57909936**. Training cap: 3,000 per class (17,774 rows total). Candidate scores are in the metadata and notebook.
- MLP/SVM probability-column class order: `["Analysis", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]`.

## Measured test results

| Model | Stage | Test accuracy | Macro precision | Macro recall | Macro-F1 | Train s | Predict s | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoencoder | 1 | 0.8194 | 0.8248 | 0.8264 | 0.8194 | 38.302 | 3.276 | 0.3406 |
| MLP | 2 | 0.7993 | 0.6338 | 0.5219 | 0.4945 | 82.388 | 1.817 | 0.4105 |
| SVM | 2 | 0.7686 | 0.5497 | 0.5655 | 0.5150 | 73.617 | 74.266 | 1.1551 |

AE test attack detection rate: 0.75712521; false alarm rate: 0.10427027.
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
