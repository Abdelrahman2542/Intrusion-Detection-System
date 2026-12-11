# Member 4 handoff: Autoencoder, MLP and SVM

Generated from `results/abdelrahman_e_results.csv` and `models/abdelrahman_e_metadata.json`.
Training/evaluation ran locally on CPU (AMD64 Family 25 Model 68 Stepping 1, AuthenticAMD), not Colab.
Library versions: python 3.12.16, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.6.0, scipy 1.18.1, tensorflow 2.22.0, keras 3.16.0.

## Validation and settings

- Autoencoder: 194→128→64→128→194, ReLU hidden layers, sigmoid output, Adam/MSE; 47,600 Normal training rows. Ran 485 epochs and restored epoch 460 (training indices across the phases described below).
- AE threshold: **1.3870355562324811e-05**, the 95th percentile of validation Normal MSE.
- AE validation macro-F1: **0.83475798**; detection rate **0.79285714**; false alarm rate **0.05000000**.
- MLP: 194→128→64→8, ReLU/ReLU/softmax, Adam/sparse categorical cross-entropy; 99,955 known-attack training rows. Ran 73 epochs and restored epoch 58.
- MLP validation macro-F1: **0.66146771**.
- Selected AE learning rate: 0.0003; batch size: 256; stopping monitor: val_loss.
- Selected MLP learning rate: 0.001; batch size: 512; stopping monitor: val_macro_f1.
- Selected MLP training class weighting: sqrt_balanced. Validation/test metrics are unweighted; exact weights are in the model metadata.
- SVM: RBF, probability=True, random_state=42, selected **C=10** by validation macro-F1 **0.57909936**. Training cap: 3,000 per class (17,774 rows total). Candidate scores are in the metadata and notebook.
- MLP/SVM probability-column class order: `["Analysis", "DoS", "Exploits", "Fuzzers", "Generic", "Reconnaissance", "Shellcode", "Worms"]`.

## Measured test results

| Model | Stage | Test accuracy | Macro precision | Macro recall | Macro-F1 | Train s | Predict s | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoencoder | 1 | 0.8681 | 0.8678 | 0.8716 | 0.8677 | 219.248 | 2.383 | 0.7907 |
| MLP | 2 | 0.7867 | 0.5425 | 0.6228 | 0.5591 | 49.656 | 1.714 | 0.4105 |
| SVM | 2 | 0.7686 | 0.5497 | 0.5655 | 0.5150 | 73.617 | 74.266 | 1.1551 |

AE test attack detection rate: 0.83693638; false alarm rate: 0.09372973.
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
| Autoencoder | 0.7827 | 0.8348 | 0.8194 | 0.8677 |
| MLP | 0.6055 | 0.6615 | 0.4945 | 0.5591 |
| SVM | 0.5791 | 0.5791 | 0.5150 | 0.5150 |

The original measured baseline is preserved in member4_baseline_results.csv and member4_baseline_metadata.json (original code/artifacts: commit 1549248). The earlier bounded search compared two AE learning rates and three MLP learning-rate/batch-size configurations (commit d5bcbd4). MLP early stopping now monitors validation macro-F1, while AE still monitors Normal validation loss. Candidates and epochs are selected using validation only; the incumbent wins ties. SVM's prescribed C=1/10 experiment is retained. Trial records are in report/member4/training_experiments.csv and the model metadata.

Baseline test scores were already published before this follow-up. These are follow-up measurements, not a new untouched holdout evaluation. No follow-up test score is used to select a candidate.

## MLP training-only class weighting

Exactly two additional MLP candidates used square-root-balanced and balanced weights, computed only from the encoded training attack labels. The architecture, cross-entropy loss family, split and preprocessing stayed unchanged. Both used Adam learning rate 0.001, batch 512, seed 42 and at most 120 epochs, with unweighted validation macro-F1 early stopping.

| Candidate | Validation macro-F1 | Fit seconds | Selected |
| --- | ---: | ---: | --- |
| weighting_incumbent | 0.623262 | 65.341 | No |
| mlp_weight_sqrt_balanced | 0.661468 | 49.656 | Yes |
| mlp_weight_balanced | 0.574948 | 43.460 | No |

Replaced the incumbent. Validation macro-F1: 0.623262 → 0.661468. Test macro-F1 before weighting: 0.506866; current: 0.559101. The decision was made before evaluating a selected replacement on test. Ties retain the incumbent. The earlier test set had already been reported; this is a follow-up, not a new untouched holdout.

Exact weights and training environment are in the metadata, and the three-row comparison is in report/member4/mlp_class_weight_experiments.csv. Validation and test metrics are unweighted. During that earlier MLP-only run, AE and SVM were not retrained or replaced.

## Autoencoder-only tuning promotion

Only the completed local Autoencoder winner was promoted in this update. The current
square-root-weighted MLP, SVM, their measurements, Member 3's work and active app
configuration were preserved. None of the later exploratory MLP or classical-model
trials was adopted. Protected artifact hashes are recorded in the AE metadata.

The architecture changed from 194→64→16→64→194 to 194→128→64→128→194.
Ten architecture/learning-rate candidates and one continuation were compared with
the prior AE using validation binary macro-F1. Normal-only training, the shared
preprocessor/split, sigmoid output, MSE scoring and 95th-percentile threshold rule
stayed fixed. The wider model used an initial 300-epoch fit (restored epoch 297),
then a continuation with its seed reset to 42 and a 300-epoch allowance. The
continuation stopped after 185 epochs and restored its epoch 160: training index
460 across 485 executed epochs. Both phases used patience 25 and min_delta=1e-7
on Normal validation loss. This is a staged fit, not 485 uninterrupted epochs.

Validation macro-F1: **79.83% → 83.48%**.
Test accuracy: **84.06% → 86.81%**;
test macro-F1: **84.06% → 86.77%**.
Test attack detection: **77.11% → 83.69%**;
test Normal false alarms: **7.42% → 9.37%**.
The additional false alarms and remaining weak attack classes must be reported.
Per-class detection rates are in `report/member4/autoencoder_detection_by_class.csv`.

The selected two-phase fit took 219.248 seconds in total;
rejected-candidate search times remain separate in `autoencoder_tuning_experiments.csv`.
The exact promoted weights were loaded and re-evaluated without training during
promotion. Notebook defaults load/evaluate them; set `RETRAIN_AUTOENCODER=True`
only to reproduce the selected recipe, with validation-only replacement gating.
Use `--notebook autoencoder` for an AE-only notebook run preserving MLP outputs.

AE-only trial records and actual selected training history are in
`report/member4/autoencoder_tuning_experiments.csv` and `autoencoder_tuning_history.csv`.
Pre-promotion results/metadata are in `report/member4_pre_ae_tuning_*`; the previous
weights remain in commit `0c326c5`. Candidates were selected
before their follow-up test evaluation. Previously published test scores were
already known; this is not a new untouched holdout. The threshold is metadata for
Mohamed to integrate later; this update does not deploy the candidate.
