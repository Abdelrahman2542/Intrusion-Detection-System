# Member 4 report contribution: Autoencoder, MLP and SVM

## Method

All models used the shared UNSW-NB15 split and Karim's fitted preprocessor. Backdoor was removed before the stratified 15% validation split, leaving 147,555 training and 26,040 validation records. The 82,332-record official test set retained Backdoor. Preprocessing produced 194 features and was never refitted. Model weights were fitted on training only; validation controlled stopping/selection and the test set was measured after those decisions.

The Autoencoder learned Normal traffic only (47,600 records). Its Dense architecture was 194→128→64→128→194, with ReLU hidden activations, sigmoid reconstruction, Adam and mean squared error. Early stopping used Normal validation loss, patience 25 and min_delta=1e-07, restoring training-index checkpoint 460 after 485 executed epochs. The two training phases are documented below. The anomaly score was per-record reconstruction MSE. Its threshold, 1.3870355562324811e-05, was the 95th percentile of Normal validation scores. Validation macro-F1 was 0.8348, with detection 79.29% and false alarms 5.00%.

The MLP used 99,955 training attacks from eight known types, excluding Normal and Backdoor. A training-fitted LabelEncoder defined the softmax class order. The architecture was 194→128→64→8, with ReLU hidden layers and softmax output, Adam and sparse categorical cross-entropy. Early stopping monitored val_macro_f1 and restored epoch 58 after 73 epochs. Its validation macro-F1 was 0.6615. Both Keras models used seed 42. AE used learning rate 0.0003, batch size 256 and at most 600 epochs across its phases. MLP used learning rate 0.001, batch size 512, at most 120 epochs and patience 15. Its selected training class-weighting mode was sqrt_balanced; weights were derived from training only, with unweighted validation/test metrics. The MLP architecture, training subsets and preprocessing were unchanged. MLP fit timings include the per-epoch validation macro-F1 callback where used. For weighted runs, training loss is weighted and validation loss is unweighted, as labeled in the loss plot.

The RBF SVM sampled up to 3,000 training rows per class with seed 42, retaining smaller classes in full (17,774 training records). Validation and test subsets were not capped. C=1 and C=10 were compared using validation macro-F1; C=10 was retained at 0.5791. With probability=True, predictions used the class at the maximum predicted probability, matching the app's classifier contract. The selected candidate was saved directly without a train+validation refit.

## Test measurements

| Model | Stage | Test accuracy | Macro precision | Macro recall | Macro-F1 | Train s | Predict s | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoencoder | 1 | 0.8681 | 0.8678 | 0.8716 | 0.8677 | 219.248 | 2.383 | 0.7907 |
| MLP | 2 | 0.7867 | 0.5425 | 0.6228 | 0.5591 | 49.656 | 1.714 | 0.4105 |
| SVM | 2 | 0.7686 | 0.5497 | 0.5655 | 0.5150 | 73.617 | 74.266 | 1.1551 |

The detector was evaluated as Normal versus Attack on the full test set. Each classifier was evaluated separately on 44,749 test records of the eight known attack types. Precision, recall and F1 are macro-averaged; the Keras times include their actual early-stopped fit, and SVM training time is the selected candidate's fit duration. Full candidate fitting times are retained in metadata. Timing and file size are measured values, not estimates.

AE test detection was 83.69%, while test false alarms were 9.37%, compared with 5% on validation. Aggregate classifier accuracy should be read alongside macro-F1 because of class imbalance. The MLP assigned 20.24% of Analysis records to Exploits. DoS recall was 59.82% for MLP and 68.55% for SVM. Analysis recall was 0.00% / 0.89% (MLP / SVM), and Worms recall was 50.00% / 15.91%. These measured per-class limitations should be retained in the final report rather than hidden by accuracy alone.

Standalone classifier metrics omit Stage 1 misses and Unknown rejection. These results therefore do not establish final two-stage or zero-day performance. Cross-team model selection and final end-to-end evaluation remain with the integration owner. Selection in each training experiment uses validation, not test scores.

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


## Reproducibility and figures

The recorded run used local CPU execution, not Colab: python 3.12.16, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.6.0, scipy 1.18.1, tensorflow 2.22.0, keras 3.16.0. Metadata records hardware, library versions, input/preprocessor hashes, class order, AE threshold, candidate validation scores and sample counts. The executed notebooks can also run with the shared Drive setup. Saved-model reloads were checked before evaluation.

- [Autoencoder loss](../figures/member4_autoencoder_loss.png) and [confusion matrix](../figures/member4_autoencoder_confusion_matrix.png).
- [MLP loss](../figures/member4_mlp_loss.png) and [confusion matrix](../figures/member4_mlp_confusion_matrix.png).
- [SVM confusion matrix](../figures/member4_svm_confusion_matrix.png).
- Full classification reports and numeric matrices are under `report/member4/`.

This section is the member's contribution for Ali to incorporate; it is not the final assembled report.
