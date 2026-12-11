# Member 4 report contribution: Autoencoder, MLP and SVM

## Method

All models used the shared UNSW-NB15 split and Karim's fitted preprocessor. Backdoor was removed before the stratified 15% validation split, leaving 147,555 training and 26,040 validation records. The 82,332-record official test set retained Backdoor. Preprocessing produced 194 features and was never refitted. Model weights were fitted on training only; validation controlled stopping/selection and the test set was measured after those decisions.

The Autoencoder learned Normal traffic only (47,600 records). Its Dense architecture was 194→64→16→64→194, with ReLU hidden activations, sigmoid reconstruction, Adam and mean squared error. Early stopping used Normal validation loss, patience 10 and min_delta=1e-5, restoring epoch 84 after 94 epochs. The anomaly score was per-record reconstruction MSE. Its threshold, 0.0003145711107927273, was the 95th percentile of Normal validation scores. Validation macro-F1 was 0.7983, with detection 73.71% and false alarms 5.00%.

The MLP used 99,955 training attacks from eight known types, excluding Normal and Backdoor. A training-fitted LabelEncoder defined the softmax class order. The architecture was 194→128→64→8, with ReLU hidden layers and softmax output, Adam and sparse categorical cross-entropy. Early stopping monitored val_macro_f1 and restored epoch 85 after 100 epochs. Its validation macro-F1 was 0.6233. Both Keras models used seed 42. AE used learning rate 0.0003, batch size 256 and at most 100 epochs. MLP used learning rate 0.001, batch size 512, at most 120 epochs and patience 15. Architecture, training subsets and preprocessing were unchanged. MLP fit timings include the per-epoch validation macro-F1 callback where used.

The RBF SVM sampled up to 3,000 training rows per class with seed 42, retaining smaller classes in full (17,774 training records). Validation and test subsets were not capped. C=1 and C=10 were compared using validation macro-F1; C=10 was retained at 0.5791. With probability=True, predictions used the class at the maximum predicted probability, matching the app's classifier contract. The selected candidate was saved directly without a train+validation refit.

## Test measurements

| Model | Stage | Test accuracy | Macro precision | Macro recall | Macro-F1 | Train s | Predict s | Size MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Autoencoder | 1 | 0.8406 | 0.8473 | 0.8484 | 0.8406 | 43.250 | 3.433 | 0.3406 |
| MLP | 2 | 0.7905 | 0.5938 | 0.5219 | 0.5069 | 65.341 | 1.829 | 0.4105 |
| SVM | 2 | 0.7686 | 0.5497 | 0.5655 | 0.5150 | 73.617 | 74.266 | 1.1551 |

The detector was evaluated as Normal versus Attack on the full test set. Each classifier was evaluated separately on 44,749 test records of the eight known attack types. Precision, recall and F1 are macro-averaged; the Keras times include their actual early-stopped fit, and SVM training time is the selected candidate's fit duration. Full candidate fitting times are retained in metadata. Timing and file size are measured values, not estimates.

AE test detection was 77.11%, while test false alarms were 7.42%, compared with 5% on validation. Aggregate classifier accuracy should be read alongside macro-F1 because of class imbalance. The MLP assigned 70.01% of Analysis records to Exploits. DoS recall was 21.13% for MLP and 68.55% for SVM. Analysis recall was 0.00% / 0.89% (MLP / SVM), and Worms recall was 9.09% / 15.91%. These measured per-class limitations should be retained in the final report rather than hidden by accuracy alone.

Standalone classifier metrics omit Stage 1 misses and Unknown rejection. These results therefore do not establish final two-stage or zero-day performance. Cross-team model selection and final end-to-end evaluation remain with the integration owner. Selection in each training experiment uses validation, not test scores.

## Follow-up training

| Model | Baseline validation F1 | Selected validation F1 | Baseline test F1 | Selected test F1 |
| --- | ---: | ---: | ---: | ---: |
| Autoencoder | 0.7827 | 0.7983 | 0.8194 | 0.8406 |
| MLP | 0.6055 | 0.6233 | 0.4945 | 0.5069 |
| SVM | 0.5791 | 0.5791 | 0.5150 | 0.5150 |

The original measured baseline is preserved in member4_baseline_results.csv and member4_baseline_metadata.json (original code/artifacts: commit 1549248). The fixed search tries two AE learning rates and three MLP learning-rate/batch-size configurations. MLP early stopping now monitors validation macro-F1, while AE still monitors Normal validation loss. Candidates and epochs are selected using validation only; the incumbent wins ties. SVM's prescribed C=1/10 experiment is retained. Trial records are in report/member4/training_experiments.csv and the model metadata.

Baseline test scores were already published before this follow-up. These are follow-up measurements, not a new untouched holdout evaluation. No follow-up test score is used to select a candidate.


## Reproducibility and figures

The recorded run used local CPU execution, not Colab: python 3.12.16, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, joblib 1.6.0, scipy 1.18.1, tensorflow 2.22.0, keras 3.16.0. Metadata records hardware, library versions, input/preprocessor hashes, class order, AE threshold, candidate validation scores and sample counts. The executed notebooks can also run with the shared Drive setup. Saved-model reloads were checked before evaluation.

- [Autoencoder loss](../figures/member4_autoencoder_loss.png) and [confusion matrix](../figures/member4_autoencoder_confusion_matrix.png).
- [MLP loss](../figures/member4_mlp_loss.png) and [confusion matrix](../figures/member4_mlp_confusion_matrix.png).
- [SVM confusion matrix](../figures/member4_svm_confusion_matrix.png).
- Full classification reports and numeric matrices are under `report/member4/`.

This section is the member's contribution for Ali to incorporate; it is not the final assembled report.
