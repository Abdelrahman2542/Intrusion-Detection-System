"""Write member 4's handoff and report contribution from actual recorded results."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parents[1])
    base = parser.parse_args().base_dir.resolve()
    models = json.loads((base / "models/abdelrahman_e_metadata.json").read_text())["models"]
    results = pd.read_csv(base / "results/abdelrahman_e_results.csv").set_index("model")
    assert results.index.is_unique and set(results.index) == set(models) == {"Autoencoder", "MLP", "SVM"}
    ae, mlp, svm = (models[name] for name in ["Autoencoder", "MLP", "SVM"])
    ae_architecture = "→".join(str(width) for width in ae["architecture"])
    for name, details in models.items():
        for metric in ["accuracy", "precision", "recall", "f1", "train_time_s", "predict_time_s", "size_mb"]:
            assert abs(float(results.loc[name, metric]) - details["test_metrics"][metric]) < 1e-10

    table = ["| Model | Stage | Test accuracy | Macro precision | Macro recall | Macro-F1 | Train s | Predict s | Size MB |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in ["Autoencoder", "MLP", "SVM"]:
        row = results.loc[name]
        table.append(f"| {name} | {int(row.stage)} | {row.accuracy:.4f} | {row.precision:.4f} | "
                     f"{row.recall:.4f} | {row.f1:.4f} | {row.train_time_s:.3f} | {row.predict_time_s:.3f} | {row.size_mb:.4f} |")
    table = "\n".join(table)
    version_text = ", ".join(f"{k} {v}" for k, v in ae["environment"]["versions"].items())
    class_order = json.dumps(mlp["class_names"])
    assert mlp["class_names"] == svm["class_names"]
    mlp_matrix = pd.read_csv(base / "report/member4/member4_mlp_confusion_matrix.csv", index_col=0)
    svm_matrix = pd.read_csv(base / "report/member4/member4_svm_confusion_matrix.csv", index_col=0)
    analysis_to_exploits = mlp_matrix.loc["Analysis", "Exploits"] / mlp_matrix.loc["Analysis"].sum()
    dos_mlp = mlp_matrix.loc["DoS", "DoS"] / mlp_matrix.loc["DoS"].sum()
    dos_svm = svm_matrix.loc["DoS", "DoS"] / svm_matrix.loc["DoS"].sum()
    analysis_mlp = mlp_matrix.loc["Analysis", "Analysis"] / mlp_matrix.loc["Analysis"].sum()
    analysis_svm = svm_matrix.loc["Analysis", "Analysis"] / svm_matrix.loc["Analysis"].sum()
    worms_mlp = mlp_matrix.loc["Worms", "Worms"] / mlp_matrix.loc["Worms"].sum()
    worms_svm = svm_matrix.loc["Worms", "Worms"] / svm_matrix.loc["Worms"].sum()
    followup = ""
    baseline_path = base / "report/member4_baseline_results.csv"
    baseline_metadata_path = base / "report/member4_baseline_metadata.json"
    if baseline_path.exists() and baseline_metadata_path.exists():
        baseline = pd.read_csv(baseline_path).set_index("model")
        baseline_models = json.loads(baseline_metadata_path.read_text())["models"]
        comparison = ["| Model | Baseline validation F1 | Selected validation F1 | Baseline test F1 | Selected test F1 |",
                      "| --- | ---: | ---: | ---: | ---: |"]
        for name in ["Autoencoder", "MLP", "SVM"]:
            comparison.append(f"| {name} | {baseline_models[name]['validation_macro_f1']:.4f} | "
                              f"{models[name]['validation_macro_f1']:.4f} | {baseline.loc[name, 'f1']:.4f} | "
                              f"{results.loc[name, 'f1']:.4f} |")
        followup = "\n## Follow-up training\n\n" + "\n".join(comparison) + "\n\n"
        followup += ("The original measured baseline is preserved in member4_baseline_results.csv and "
                     "member4_baseline_metadata.json (original code/artifacts: commit 1549248). "
                     "The earlier bounded search compared two AE learning rates and three MLP learning-rate/batch-size configurations (commit d5bcbd4). "
                     "MLP early stopping now monitors validation macro-F1, while AE still monitors Normal validation loss. "
                     "Candidates and epochs are selected using validation only; the incumbent wins ties. "
                     "SVM's prescribed C=1/10 experiment is retained. Trial records are in "
                     "report/member4/training_experiments.csv and the model metadata.\n\n"
                     "Baseline test scores were already published before this follow-up. "
                     "These are follow-up measurements, not a new untouched holdout evaluation. "
                     "No follow-up test score is used to select a candidate.\n")
    weighting = mlp.get("weighting_experiment")
    if weighting:
        before = pd.read_csv(base / "report/member4_pre_weighting_results.csv").set_index("model")
        followup += "\n## MLP training-only class weighting\n\n"
        followup += ("Exactly two additional MLP candidates used square-root-balanced and balanced weights, "
                     "computed only from the encoded training attack labels. The architecture, cross-entropy "
                     "loss family, split and preprocessing stayed unchanged. Both used Adam learning rate 0.001, "
                     "batch 512, seed 42 and at most 120 epochs, with unweighted validation macro-F1 early stopping.\n\n")
        followup += "| Candidate | Validation macro-F1 | Fit seconds | Selected |\n| --- | ---: | ---: | --- |\n"
        for candidate in weighting["candidates"]:
            selected = candidate["trial"] == weighting["selected_trial"]
            followup += (f"| {candidate['trial']} | {candidate['validation_macro_f1']:.6f} | "
                         f"{candidate['train_time_s']:.3f} | {'Yes' if selected else 'No'} |\n")
        decision = "Replaced the incumbent" if weighting["replacement_performed"] else "Retained the incumbent without rewriting its model or measured test-result row"
        followup += (f"\n{decision}. Validation macro-F1: {weighting['baseline_validation_macro_f1']:.6f} → "
                     f"{weighting['selected_validation_macro_f1']:.6f}. "
                     f"Test macro-F1 before weighting: {before.loc['MLP', 'f1']:.6f}; current: {results.loc['MLP', 'f1']:.6f}. "
                     "The decision was made before evaluating a selected replacement on test. Ties retain the incumbent. "
                     "The earlier test set had already been reported; this is a follow-up, not a new untouched holdout.\n\n"
                     "Exact weights and training environment are in the metadata, and the three-row comparison is in "
                     "report/member4/mlp_class_weight_experiments.csv. Validation and test metrics are unweighted. "
                     "During that earlier MLP-only run, AE and SVM were not retrained or replaced.\n")

    tuning = ae.get("tuning_experiment")
    if tuning:
        prior = json.loads((base / "report/member4_pre_ae_tuning_metadata.json").read_text())["models"]["Autoencoder"]
        followup += f"""
## Autoencoder-only tuning promotion

Only the completed local Autoencoder winner was promoted in this update. The current
square-root-weighted MLP, SVM, their measurements, Member 3's work and active app
configuration were preserved. None of the later exploratory MLP or classical-model
trials was adopted. Protected artifact hashes are recorded in the AE metadata.

The architecture changed from 194→64→16→64→194 to {ae_architecture}.
Ten architecture/learning-rate candidates and one continuation were compared with
the prior AE using validation binary macro-F1. Normal-only training, the shared
preprocessor/split, sigmoid output, MSE scoring and 95th-percentile threshold rule
stayed fixed. The wider model used an initial 300-epoch fit (restored epoch 297),
then a continuation with its seed reset to 42 and a 300-epoch allowance. The
continuation stopped after 185 epochs and restored its epoch 160: training index
460 across 485 executed epochs. Both phases used patience 25 and min_delta=1e-7
on Normal validation loss. This is a staged fit, not 485 uninterrupted epochs.

Validation macro-F1: **{prior['validation_macro_f1']:.2%} → {ae['validation_macro_f1']:.2%}**.
Test accuracy: **{prior['test_metrics']['accuracy']:.2%} → {ae['test_metrics']['accuracy']:.2%}**;
test macro-F1: **{prior['test_metrics']['f1']:.2%} → {ae['test_metrics']['f1']:.2%}**.
Test attack detection: **{prior['test_detection_rate']:.2%} → {ae['test_detection_rate']:.2%}**;
test Normal false alarms: **{prior['test_false_alarm_rate']:.2%} → {ae['test_false_alarm_rate']:.2%}**.
The additional false alarms and remaining weak attack classes must be reported.
Per-class detection rates are in `report/member4/autoencoder_detection_by_class.csv`.

The selected two-phase fit took {ae['test_metrics']['train_time_s']:.3f} seconds in total;
rejected-candidate search times remain separate in `autoencoder_tuning_experiments.csv`.
The exact promoted weights were loaded and re-evaluated without training during
promotion. Notebook defaults load/evaluate them; set `RETRAIN_AUTOENCODER=True`
only to reproduce the selected recipe, with validation-only replacement gating.
Use `--notebook autoencoder` for an AE-only notebook run preserving MLP outputs.

AE-only trial records and actual selected training history are in
`report/member4/autoencoder_tuning_experiments.csv` and `autoencoder_tuning_history.csv`.
Pre-promotion results/metadata are in `report/member4_pre_ae_tuning_*`; the previous
weights remain in commit `{tuning['baseline_commit']}`. Candidates were selected
before their follow-up test evaluation. Previously published test scores were
already known; this is not a new untouched holdout. The threshold is metadata for
Mohamed to integrate later; this update does not deploy the candidate.
"""

    handoff = f"""# Member 4 handoff: Autoencoder, MLP and SVM

Generated from `results/abdelrahman_e_results.csv` and `models/abdelrahman_e_metadata.json`.
Training/evaluation ran locally on CPU ({ae['environment']['cpu']}), not Colab.
Library versions: {version_text}.

## Validation and settings

- Autoencoder: {ae_architecture}, ReLU hidden layers, sigmoid output, Adam/MSE; {ae['training_rows']:,} Normal training rows. Ran {ae['epochs_run']} epochs and restored epoch {ae['best_epoch']} (training indices across the phases described below).
- AE threshold: **{ae['threshold']!r}**, the 95th percentile of validation Normal MSE.
- AE validation macro-F1: **{ae['validation_macro_f1']:.8f}**; detection rate **{ae['validation_detection_rate']:.8f}**; false alarm rate **{ae['validation_false_alarm_rate']:.8f}**.
- MLP: 194→128→64→8, ReLU/ReLU/softmax, Adam/sparse categorical cross-entropy; {mlp['training_rows']:,} known-attack training rows. Ran {mlp['epochs_run']} epochs and restored epoch {mlp['best_epoch']}.
- MLP validation macro-F1: **{mlp['validation_macro_f1']:.8f}**.
- Selected AE learning rate: {ae.get('learning_rate', 0.001):g}; batch size: {ae['batch_size']}; stopping monitor: {ae.get('early_stopping_monitor', 'val_loss')}.
- Selected MLP learning rate: {mlp.get('learning_rate', 0.001):g}; batch size: {mlp['batch_size']}; stopping monitor: {mlp.get('early_stopping_monitor', 'val_loss')}.
- Selected MLP training class weighting: {mlp.get('class_weighting', 'none')}. Validation/test metrics are unweighted; exact weights are in the model metadata.
- SVM: RBF, probability=True, random_state=42, selected **C={svm['C']:g}** by validation macro-F1 **{svm['validation_macro_f1']:.8f}**. Training cap: 3,000 per class ({svm['training_rows']:,} rows total). Candidate scores are in the metadata and notebook.
- MLP/SVM probability-column class order: `{class_order}`.

## Measured test results

{table}

AE test attack detection rate: {ae['test_detection_rate']:.8f}; false alarm rate: {ae['test_false_alarm_rate']:.8f}.
AE metrics use all 82,332 test records. MLP/SVM metrics use all 44,749 known-attack test records.
The stages solve different tasks; do not rank all three by one combined accuracy column.
Times are actual local wall-clock measurements and size is bytes / 1024².

## Files for the shared Drive

- `notebooks/05_deep_learning.ipynb` and `notebooks/07_svm.ipynb`, with executed outputs.
- `models/stage1_ae.keras`, `models/stage2_mlp.keras`, `models/stage2_svm.joblib`.
- `models/abdelrahman_e_metadata.json` and `results/abdelrahman_e_results.csv`.
- `figures/member4_*.png`, evaluation reports under `report/member4/`, and the member 4 report contribution.

The shared preprocessor SHA-256 is `{ae['preprocessor_sha256']}`. No shared preprocessing was fitted or changed.
Load `.keras` files with the recorded TensorFlow/Keras versions; sklearn uses the shared pinned versions.
Use `src/write_member4_handoff.py` to regenerate this text after retraining.

These are named candidate artifacts, not an app deployment. Mohamed still selects the final detector/classifier,
derives the Stage 2 confidence cutoff from validation, and updates the active aliases/config.
No group message or Drive upload was sent automatically.
{followup}
"""
    section = f"""# Member 4 report contribution: Autoencoder, MLP and SVM

## Method

All models used the shared UNSW-NB15 split and Karim's fitted preprocessor. Backdoor was removed before the stratified 15% validation split, leaving 147,555 training and 26,040 validation records. The 82,332-record official test set retained Backdoor. Preprocessing produced 194 features and was never refitted. Model weights were fitted on training only; validation controlled stopping/selection and the test set was measured after those decisions.

The Autoencoder learned Normal traffic only ({ae['training_rows']:,} records). Its Dense architecture was {ae_architecture}, with ReLU hidden activations, sigmoid reconstruction, Adam and mean squared error. Early stopping used Normal validation loss, patience {ae['patience']} and min_delta={ae['min_delta']:g}, restoring training-index checkpoint {ae['best_epoch']} after {ae['epochs_run']} executed epochs. The two training phases are documented below. The anomaly score was per-record reconstruction MSE. Its threshold, {ae['threshold']!r}, was the 95th percentile of Normal validation scores. Validation macro-F1 was {ae['validation_macro_f1']:.4f}, with detection {ae['validation_detection_rate']:.2%} and false alarms {ae['validation_false_alarm_rate']:.2%}.

The MLP used {mlp['training_rows']:,} training attacks from eight known types, excluding Normal and Backdoor. A training-fitted LabelEncoder defined the softmax class order. The architecture was 194→128→64→8, with ReLU hidden layers and softmax output, Adam and sparse categorical cross-entropy. Early stopping monitored {mlp.get('early_stopping_monitor', 'val_loss')} and restored epoch {mlp['best_epoch']} after {mlp['epochs_run']} epochs. Its validation macro-F1 was {mlp['validation_macro_f1']:.4f}. Both Keras models used seed 42. AE used learning rate {ae.get('learning_rate', 0.001):g}, batch size {ae['batch_size']} and at most {ae['max_epochs']} epochs across its phases. MLP used learning rate {mlp.get('learning_rate', 0.001):g}, batch size {mlp['batch_size']}, at most {mlp['max_epochs']} epochs and patience {mlp['patience']}. Its selected training class-weighting mode was {mlp.get('class_weighting', 'none')}; weights were derived from training only, with unweighted validation/test metrics. The MLP architecture, training subsets and preprocessing were unchanged. MLP fit timings include the per-epoch validation macro-F1 callback where used. For weighted runs, training loss is weighted and validation loss is unweighted, as labeled in the loss plot.

The RBF SVM sampled up to 3,000 training rows per class with seed 42, retaining smaller classes in full ({svm['training_rows']:,} training records). Validation and test subsets were not capped. C=1 and C=10 were compared using validation macro-F1; C={svm['C']:g} was retained at {svm['validation_macro_f1']:.4f}. With probability=True, predictions used the class at the maximum predicted probability, matching the app's classifier contract. The selected candidate was saved directly without a train+validation refit.

## Test measurements

{table}

The detector was evaluated as Normal versus Attack on the full test set. Each classifier was evaluated separately on 44,749 test records of the eight known attack types. Precision, recall and F1 are macro-averaged; the Keras times include their actual early-stopped fit, and SVM training time is the selected candidate's fit duration. Full candidate fitting times are retained in metadata. Timing and file size are measured values, not estimates.

AE test detection was {ae['test_detection_rate']:.2%}, while test false alarms were {ae['test_false_alarm_rate']:.2%}, compared with 5% on validation. Aggregate classifier accuracy should be read alongside macro-F1 because of class imbalance. The MLP assigned {analysis_to_exploits:.2%} of Analysis records to Exploits. DoS recall was {dos_mlp:.2%} for MLP and {dos_svm:.2%} for SVM. Analysis recall was {analysis_mlp:.2%} / {analysis_svm:.2%} (MLP / SVM), and Worms recall was {worms_mlp:.2%} / {worms_svm:.2%}. These measured per-class limitations should be retained in the final report rather than hidden by accuracy alone.

Standalone classifier metrics omit Stage 1 misses and Unknown rejection. These results therefore do not establish final two-stage or zero-day performance. Cross-team model selection and final end-to-end evaluation remain with the integration owner. Selection in each training experiment uses validation, not test scores.
{followup}

## Reproducibility and figures

The recorded run used local CPU execution, not Colab: {version_text}. Metadata records hardware, library versions, input/preprocessor hashes, class order, AE threshold, candidate validation scores and sample counts. The executed notebooks can also run with the shared Drive setup. Saved-model reloads were checked before evaluation.

- [Autoencoder loss](../figures/member4_autoencoder_loss.png) and [confusion matrix](../figures/member4_autoencoder_confusion_matrix.png).
- [MLP loss](../figures/member4_mlp_loss.png) and [confusion matrix](../figures/member4_mlp_confusion_matrix.png).
- [SVM confusion matrix](../figures/member4_svm_confusion_matrix.png).
- Full classification reports and numeric matrices are under `report/member4/`.

This section is the member's contribution for Ali to incorporate; it is not the final assembled report.
"""
    for name, content in [("member4_handoff.md", handoff), ("member4_section.md", section)]:
        path = base / "report" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content.rstrip() + "\n", encoding="utf-8", newline="\n")
        print(path)


if __name__ == "__main__":
    main()
