import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc


Root = Path(__file__).resolve().parents[1]
DefaultDataRoot = Root / "Data" / "Processed"
DefaultModelRoot = Root / "Models" / "Checkpoints" / "CARE-Model-v1"
DefaultOutputRoot = Root
HeadNames = ("Harm", "Categories", "Severity", "Targeted", "Escalation")
CategoryNames = (
    "Harassment",
    "Threat",
    "IdentityAttack",
    "Sexual",
    "Doxxing",
    "SelfHarm",
    "Cyberstalking",
)


def ReadRows(path, batch_size):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        for batch_index in range(reader.num_record_batches):
            batch = reader.get_batch(batch_index)
            for start in range(0, batch.num_rows, batch_size):
                rows = batch.slice(start, batch_size).to_pylist()
                if rows:
                    yield rows


def CountRows(path):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        return sum(
            reader.get_batch(index).num_rows
            for index in range(reader.num_record_batches)
        )


def ExpectedCalibrationError(labels, probabilities, bin_count=15):
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, bin_count + 1)
    error = 0.0
    for index in range(bin_count):
        upper_inclusive = index == bin_count - 1
        selected = (probabilities >= edges[index]) & (
            probabilities <= edges[index + 1]
            if upper_inclusive
            else probabilities < edges[index + 1]
        )
        if selected.any():
            error += (
                selected.mean()
                * abs(labels[selected].mean() - probabilities[selected].mean())
            )
    return float(error)


def BinaryMetrics(labels, probabilities, threshold=0.5):
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.shape != probabilities.shape:
        raise ValueError("metric labels and probabilities must have matching shapes")
    mask = np.isfinite(labels) & np.isfinite(probabilities)
    labels = labels[mask]
    probabilities = probabilities[mask]
    if labels.size == 0:
        return {"Rows": 0, "AUCROC": None, "AUCPR": None, "F1": None, "ECE": None, "Brier": None}

    binary_labels = (labels >= 0.5).astype(np.int32)
    predictions = probabilities >= threshold
    true_positives = int(np.sum(predictions & (binary_labels == 1)))
    false_positives = int(np.sum(predictions & (binary_labels == 0)))
    false_negatives = int(np.sum(~predictions & (binary_labels == 1)))
    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    auc_roc = None
    auc_pr = None
    if np.unique(binary_labels).size == 2:
        auc_roc = float(roc_auc_score(binary_labels, probabilities))
        auc_pr = float(average_precision_score(binary_labels, probabilities))
    return {
        "Rows": int(labels.size),
        "PositiveRate": float(binary_labels.mean()),
        "Threshold": float(threshold),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1": float(f1),
        "AUCROC": auc_roc,
        "AUCPR": auc_pr,
        "ECE": ExpectedCalibrationError(binary_labels, probabilities),
        "Brier": float(np.mean((probabilities - binary_labels) ** 2)),
    }


def SelectThreshold(labels, probabilities, objective, target):
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    mask = np.isfinite(labels) & np.isfinite(probabilities)
    binary_labels = (labels[mask] >= 0.5).astype(np.int32)
    scores = probabilities[mask]
    if scores.size == 0 or np.unique(binary_labels).size < 2:
        return None
    candidates = np.unique(np.concatenate(([0.0, 1.0], scores)))
    qualifying = []
    for threshold in candidates:
        predicted = scores >= threshold
        true_positives = np.sum(predicted & (binary_labels == 1))
        if objective == "recall":
            denominator = np.sum(binary_labels == 1)
            achieved = true_positives / denominator if denominator else 0.0
        elif objective == "precision":
            denominator = np.sum(predicted)
            achieved = true_positives / denominator if denominator else 0.0
        else:
            raise ValueError("objective must be 'recall' or 'precision'")
        if achieved >= target and np.sum(predicted):
            qualifying.append(float(threshold))
    if not qualifying:
        return None
    return max(qualifying) if objective == "recall" else min(qualifying)


def ScoreArrow(model, path, batch_size, stage):
    scored = []
    total_rows = CountRows(path)
    progress_interval = max(1, (total_rows + 9) // 10)
    next_progress = progress_interval
    processed_rows = 0
    print(f"{stage}: scoring {total_rows} rows.", flush=True)
    for rows in ReadRows(path, batch_size):
        predictions = model.ScoreBatch(
            [row["Text"] for row in rows],
            [row.get("Context") or [] for row in rows],
        )
        for row, prediction in zip(rows, predictions):
            scored.append(
                {
                    "Source": row["Source"],
                    "GroupId": row["GroupId"],
                    "CommentId": row["CommentId"],
                    "Harm": row["Harm"],
                    "Categories": row["Categories"],
                    "Severity": row["Severity"],
                    "Targeted": row["Targeted"],
                    "Escalation": row["Escalation"],
                    "EscalationMask": row["EscalationMask"],
                    "TargetGroups": row["TargetGroups"],
                    "Prediction": prediction,
                }
            )
        processed_rows += len(rows)
        if processed_rows >= next_progress or processed_rows == total_rows:
            print(
                f"{stage}: {processed_rows}/{total_rows} rows "
                f"({processed_rows / max(1, total_rows) * 100:.1f}%).",
                flush=True,
            )
            next_progress = processed_rows + progress_interval
    return scored


def HeadArrays(rows, name, category_index=None):
    labels = []
    probabilities = []
    for row in rows:
        if name == "Categories":
            label = row["Categories"][category_index]
            probability = row["Prediction"]["Categories"][CategoryNames[category_index]]
        else:
            label = row[name]
            probability = row["Prediction"][name]
        if name == "Escalation" and not row["EscalationMask"]:
            label = None
        labels.append(np.nan if label is None else label)
        probabilities.append(probability)
    return np.asarray(labels, dtype=np.float64), np.asarray(probabilities, dtype=np.float64)


def BuildThresholds(validation_rows):
    thresholds = {}
    for name in ("Harm", "Targeted", "Escalation"):
        labels, probabilities = HeadArrays(validation_rows, name)
        thresholds[name] = {
            "Review": SelectThreshold(labels, probabilities, "recall", 0.9),
            "AutoBlock": SelectThreshold(labels, probabilities, "precision", 0.95),
        }
    for index, name in enumerate(CategoryNames):
        labels, probabilities = HeadArrays(validation_rows, "Categories", index)
        thresholds[name] = {
            "Review": SelectThreshold(labels, probabilities, "recall", 0.9),
            "AutoBlock": SelectThreshold(labels, probabilities, "precision", 0.95),
        }
    return thresholds


def BuildHeadMetrics(rows, thresholds):
    metrics = {}
    for name in ("Harm", "Targeted", "Escalation"):
        labels, probabilities = HeadArrays(rows, name)
        review_threshold = thresholds[name]["Review"]
        metrics[name] = {
            "Review": BinaryMetrics(
                labels, probabilities, 0.5 if review_threshold is None else review_threshold
            ),
            "AutoBlockThreshold": thresholds[name]["AutoBlock"],
        }
    for index, name in enumerate(CategoryNames):
        labels, probabilities = HeadArrays(rows, "Categories", index)
        review_threshold = thresholds[name]["Review"]
        metrics[name] = {
            "Review": BinaryMetrics(
                labels, probabilities, 0.5 if review_threshold is None else review_threshold
            ),
            "AutoBlockThreshold": thresholds[name]["AutoBlock"],
        }
    return metrics


def SeverityMetrics(rows):
    from sklearn.metrics import confusion_matrix

    pairs = [
        (row["Severity"], row["Prediction"]["Severity"])
        for row in rows
        if row["Severity"] is not None
    ]
    if not pairs:
        return {"Rows": 0, "OrdinalMAE": None, "ConfusionMatrix": None}
    labels, predictions = map(np.asarray, zip(*pairs))
    matrix = confusion_matrix(labels, predictions, labels=[0, 1, 2, 3])
    return {
        "Rows": int(len(pairs)),
        "OrdinalMAE": float(np.mean(np.abs(labels - predictions))),
        "ConfusionMatrix": matrix.tolist(),
    }


def TargetGroupMetrics(rows):
    groups = sorted(
        {
            group
            for row in rows
            for group in (row["TargetGroups"] or [])
        }
    )
    report = {}
    for group in groups:
        selected = [row for row in rows if group in (row["TargetGroups"] or [])]
        labels, probabilities = HeadArrays(selected, "Harm")
        report[group] = BinaryMetrics(labels, probabilities)
    return report


def MHSAnnotatorFairness(rows, fairness_path):
    if not fairness_path.is_file():
        return {"Status": "not_available"}
    from sklearn.metrics import roc_auc_score

    test_predictions = {
        row["CommentId"]: row["Prediction"]["Harm"]
        for row in rows
        if row["Source"] == "Measuring Hate Speech" and row["CommentId"] is not None
    }
    if not test_predictions:
        return {"Status": "no_MHS_comments_in_test_split"}
    with pa.memory_map(str(fairness_path), "r") as source:
        annotations = ipc.open_file(source).read_all().to_pandas()
    annotations = annotations[
        annotations["CommentId"].astype(str).isin(test_predictions)
    ].copy()
    if annotations.empty:
        return {"Status": "no_fairness_annotations_joined_to_test"}
    annotations["Prediction"] = annotations["CommentId"].astype(str).map(test_predictions)
    report = {}
    demographic_columns = {
        "AnnotatorGender": "Gender",
        "AnnotatorTrans": "TransStatus",
        "AnnotatorEducation": "Education",
        "AnnotatorIncome": "Income",
        "AnnotatorIdeology": "Ideology",
    }
    for column, label in demographic_columns.items():
        slices = {}
        for group, group_rows in annotations.groupby(column, dropna=True):
            target = group_rows["HarmRating"].to_numpy(dtype=np.float64)
            prediction = group_rows["Prediction"].to_numpy(dtype=np.float64)
            mask = np.isfinite(target) & np.isfinite(prediction) & (target != 0.5)
            binary = (target[mask] >= 0.75).astype(np.int32)
            auc = (
                float(roc_auc_score(binary, prediction[mask]))
                if mask.sum() and np.unique(binary).size == 2
                else None
            )
            slices[str(group)] = {
                "Annotations": int(mask.sum()),
                "PositiveRate": float(binary.mean()) if mask.sum() else None,
                "AUCROC": auc,
                "Brier": (
                    float(np.mean((prediction[mask] - binary) ** 2))
                    if mask.sum()
                    else None
                ),
            }
        report[label] = slices
    return {"Status": "complete", "Groups": report}


def BenchmarkLatency(model, rows, maximum_examples=64):
    import time

    sample = rows[:maximum_examples]
    if not sample:
        return {}
    report = {}
    for batch_size in (1, 8, 32):
        onnx_per_example = []
        end_to_end_per_example = []
        for start in range(0, len(sample), batch_size):
            batch = sample[start : start + batch_size]
            started = time.perf_counter()
            predictions = model.ScoreBatch(
                [
                    item["Text"]
                    for item in batch
                ],
                [
                    item.get("Context") or []
                    for item in batch
                ],
            )
            total_ms_per_example = (
                (time.perf_counter() - started) * 1000 / len(batch)
            )
            end_to_end_per_example.extend([total_ms_per_example] * len(batch))
            onnx_per_example.extend(
                prediction["LatencyMs"] for prediction in predictions
            )
        report[str(batch_size)] = {
            "Examples": len(sample),
            "ONNXSessionP50MsPerExample": float(np.percentile(onnx_per_example, 50)),
            "EndToEndP50MsPerExample": float(np.percentile(end_to_end_per_example, 50)),
            "EndToEndP95MsPerExample": float(np.percentile(end_to_end_per_example, 95)),
        }
    return report


def ErrorAnalysis(rows, threshold, maximum=20):
    threshold = 0.5 if threshold is None else threshold
    false_positives = []
    false_negatives = []
    for row in rows:
        label = row["Harm"]
        if label is None:
            continue
        predicted = row["Prediction"]["Harm"] >= threshold
        actual = label >= 0.5
        detail = {
            "Source": row["Source"],
            "GroupId": row["GroupId"],
            "CommentId": row["CommentId"],
            "Label": label,
            "Probability": row["Prediction"]["Harm"],
        }
        if predicted and not actual and len(false_positives) < maximum:
            false_positives.append(detail)
        elif actual and not predicted and len(false_negatives) < maximum:
            false_negatives.append(detail)
        if len(false_positives) >= maximum and len(false_negatives) >= maximum:
            break
    return {"FalsePositives": false_positives, "FalseNegatives": false_negatives}


def SaveFigures(test_rows, hatecheck_rows, adversarial_rows, thresholds, output_root):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_recall_curve

    figure_root = output_root / "Figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    try:
        plt.style.use(str(Root / "Notebooks" / "Themes" / "Dark.mplstyle"))
    except OSError:
        plt.style.use("dark_background")

    harm_labels, harm_probabilities = HeadArrays(test_rows, "Harm")
    mask = np.isfinite(harm_labels)
    if mask.any() and np.unique(harm_labels[mask] >= 0.5).size == 2:
        precision, recall, _ = precision_recall_curve(
            harm_labels[mask] >= 0.5, harm_probabilities[mask]
        )
        figure, axis = plt.subplots(figsize=(7, 5))
        axis.plot(recall, precision, color="#61c2bd", label="CARE")
        axis.set(xlabel="Recall", ylabel="Precision", title="Harm precision-recall")
        axis.legend()
        figure.tight_layout()
        figure.savefig(figure_root / "Harm-PR.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(7, 5))
        bins = np.linspace(0, 1, 11)
        predicted_bins = []
        observed_bins = []
        for lower, upper in zip(bins[:-1], bins[1:]):
            selected = (harm_probabilities[mask] >= lower) & (
                harm_probabilities[mask] < upper
                if upper < 1
                else harm_probabilities[mask] <= upper
            )
            if selected.any():
                predicted_bins.append(float(harm_probabilities[mask][selected].mean()))
                observed_bins.append(float((harm_labels[mask][selected] >= 0.5).mean()))
        axis.plot([0, 1], [0, 1], "--", color="#6e7c89")
        axis.plot(predicted_bins, observed_bins, "o-", color="#e9b86c")
        axis.set(xlabel="Mean predicted probability", ylabel="Observed positive rate", title="Harm reliability")
        figure.tight_layout()
        figure.savefig(figure_root / "Harm-Reliability.png", dpi=160)
        plt.close(figure)

    severity_labels = [
        row["Severity"] for row in test_rows if row["Severity"] is not None
    ]
    severity_predictions = [
        row["Prediction"]["Severity"]
        for row in test_rows
        if row["Severity"] is not None
    ]
    if severity_labels:
        matrix = confusion_matrix(
            severity_labels, severity_predictions, labels=[0, 1, 2, 3]
        )
        figure, axis = plt.subplots(figsize=(6, 5))
        image = axis.imshow(matrix, cmap="magma")
        axis.set(
            xticks=range(4),
            yticks=range(4),
            xlabel="Predicted severity",
            ylabel="Observed severity",
            title="Severity confusion matrix",
        )
        for row_index in range(4):
            for column_index in range(4):
                axis.text(column_index, row_index, str(matrix[row_index, column_index]), ha="center", va="center")
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(figure_root / "Severity-Confusion.png", dpi=160)
        plt.close(figure)

    if hatecheck_rows:
        labels, probabilities = HeadArrays(hatecheck_rows, "Harm")
        threshold = thresholds["Harm"]["Review"]
        metrics = BinaryMetrics(labels, probabilities, 0.5 if threshold is None else threshold)
        figure, axis = plt.subplots(figsize=(5, 4))
        axis.bar(["HateCheck"], [metrics["F1"] or 0], color="#61c2bd")
        axis.set(ylim=(0, 1), ylabel="F1 at review threshold", title="Held-out functional evaluation")
        figure.tight_layout()
        figure.savefig(figure_root / "HateCheck-F1.png", dpi=160)
        plt.close(figure)

    if adversarial_rows:
        clean = BinaryMetrics(harm_labels, harm_probabilities)
        adv_labels, adv_probabilities = HeadArrays(adversarial_rows, "Harm")
        adv = BinaryMetrics(adv_labels, adv_probabilities)
        figure, axis = plt.subplots(figsize=(6, 4))
        axis.bar(
            ["Clean test", "Adversarial"],
            [clean["AUCROC"] or 0, adv["AUCROC"] or 0],
            color=["#61c2bd", "#e9b86c"],
        )
        axis.set(ylim=(0, 1), ylabel="Harm AUC-ROC", title="Adversarial robustness")
        figure.tight_layout()
        figure.savefig(figure_root / "Adversarial-AUC.png", dpi=160)
        plt.close(figure)


def WriteNotRun(output_root, reason):
    output_root.mkdir(parents=True, exist_ok=True)
    report = {
        "Status": "not_run",
        "Reason": reason,
        "Metrics": None,
        "NoPerformanceClaims": True,
    }
    (output_root / "Eval-Report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


def Main():
    parser = argparse.ArgumentParser(description="Evaluate CARE model artifacts and held-out data.")
    parser.add_argument("--data-root", type=Path, default=DefaultDataRoot)
    parser.add_argument("--model-root", type=Path, default=DefaultModelRoot)
    parser.add_argument("--output-root", type=Path, default=DefaultOutputRoot)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    model_path = args.model_root / "model.onnx"
    expected_data = (
        args.data_root / "Val.arrow",
        args.data_root / "Test.arrow",
        args.data_root / "HateCheck.arrow",
        args.data_root / "Adv-Test.arrow",
    )
    missing = [str(path) for path in (model_path, *expected_data) if not path.is_file()]
    if missing:
        WriteNotRun(args.output_root, f"required model or evaluation files are missing: {missing}")
        return

    sys.path.insert(0, str(Root / "Packages" / "Python"))
    from CARE import CARE

    print("Loading CARE ONNX model.", flush=True)
    model = CARE.FromPretrained(args.model_root)
    validation_rows = ScoreArrow(model, expected_data[0], args.batch_size, "Validation")
    test_rows = ScoreArrow(model, expected_data[1], args.batch_size, "Test")
    hatecheck_rows = ScoreArrow(model, expected_data[2], args.batch_size, "HateCheck")
    adversarial_rows = ScoreArrow(model, expected_data[3], args.batch_size, "Adversarial")
    print("Computing evaluation metrics and thresholds.", flush=True)
    thresholds = BuildThresholds(validation_rows)
    metrics = BuildHeadMetrics(test_rows, thresholds)
    metrics["Severity"] = SeverityMetrics(test_rows)
    review_threshold = thresholds["Harm"]["Review"]
    hatecheck_metrics = BinaryMetrics(
        *HeadArrays(hatecheck_rows, "Harm"),
        threshold=0.5 if review_threshold is None else review_threshold,
    )
    adversarial_metrics = BuildHeadMetrics(adversarial_rows, thresholds)["Harm"]
    clean_harm = metrics["Harm"]["Review"]
    review_threshold_value = 0.5 if review_threshold is None else review_threshold
    hatecheck_accuracy = float(
        np.mean(
            [
                (row["Prediction"]["Harm"] >= review_threshold_value)
                == (row["Harm"] >= 0.5)
                for row in hatecheck_rows
            ]
        )
    )
    print("Running latency benchmark.", flush=True)
    latency_benchmarks = BenchmarkLatency(model, next(ReadRows(expected_data[1], 64)))
    report = {
        "Status": "complete",
        "ModelVersion": model.ModelVersion,
        "Metrics": metrics,
        "Thresholds": thresholds,
        "HateCheck": {
            "Rows": len(hatecheck_rows),
            "PassRate": hatecheck_accuracy,
            "Accuracy": hatecheck_accuracy,
            "Harm": hatecheck_metrics,
            "HeldOut": True,
        },
        "Adversarial": {
            "Rows": len(adversarial_rows),
            "Harm": adversarial_metrics,
            "CleanTestAUCROC": clean_harm["AUCROC"],
            "AUCROCDrop": (
                clean_harm["AUCROC"] - adversarial_metrics["Review"]["AUCROC"]
                if clean_harm["AUCROC"] is not None
                and adversarial_metrics["Review"]["AUCROC"] is not None
                else None
            ),
        },
        "Fairness": {
            "TargetGroups": TargetGroupMetrics(test_rows),
            "MHSAnnotatorDemographics": MHSAnnotatorFairness(
                test_rows, args.data_root / "MHS-Fairness.arrow"
            ),
        },
        "LatencyMs": {
            "CPU": {
                "ByBatchSize": latency_benchmarks,
                "Definition": "ONNX session and end-to-end hash-feature/inference time per example.",
            },
            "WebGPU": None,
        },
        "Baselines": (
            json.loads((args.model_root / "Baselines.json").read_text(encoding="utf-8"))
            if (args.model_root / "Baselines.json").is_file()
            else {"Status": "not_run"}
        ),
        "Ablation": {
            "Status": "not_run",
            "Reason": "Requires a separately trained context-disabled model.",
        },
    }
    print("Writing evaluation reports and figures.", flush=True)
    error_analysis = ErrorAnalysis(test_rows, review_threshold)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "Eval-Report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
    )
    (args.output_root / "Error-Analysis.json").write_text(
        json.dumps(error_analysis, indent=2, allow_nan=False), encoding="utf-8"
    )
    SaveFigures(
        test_rows,
        hatecheck_rows,
        adversarial_rows,
        thresholds,
        args.output_root,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    Main()
