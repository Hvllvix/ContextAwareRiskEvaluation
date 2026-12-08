import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from torch.optim import AdamW


Root = Path(__file__).resolve().parents[1]
DefaultDataRoot = Root / "Data" / "Processed"
DefaultOutputRoot = Root / "Models" / "Checkpoints" / "CARE-Model-v1"
BaseModel = "answerdotai/ModernBERT-base"
Markers = ("[HARM]", "[CAT]", "[SEV]", "[TGT]", "[ESC]")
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


def ReadBatches(path, batch_size, shuffle):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        batch_indices = list(range(reader.num_record_batches))
        if shuffle:
            random.shuffle(batch_indices)
        for batch_index in batch_indices:
            record_batch = reader.get_batch(batch_index)
            for start in range(0, record_batch.num_rows, batch_size):
                rows = record_batch.slice(start, batch_size).to_pylist()
                if shuffle:
                    random.shuffle(rows)
                if rows:
                    yield rows


def CountRows(path):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        return sum(reader.get_batch(index).num_rows for index in range(reader.num_record_batches))


def NumpyTokens(tokenizer, prompts, max_length):
    encoded = tokenizer(
        prompts,
        max_length=max_length,
        padding=True,
        truncation=True,
        return_tensors="np",
    )
    return encoded["input_ids"], encoded["attention_mask"]


def BuildBatch(rows, tokenizer, device):
    texts = [row["Text"] for row in rows]
    contexts = [row.get("Context") or [] for row in rows]
    single_prompts = [
        f"{marker} {text}"
        for text in texts
        for marker in Markers[:4]
    ]
    separator = tokenizer.sep_token or "[SEP]"
    context_prompts = [
        f"{Markers[4]} {f' {separator} '.join([*context[-3:], text])}"
        for text, context in zip(texts, contexts)
    ]
    single_ids, single_masks = NumpyTokens(tokenizer, single_prompts, 256)
    context_ids, context_masks = NumpyTokens(tokenizer, context_prompts, 512)
    sequence_length = max(single_ids.shape[1], context_ids.shape[1])
    padding_id = tokenizer.pad_token_id or 0
    batch_size = len(rows)
    input_ids = np.full((batch_size, 5, sequence_length), padding_id, dtype=np.int64)
    attention_mask = np.zeros_like(input_ids)
    input_ids[:, :4, : single_ids.shape[1]] = single_ids.reshape(
        batch_size, 4, single_ids.shape[1]
    )
    attention_mask[:, :4, : single_masks.shape[1]] = single_masks.reshape(
        batch_size, 4, single_masks.shape[1]
    )
    input_ids[:, 4, : context_ids.shape[1]] = context_ids
    attention_mask[:, 4, : context_masks.shape[1]] = context_masks
    marker_positions = np.ones((batch_size, 5), dtype=np.int64)

    labels = {
        "Harm": np.asarray(
            [np.nan if row["Harm"] is None else row["Harm"] for row in rows],
            dtype=np.float32,
        ),
        "Categories": np.asarray(
            [
                [np.nan if value is None else value for value in row["Categories"]]
                for row in rows
            ],
            dtype=np.float32,
        ),
        "Severity": np.asarray(
            [
                np.nan if row["Severity"] is None else row["Severity"]
                for row in rows
            ],
            dtype=np.float32,
        ),
        "Targeted": np.asarray(
            [
                np.nan if row["Targeted"] is None else row["Targeted"]
                for row in rows
            ],
            dtype=np.float32,
        ),
        "Escalation": np.asarray(
            [
                np.nan
                if not row["EscalationMask"] or row["Escalation"] is None
                else row["Escalation"]
                for row in rows
            ],
            dtype=np.float32,
        ),
        "EscalationMask": np.asarray(
            [row["EscalationMask"] for row in rows], dtype=np.bool_
        ),
    }
    inputs = {
        "input_ids": torch.as_tensor(input_ids, device=device),
        "attention_mask": torch.as_tensor(attention_mask, device=device),
        "marker_positions": torch.as_tensor(marker_positions, device=device),
    }
    tensor_labels = {
        name: torch.as_tensor(value, device=device)
        for name, value in labels.items()
    }
    return inputs, tensor_labels


def CollectValidation(Model, Tokenizer, path, device, batch_size):
    outputs_by_head = {name: [] for name in HeadNames}
    labels_by_head = {name: [] for name in HeadNames}
    Model.eval()
    with torch.inference_mode():
        for rows in ReadBatches(path, batch_size, shuffle=False):
            inputs, labels = BuildBatch(rows, Tokenizer, device)
            outputs = Model(**inputs)
            for name in HeadNames:
                outputs_by_head[name].append(outputs[name].float().cpu().numpy())
                labels_by_head[name].append(labels[name].float().cpu().numpy())
    return (
        {
            name: np.concatenate(values, axis=0)
            for name, values in outputs_by_head.items()
        },
        {
            name: np.concatenate(values, axis=0)
            for name, values in labels_by_head.items()
        },
    )


def MacroAUC(outputs, labels):
    from sklearn.metrics import roc_auc_score

    scores = []
    for name in ("Harm", "Categories", "Targeted", "Escalation"):
        predictions = outputs[name]
        targets = labels[name]
        if name == "Categories":
            pairs = zip(predictions.T, targets.T)
        else:
            pairs = [(predictions.reshape(-1), targets.reshape(-1))]
        for prediction, target in pairs:
            mask = np.isfinite(target)
            if mask.sum() < 2 or np.unique(target[mask]).size < 2:
                continue
            scores.append(float(roc_auc_score(target[mask], prediction[mask])))
    if not scores:
        raise ValueError("validation data has no binary task with both label classes")
    return float(np.mean(scores))


def MakeScheduler(optimizer, total_steps, warmup_fraction=0.1):
    warmup_steps = max(1, int(total_steps * warmup_fraction))

    def LearningRateScale(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, LearningRateScale)


def TrainModel(
    model,
    tokenizer,
    train_path,
    validation_path,
    output_root,
    device,
    epochs,
    batch_size,
    accumulation_steps,
):
    model.to(device)
    output_root.mkdir(parents=True, exist_ok=True)
    training_rows = CountRows(train_path)
    steps_per_epoch = math.ceil(training_rows / batch_size / accumulation_steps)
    optimizer = AdamW(
        [
            {"params": model.Encoder.parameters(), "lr": 1e-5},
            {
                "params": [
                    parameter
                    for name, parameter in model.named_parameters()
                    if not name.startswith("Encoder.")
                ],
                "lr": 2e-5,
            },
        ],
        weight_decay=0.01,
    )
    scheduler = MakeScheduler(optimizer, steps_per_epoch * epochs)
    use_bfloat16 = torch.cuda.is_bf16_supported()
    best_auc = float("-inf")
    patience = 2
    stale_epochs = 0
    optimizer_steps = 0

    for epoch in range(epochs):
        model.Encoder.requires_grad_(epoch > 0)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batch_count = 0
        for batch_index, rows in enumerate(
            ReadBatches(train_path, batch_size, shuffle=True)
        ):
            inputs, labels = BuildBatch(rows, tokenizer, device)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16,
                enabled=use_bfloat16,
            ):
                outputs = model(**inputs)
                losses = model.compute_loss(outputs, labels)
                loss = losses["Loss"] / accumulation_steps
            loss.backward()
            running_loss += float(losses["Loss"].detach().float().cpu())
            batch_count += 1
            if (batch_index + 1) % accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1

        if batch_count % accumulation_steps:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1

        validation_outputs, validation_labels = CollectValidation(
            model, tokenizer, validation_path, device, batch_size
        )
        validation_auc = MacroAUC(validation_outputs, validation_labels)
        average_loss = running_loss / max(1, batch_count)
        print(
            json.dumps(
                {
                    "Epoch": epoch + 1,
                    "TrainLoss": average_loss,
                    "ValidationMacroAUC": validation_auc,
                    "OptimizerSteps": optimizer_steps,
                    "LearningRate": scheduler.get_last_lr(),
                }
            )
        )
        if validation_auc > best_auc:
            best_auc = validation_auc
            stale_epochs = 0
            torch.save(model.state_dict(), output_root / "pytorch_model.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if not (output_root / "pytorch_model.pt").is_file():
        raise RuntimeError("training finished without saving a best checkpoint")
    model.load_state_dict(
        torch.load(output_root / "pytorch_model.pt", map_location=device, weights_only=True)
    )
    tokenizer.save_pretrained(output_root)
    return model, best_auc


def CalibrateAndExport(model, tokenizer, validation_path, output_root, device, batch_size):
    from onnxruntime import InferenceSession
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from CARE.Calibration import FitTemperature, SupportedCategoryNames
    validation_logits, validation_labels = CollectValidation(
        model, tokenizer, validation_path, device, batch_size
    )
    severity_labels = validation_labels["Severity"]
    severity_targets = np.stack(
        [severity_labels > threshold for threshold in range(3)], axis=-1
    ).astype(np.float32)
    severity_targets[~np.isfinite(severity_labels)] = np.nan
    calibration_labels = {
        **validation_labels,
        "Severity": severity_targets,
    }
    temperatures = {
        name: FitTemperature(validation_logits[name], calibration_labels[name])
        for name in HeadNames
    }
    (output_root / "Calibration.json").write_text(
        json.dumps({"Temperatures": temperatures}, indent=2),
        encoding="utf-8",
    )
    (output_root / "Model-Config.json").write_text(
        json.dumps(
            {
                "ModelVersion": "CARE-Model-v1.0-int8",
                "BaseModel": BaseModel,
                "Categories": list(CategoryNames),
                "SupportedCategories": list(SupportedCategoryNames),
                "Markers": list(Markers),
                "MaxMessageLength": 256,
                "MaxContextLength": 512,
                "EscalationSupervision": "weak CAD thread-order labels",
                "DefaultThresholds": {"Review": 0.5, "AutoBlock": None},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    class ExportWrapper(torch.nn.Module):
        def __init__(self, wrapped_model):
            super().__init__()
            self.WrappedModel = wrapped_model

        def forward(self, input_ids, attention_mask, marker_positions):
            outputs = self.WrappedModel(input_ids, attention_mask, marker_positions)
            return tuple(outputs[name] for name in HeadNames)

    model.eval()
    sample_rows = next(ReadBatches(validation_path, min(batch_size, 2), shuffle=False))
    sample_inputs, _ = BuildBatch(sample_rows, tokenizer, device)
    fp32_path = output_root / "model.fp32.onnx"
    torch.onnx.export(
        ExportWrapper(model),
        (
            sample_inputs["input_ids"],
            sample_inputs["attention_mask"],
            sample_inputs["marker_positions"],
        ),
        fp32_path,
        input_names=["input_ids", "attention_mask", "marker_positions"],
        output_names=list(HeadNames),
        dynamic_axes={
            "input_ids": {0: "batch", 2: "sequence"},
            "attention_mask": {0: "batch", 2: "sequence"},
            "marker_positions": {0: "batch"},
            **{name: {0: "batch"} for name in HeadNames},
        },
        opset_version=17,
        dynamo=False,
    )
    quantized_path = output_root / "model.onnx"
    quantize_dynamic(
        str(fp32_path),
        str(quantized_path),
        weight_type=QuantType.QInt8,
    )

    cpu_session = InferenceSession(
        str(quantized_path), providers=["CPUExecutionProvider"]
    )
    torch_outputs = ExportWrapper(model)(
        sample_inputs["input_ids"],
        sample_inputs["attention_mask"],
        sample_inputs["marker_positions"],
    )
    numpy_inputs = {
        name: value.detach().cpu().numpy()
        for name, value in sample_inputs.items()
    }
    onnx_outputs = cpu_session.run(list(HeadNames), numpy_inputs)
    differences = {}
    for name, torch_output, onnx_output in zip(HeadNames, torch_outputs, onnx_outputs):
        torch_array = torch_output.detach().cpu().numpy()
        np.testing.assert_allclose(
            torch_array, onnx_output, rtol=0.15, atol=0.2, err_msg=name
        )
        differences[name] = float(np.max(np.abs(torch_array - onnx_output)))
    print("Quantized ONNX smoke test passed:", differences)
    tokenizer.save_pretrained(output_root)
    return temperatures


def RunBaselineEvaluation(test_path, output_path, device, batch_size):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    baseline_models = (
        "unitary/toxic-bert",
        "ibm-granite/granite-guardian-hap-38m",
    )
    targets = []
    for rows in ReadBatches(test_path, batch_size, shuffle=False):
        targets.extend(
            np.nan if row["Harm"] is None else float(row["Harm"])
            for row in rows
        )
    target_values = np.asarray(targets, dtype=np.float32)
    target_mask = np.isfinite(target_values)
    binary_targets = (target_values[target_mask] >= 0.5).astype(np.int32)
    if np.unique(binary_targets).size != 2:
        raise ValueError("the test split needs positive and negative Harm labels for baselines")

    results = {}
    for model_name in baseline_models:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.to(device)
        model.eval()
        labels = model.config.id2label
        labels = {
            int(index): str(label).lower()
            for index, label in labels.items()
        }
        positive_indices = [
            index
            for index, label in labels.items()
            if any(word in label for word in ("toxic", "hate", "abuse", "harm", "unsafe"))
            and not any(word in label for word in ("non", "not", "safe", "benign"))
        ]
        if not positive_indices and model.config.num_labels == 2:
            negative_indices = [
                index
                for index, label in labels.items()
                if any(word in label for word in ("non", "not", "safe", "benign"))
            ]
            if len(negative_indices) == 1:
                positive_indices = [
                    index for index in labels if index != negative_indices[0]
                ]
            elif set(labels.values()) == {"label_0", "label_1"}:
                positive_indices = [1]
        if not positive_indices:
            raise ValueError(
                f"cannot identify a positive class in {model_name}: {labels}"
            )

        model_scores = []
        with torch.inference_mode():
            for rows in ReadBatches(test_path, batch_size, shuffle=False):
                texts = [row["Text"] for row in rows]
                encoded = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=256,
                    return_tensors="pt",
                )
                encoded = {
                    name: value.to(device) for name, value in encoded.items()
                }
                logits = model(**encoded).logits.float()
                if (
                    model.config.problem_type == "multi_label_classification"
                    or (model.config.num_labels > 2 and model_name == "unitary/toxic-bert")
                ):
                    probabilities = torch.sigmoid(logits)
                else:
                    probabilities = torch.softmax(logits, dim=-1)
                model_scores.extend(
                    probabilities[:, positive_indices].max(dim=-1).values.cpu().tolist()
                )
        scores = np.asarray(model_scores, dtype=np.float32)[target_mask]
        results[model_name] = {
            "Rows": int(target_mask.sum()),
            "AUCROC": float(roc_auc_score(binary_targets, scores)),
            "AUCPR": float(average_precision_score(binary_targets, scores)),
            "ProbabilityThreshold": 0.5,
            "F1": float(
                2
                * np.sum((scores >= 0.5) & (binary_targets == 1))
                / max(
                    1,
                    np.sum(scores >= 0.5) + np.sum(binary_targets == 1),
                )
            ),
            "PositiveLabels": [labels[index] for index in positive_indices],
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    report = {"Status": "complete", "Models": results}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def WriteBaselineStatus(output_root, status, detail=None):
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "Baselines.json").write_text(
        json.dumps(
            {
                "Status": status,
                "Detail": detail,
                "Models": [
                    "unitary/toxic-bert",
                    "ibm-granite/granite-guardian-hap-38m",
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def Main():
    parser = argparse.ArgumentParser(description="Train and export CARE on a CUDA GPU.")
    parser.add_argument("--data-root", type=Path, default=DefaultDataRoot)
    parser.add_argument("--output-root", type=Path, default=DefaultOutputRoot)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--run-baselines", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1:
        parser.error("epochs, batch-size, and gradient-accumulation must be positive")

    if not torch.cuda.is_available():
        WriteBaselineStatus(
            args.output_root,
            "not_run",
            "CUDA is unavailable; run the Modeling notebook on a GPU host.",
        )
        print(
            "Training/export skipped: this interpreter has no CUDA GPU. "
            "No model weights or evaluation claims were created."
        )
        return

    train_path = args.data_root / "Train.arrow"
    validation_path = args.data_root / "Val.arrow"
    test_path = args.data_root / "Test.arrow"
    missing = [
        str(path)
        for path in (train_path, validation_path, test_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(f"run the preprocessing notebook first; missing files: {missing}")
    if args.run_baselines or os.environ.get("CARE_RUN_BASELINES") == "1":
        baseline_report = RunBaselineEvaluation(
            test_path,
            args.output_root / "Baselines.json",
            torch.device("cuda"),
            args.batch_size,
        )
        print(json.dumps(baseline_report, indent=2))
    else:
        WriteBaselineStatus(args.output_root, "not_run", "CARE_RUN_BASELINES was not enabled.")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    sys.path.insert(0, str(Root / "Packages" / "Python"))
    from transformers import AutoTokenizer
    from CARE.Model import CAREModel

    tokenizer = AutoTokenizer.from_pretrained(BaseModel)
    tokenizer.add_special_tokens({"additional_special_tokens": list(Markers)})
    model = CAREModel.from_pretrained(
        BaseModel,
        category_count=len(CategoryNames),
        vocabulary_size=len(tokenizer),
    )
    device = torch.device("cuda")
    model, best_auc = TrainModel(
        model,
        tokenizer,
        train_path,
        validation_path,
        args.output_root,
        device,
        args.epochs,
        args.batch_size,
        args.gradient_accumulation,
    )
    temperatures = CalibrateAndExport(
        model,
        tokenizer,
        validation_path,
        args.output_root,
        device,
        args.batch_size,
    )
    print(
        json.dumps(
            {
                "BestValidationMacroAUC": best_auc,
                "Temperatures": temperatures,
                "Checkpoint": str(args.output_root),
                "TestData": str(test_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    Main()
