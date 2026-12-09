import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc
import torch
from torch.optim import AdamW


Root = Path(__file__).resolve().parents[1]
DefaultDataRoot = Root / "Data" / "Processed"
DefaultOutputRoot = Root / "Models" / "Checkpoints" / "CARE-Model-v1"
HeadNames = ("Harm", "Categories", "Severity", "Targeted", "Escalation")
MaxMessageLength = 128
MaxContextLength = 256
CategoryNames = (
    "Harassment",
    "Threat",
    "IdentityAttack",
    "Sexual",
    "Doxxing",
    "SelfHarm",
    "Cyberstalking",
)


def ReadBatches(path, batch_size, shuffle, max_rows=0, seed=None):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        batch_indices = list(range(reader.num_record_batches))
        rng = random.Random(seed) if seed is not None else random
        if shuffle:
            rng.shuffle(batch_indices)
        emitted_rows = 0
        for batch_index in batch_indices:
            record_batch = reader.get_batch(batch_index)
            for start in range(0, record_batch.num_rows, batch_size):
                rows = record_batch.slice(start, batch_size).to_pylist()
                if shuffle:
                    rng.shuffle(rows)
                if max_rows:
                    rows = rows[: max_rows - emitted_rows]
                if rows:
                    yield rows
                    emitted_rows += len(rows)
                    if max_rows and emitted_rows >= max_rows:
                        return


def CountRows(path, max_rows=0):
    with pa.memory_map(str(path), "r") as source:
        reader = ipc.open_file(source)
        row_count = sum(
            reader.get_batch(index).num_rows
            for index in range(reader.num_record_batches)
        )
    return min(row_count, max_rows) if max_rows else row_count


def BuildBatch(rows, device):
    from CARE.Tokenizer import PadFeatures, Tokenize, TokenizeContext

    message_features = [
        Tokenize(row["Text"], MaxMessageLength) for row in rows
    ]
    context_features = [
        TokenizeContext(row.get("Context") or [], row["Text"], MaxContextLength)
        for row in rows
    ]
    message_word_ids, message_character_ids = PadFeatures(
        message_features, MaxMessageLength
    )
    context_word_ids, context_character_ids = PadFeatures(
        context_features, MaxContextLength
    )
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
        "message_word_ids": torch.as_tensor(message_word_ids, device=device),
        "message_character_ids": torch.as_tensor(message_character_ids, device=device),
        "context_word_ids": torch.as_tensor(context_word_ids, device=device),
        "context_character_ids": torch.as_tensor(context_character_ids, device=device),
    }
    tensor_labels = {
        name: torch.as_tensor(value, device=device)
        for name, value in labels.items()
    }
    return inputs, tensor_labels


def CollectValidation(
    Model, path, device, batch_size, max_rows=0, stage="Validation"
):
    outputs_by_head = {name: [] for name in HeadNames}
    labels_by_head = {name: [] for name in HeadNames}
    total_rows = CountRows(path, max_rows)
    progress_interval = max(1, math.ceil(total_rows / 10))
    next_progress = progress_interval
    processed_rows = 0
    print(json.dumps({"Stage": stage, "Rows": total_rows}), flush=True)
    Model.eval()
    with torch.inference_mode():
        for rows in ReadBatches(
            path,
            batch_size,
            shuffle=bool(max_rows),
            max_rows=max_rows,
            seed=42 if max_rows else None,
        ):
            inputs, labels = BuildBatch(rows, device)
            outputs = Model(**inputs)
            for name in HeadNames:
                outputs_by_head[name].append(outputs[name].float().cpu().numpy())
                labels_by_head[name].append(labels[name].float().cpu().numpy())
            processed_rows += len(rows)
            if processed_rows >= next_progress or processed_rows == total_rows:
                print(
                    json.dumps(
                        {
                            "Stage": stage,
                            "ProcessedRows": processed_rows,
                            "TotalRows": total_rows,
                            "ProgressPercent": round(
                                processed_rows / max(1, total_rows) * 100, 1
                            ),
                        }
                    ),
                    flush=True,
                )
                next_progress = processed_rows + progress_interval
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
            mask = np.isfinite(target) & np.isfinite(prediction)
            if mask.sum() < 2:
                continue
            binary_targets = (target[mask] >= 0.5).astype(np.int8)
            if np.unique(binary_targets).size < 2:
                continue
            scores.append(float(roc_auc_score(binary_targets, prediction[mask])))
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
    train_path,
    validation_path,
    output_root,
    device,
    epochs,
    batch_size,
    accumulation_steps,
    max_train_rows,
    max_validation_rows,
    max_training_minutes,
):
    model.to(device)
    output_root.mkdir(parents=True, exist_ok=True)
    training_rows = CountRows(train_path, max_train_rows)
    if training_rows == 0:
        raise ValueError("the training split contains no rows")
    steps_per_epoch = math.ceil(training_rows / batch_size / accumulation_steps)
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = MakeScheduler(optimizer, steps_per_epoch * epochs)
    use_bfloat16 = torch.cuda.is_bf16_supported()
    use_float16 = not use_bfloat16
    gradient_scaler = torch.cuda.amp.GradScaler(enabled=use_float16)
    best_auc = float("-inf")
    patience = 2
    stale_epochs = 0
    optimizer_steps = 0
    training_started = time.perf_counter()
    time_limit_seconds = max_training_minutes * 60
    rows_processed = 0

    for epoch in range(epochs):
        if time_limit_seconds and time.perf_counter() - training_started >= time_limit_seconds:
            break
        print(f"Epoch {epoch + 1}/{epochs}: training.", flush=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batch_count = 0
        epoch_started = time.perf_counter()
        time_limit_reached = False
        for batch_index, rows in enumerate(
            ReadBatches(
                train_path,
                batch_size,
                shuffle=True,
                max_rows=max_train_rows,
            )
        ):
            if (
                time_limit_seconds
                and time.perf_counter() - training_started >= time_limit_seconds
            ):
                time_limit_reached = True
                break
            inputs, labels = BuildBatch(rows, device)
            rows_processed += len(rows)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.bfloat16 if use_bfloat16 else torch.float16,
            ):
                outputs = model(**inputs)
                losses = model.compute_loss(outputs, labels)
                loss = losses["Loss"] / accumulation_steps
            gradient_scaler.scale(loss).backward()
            running_loss += float(losses["Loss"].detach().float().cpu())
            batch_count += 1
            if (batch_index + 1) % accumulation_steps == 0:
                gradient_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                previous_scale = gradient_scaler.get_scale()
                gradient_scaler.step(optimizer)
                gradient_scaler.update()
                if gradient_scaler.get_scale() >= previous_scale:
                    scheduler.step()
                    optimizer_steps += 1
                optimizer.zero_grad(set_to_none=True)
            if (batch_index + 1) % 100 == 0:
                elapsed = time.perf_counter() - epoch_started
                total_batches = math.ceil(training_rows / batch_size)
                seconds_per_batch = elapsed / max(1, batch_index + 1)
                remaining_seconds = seconds_per_batch * max(
                    0, total_batches - batch_index - 1
                )
                print(
                    json.dumps(
                        {
                            "Epoch": epoch + 1,
                            "Batch": batch_index + 1,
                            "EstimatedBatches": total_batches,
                            "ElapsedSeconds": round(elapsed, 1),
                            "EstimatedEpochSecondsRemaining": round(
                                remaining_seconds, 1
                            ),
                        }
                    ),
                    flush=True,
                )

        if batch_count % accumulation_steps:
            gradient_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            previous_scale = gradient_scaler.get_scale()
            gradient_scaler.step(optimizer)
            gradient_scaler.update()
            if gradient_scaler.get_scale() >= previous_scale:
                scheduler.step()
                optimizer_steps += 1
            optimizer.zero_grad(set_to_none=True)

        if batch_count == 0:
            break
        validation_outputs, validation_labels = CollectValidation(
            model,
            validation_path,
            device,
            batch_size,
            max_rows=max_validation_rows,
            stage=f"Epoch {epoch + 1} validation",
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
                    "EpochElapsedSeconds": round(time.perf_counter() - epoch_started, 1),
                    "TimeLimitReached": time_limit_reached,
                }
            ),
            flush=True,
        )
        if validation_auc > best_auc:
            best_auc = validation_auc
            stale_epochs = 0
            torch.save(model.state_dict(), output_root / "pytorch_model.pt")
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
        if time_limit_reached:
            break

    if not (output_root / "pytorch_model.pt").is_file():
        raise RuntimeError("training finished without saving a best checkpoint")
    model.load_state_dict(
        torch.load(output_root / "pytorch_model.pt", map_location=device, weights_only=True)
    )
    training_summary = {
        "RequestedEpochs": epochs,
        "MaxTrainRowsPerEpoch": max_train_rows or None,
        "MaxValidationRows": max_validation_rows or None,
        "RowsProcessed": rows_processed,
        "OptimizerSteps": optimizer_steps,
        "ElapsedSeconds": round(time.perf_counter() - training_started, 1),
        "MaxTrainingMinutes": max_training_minutes or None,
    }
    return model, best_auc, training_summary


def CalibrateAndExport(
    model,
    validation_path,
    output_root,
    device,
    batch_size,
    max_validation_rows,
):
    from onnxruntime import InferenceSession
    from CARE.Calibration import FitTemperature, SupportedCategoryNames
    print("Collecting calibration validation logits.", flush=True)
    validation_logits, validation_labels = CollectValidation(
        model,
        validation_path,
        device,
        batch_size,
        max_rows=max_validation_rows,
        stage="Calibration validation",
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
    print("Fitting per-head probability calibration.", flush=True)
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
                "ModelVersion": "CARE-Model-v2.0-char-gru-fp32",
                "Architecture": "CharacterNgramBiGRU",
                "WordVocabularySize": 32768,
                "CharacterVocabularySize": 65536,
                "CharacterNgramLimit": 16,
                "Categories": list(CategoryNames),
                "SupportedCategories": list(SupportedCategoryNames),
                "MaxMessageLength": MaxMessageLength,
                "MaxContextLength": MaxContextLength,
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

        def forward(
            self,
            message_word_ids,
            message_character_ids,
            context_word_ids,
            context_character_ids,
        ):
            outputs = self.WrappedModel(
                message_word_ids,
                message_character_ids,
                context_word_ids,
                context_character_ids,
            )
            return tuple(outputs[name] for name in HeadNames)

    model.eval()
    export_model = ExportWrapper(model).eval()
    sample_rows = next(
        ReadBatches(validation_path, 1, shuffle=False)
    )
    sample_inputs, _ = BuildBatch(sample_rows, device)
    model_path = output_root / "model.onnx"
    input_names = list(sample_inputs)
    output_names = list(HeadNames)
    dynamic_axes = {
        "message_word_ids": {0: "batch", 1: "message_length"},
        "message_character_ids": {0: "batch", 1: "message_length"},
        "context_word_ids": {0: "batch", 1: "context_length"},
        "context_character_ids": {0: "batch", 1: "context_length"},
        **{name: {0: "batch"} for name in HeadNames},
    }
    print("Exporting fp32 ONNX model.", flush=True)
    torch.onnx.export(
        export_model,
        tuple(sample_inputs[name] for name in input_names),
        model_path,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        opset_version=17,
        dynamo=False,
    )

    cpu_session = InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    print("Checking PyTorch/ONNX parity.", flush=True)
    torch_outputs = export_model(
        *(sample_inputs[name] for name in input_names)
    )
    numpy_inputs = {
        name: value.detach().cpu().numpy()
        for name, value in sample_inputs.items()
    }
    onnx_outputs = cpu_session.run(output_names, numpy_inputs)
    differences = {}
    for name, torch_output, onnx_output in zip(HeadNames, torch_outputs, onnx_outputs):
        torch_array = torch_output.detach().cpu().numpy()
        np.testing.assert_allclose(
            torch_array, onnx_output, rtol=1e-3, atol=1e-4, err_msg=name
        )
        differences[name] = float(np.max(np.abs(torch_array - onnx_output)))
    print("ONNX parity smoke test passed:", differences)
    return temperatures


def WriteBaselineStatus(output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "Baselines.json").write_text(
        json.dumps(
            {
                "Status": "not_run",
                "Detail": "This training recipe does not download external pretrained models.",
                "Models": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def Main():
    parser = argparse.ArgumentParser(
        description="Train and export the compact CARE BiGRU on a CUDA GPU."
    )
    parser.add_argument("--data-root", type=Path, default=DefaultDataRoot)
    parser.add_argument("--output-root", type=Path, default=DefaultOutputRoot)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--max-train-rows", type=int, default=0)
    parser.add_argument("--max-validation-rows", type=int, default=0)
    parser.add_argument("--max-training-minutes", type=float, default=0)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1:
        parser.error("epochs, batch-size, and gradient-accumulation must be positive")
    if (
        args.max_train_rows < 0
        or args.max_validation_rows < 0
        or not math.isfinite(args.max_training_minutes)
        or args.max_training_minutes < 0
    ):
        parser.error("training limits must be zero (unlimited) or positive")

    if not torch.cuda.is_available():
        WriteBaselineStatus(args.output_root)
        print(
            "Training/export skipped: this interpreter has no CUDA GPU. No model "
            "weights or evaluation claims were created."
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
    if CountRows(validation_path, args.max_validation_rows) == 0:
        raise ValueError("the validation split contains no rows")

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    sys.path.insert(0, str(Root / "Packages" / "Python"))
    from CARE.Model import CAREModel

    model = CAREModel(category_count=len(CategoryNames))
    device = torch.device("cuda")
    model, best_auc, training_summary = TrainModel(
        model,
        train_path,
        validation_path,
        args.output_root,
        device,
        args.epochs,
        args.batch_size,
        args.gradient_accumulation,
        args.max_train_rows,
        args.max_validation_rows,
        args.max_training_minutes,
    )
    temperatures = CalibrateAndExport(
        model,
        validation_path,
        args.output_root,
        device,
        args.batch_size,
        args.max_validation_rows,
    )
    training_summary["BestValidationMacroAUC"] = best_auc
    (args.output_root / "Training-Run.json").write_text(
        json.dumps(training_summary, indent=2),
        encoding="utf-8",
    )
    WriteBaselineStatus(args.output_root)
    print(
        json.dumps(
            {
                "BestValidationMacroAUC": best_auc,
                "TrainingSummary": training_summary,
                "Temperatures": temperatures,
                "Checkpoint": str(args.output_root),
                "TestData": str(test_path),
                "MaxTrainRows": args.max_train_rows or None,
                "MaxValidationRows": args.max_validation_rows or None,
                "MaxTrainingMinutes": args.max_training_minutes or None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    Main()
