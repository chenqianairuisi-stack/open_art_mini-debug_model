"""对每张图像和每个类别进行穷举的三 ROI、五尺度验证。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

import person_train as training


SCALES = (0.70, 0.82, 1.0, 1.18, 1.35)
MAX_MODEL_BYTES = 600 * 1024
MINIMUM_CONFIDENCE = 0.90


def evaluate_scale(model_bytes, items, labels, image_size, scale, batch_size, audit_writer=None):
    interpreter = tf.lite.Interpreter(model_content=model_bytes, num_threads=8)
    input_detail = interpreter.get_input_details()[0]
    interpreter.resize_tensor_input(
        input_detail["index"],
        [batch_size, image_size, image_size, 3],
        strict=True,
    )
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    output_scale, output_zero = output_detail["quantization"]

    confusion = np.zeros((len(labels), len(labels)), dtype=np.int64)
    confidence_sum = np.zeros(len(labels), dtype=np.float64)
    confidence_min = np.ones(len(labels), dtype=np.float64)
    below_threshold = np.zeros(len(labels), dtype=np.int64)
    class_counts = np.zeros(len(labels), dtype=np.int64)
    roi_confusions = {
        name: np.zeros((len(labels), len(labels)), dtype=np.int64)
        for name, _ in training.RUNTIME_ROIS
    }
    errors = []
    started = time.perf_counter()

    expanded_items = [
        (path, target, roi_name, roi)
        for path, target in items
        for roi_name, roi in training.RUNTIME_ROIS
    ]
    for start in range(0, len(expanded_items), batch_size):
        batch_items = expanded_items[start : start + batch_size]
        batch = np.zeros((batch_size, image_size, image_size, 3), dtype=np.uint8)
        targets = np.empty(len(batch_items), dtype=np.int64)
        for index, (path, target, _, roi) in enumerate(batch_items):
            batch[index] = training.resize_image(path, image_size, scale, roi)
            targets[index] = target

        interpreter.set_tensor(input_detail["index"], batch)
        interpreter.invoke()
        raw = interpreter.get_tensor(output_detail["index"])[: len(batch_items)]
        probabilities = (raw.astype(np.float32) - output_zero) * output_scale
        predictions = probabilities.argmax(axis=1)
        top_confidences = probabilities[np.arange(len(batch_items)), predictions]

        np.add.at(confusion, (targets, predictions), 1)
        np.add.at(class_counts, targets, 1)
        np.add.at(confidence_sum, targets, top_confidences)
        for item, prediction in zip(batch_items, predictions):
            _, target, roi_name, _ = item
            roi_confusions[roi_name][target, int(prediction)] += 1
        for class_index in range(len(labels)):
            class_mask = targets == class_index
            if class_mask.any():
                confidence_min[class_index] = min(
                    confidence_min[class_index],
                    float(top_confidences[class_mask].min()),
                )
                below_threshold[class_index] += int(
                    (top_confidences[class_mask] < MINIMUM_CONFIDENCE).sum()
                )
        for index, ((path, target, roi_name, roi), prediction) in enumerate(
            zip(batch_items, predictions)
        ):
            if audit_writer is not None:
                audit_writer.writerow([
                    scale,
                    roi_name,
                    ",".join(str(value) for value in roi),
                    str(path),
                    target,
                    labels[target],
                    int(prediction),
                    labels[int(prediction)],
                    float(top_confidences[index]),
                    float(probabilities[index, target]),
                    int(prediction) == target,
                    float(top_confidences[index]) >= MINIMUM_CONFIDENCE,
                ])
            if int(prediction) != target:
                errors.append(
                    {
                        "path": str(path),
                        "roi_name": roi_name,
                        "roi": list(roi),
                        "true_index": target,
                        "true_label": labels[target],
                        "predicted_index": int(prediction),
                        "predicted_label": labels[int(prediction)],
                        "top1_confidence": float(top_confidences[index]),
                        "true_class_confidence": float(probabilities[index, target]),
                    }
                )

    correct_by_class = np.diag(confusion)
    per_class = {}
    for index, label in enumerate(labels):
        count = int(class_counts[index])
        correct = int(correct_by_class[index])
        per_class[label] = {
            "index": index,
            "total": count,
            "correct": correct,
            "errors": count - correct,
            "accuracy": correct / count,
            "mean_top1_confidence": float(confidence_sum[index] / count),
            "minimum_top1_confidence": float(confidence_min[index]),
            "below_0_90": int(below_threshold[index]),
        }

    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    off_diagonal = int(total - correct)
    return {
        "scale": scale,
        "total": total,
        "correct": correct,
        "errors": off_diagonal,
        "accuracy": correct / total,
        "all_pairs_separated": off_diagonal == 0,
        "all_images_at_least_0_90": int(below_threshold.sum()) == 0,
        "minimum_top1_confidence": float(confidence_min.min()),
        "below_0_90": int(below_threshold.sum()),
        "elapsed_sec": time.perf_counter() - started,
        "per_class": per_class,
        "confusion_matrix": confusion.tolist(),
        "roi_confusion_matrices": {
            name: matrix.tolist() for name, matrix in roi_confusions.items()
        },
        "misclassifications": errors,
    }


def write_pair_audits(results, labels, report_path):
    aggregate = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for scale in SCALES:
        aggregate += np.asarray(results[str(scale)]["confusion_matrix"], dtype=np.int64)

    audit_100_path = report_path.with_name("class_pair_audit_100.csv")
    audit_500_path = report_path.with_name("class_pair_audit_500_by_scale.csv")
    audit_1500_path = report_path.with_name("class_pair_audit_1500_by_roi_scale.csv")
    all_pass = True

    with audit_100_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "ActualIndex", "ActualLabel", "PredictedIndex", "PredictedLabel",
            "Count", "Expected", "Pass",
        ])
        for actual, actual_label in enumerate(labels):
            for predicted, predicted_label in enumerate(labels):
                count = int(aggregate[actual, predicted])
                expected = actual == predicted
                passed = count > 0 if expected else count == 0
                all_pass = all_pass and passed
                writer.writerow([
                    actual, actual_label, predicted, predicted_label,
                    count, expected, passed,
                ])

    with audit_500_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Scale", "ActualIndex", "ActualLabel", "PredictedIndex",
            "PredictedLabel", "Count", "Expected", "Pass",
        ])
        for scale in SCALES:
            matrix = np.asarray(results[str(scale)]["confusion_matrix"], dtype=np.int64)
            for actual, actual_label in enumerate(labels):
                for predicted, predicted_label in enumerate(labels):
                    count = int(matrix[actual, predicted])
                    expected = actual == predicted
                    passed = count > 0 if expected else count == 0
                    all_pass = all_pass and passed
                    writer.writerow([
                        scale, actual, actual_label, predicted, predicted_label,
                        count, expected, passed,
                    ])

    with audit_1500_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Scale", "RoiName", "Roi", "ActualIndex", "ActualLabel",
            "PredictedIndex", "PredictedLabel", "Count", "Expected", "Pass",
        ])
        for scale in SCALES:
            roi_matrices = results[str(scale)]["roi_confusion_matrices"]
            for roi_name, roi in training.RUNTIME_ROIS:
                matrix = np.asarray(roi_matrices[roi_name], dtype=np.int64)
                for actual, actual_label in enumerate(labels):
                    for predicted, predicted_label in enumerate(labels):
                        count = int(matrix[actual, predicted])
                        expected = actual == predicted
                        passed = count > 0 if expected else count == 0
                        all_pass = all_pass and passed
                        writer.writerow([
                            scale,
                            roi_name,
                            ",".join(str(value) for value in roi),
                            actual,
                            actual_label,
                            predicted,
                            predicted_label,
                            count,
                            expected,
                            passed,
                        ])

    return {
        "all_pass": all_pass,
        "audit_100": str(audit_100_path),
        "audit_500": str(audit_500_path),
        "audit_1500": str(audit_1500_path),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_output = Path(__file__).resolve().parent / "output" / "person_tflite_gpu_final"
    parser.add_argument("--model", default=str(default_output / "person_model.tflite"))
    parser.add_argument("--report", default=str(default_output / "full_validation.json"))
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--audit-csv", default=None)
    args = parser.parse_args()

    dataset_root = training.find_dataset(args.data_dir)
    labels, items, dataset_counts = training.list_dataset(dataset_root)
    model_path = Path(args.model).resolve()
    report_path = Path(args.report).resolve()
    audit_path = (
        Path(args.audit_csv).resolve()
        if args.audit_csv
        else report_path.with_name("per_image_audit.csv")
    )
    model_bytes = model_path.read_bytes()

    probe = tf.lite.Interpreter(model_content=model_bytes)
    input_detail = probe.get_input_details()[0]
    output_detail = probe.get_output_details()[0]
    results = {}
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", newline="", encoding="utf-8-sig") as audit_file:
        audit_writer = csv.writer(audit_file)
        audit_writer.writerow([
            "scale",
            "roi_name",
            "roi",
            "path",
            "true_index",
            "true_label",
            "predicted_index",
            "predicted_label",
            "top1_confidence",
            "true_class_confidence",
            "type_correct",
            "confidence_at_least_0_90",
        ])
        for scale in SCALES:
            print(
                f"Validating all {len(items)} images across "
                f"{len(training.RUNTIME_ROIS)} ROIs at scale {scale:.2f} ...",
                flush=True,
            )
            result = evaluate_scale(
                model_bytes,
                items,
                labels,
                args.image_size,
                scale,
                args.batch_size,
                audit_writer=audit_writer,
            )
            results[str(scale)] = result
            print(
                f"scale={scale:.2f} correct={result['correct']}/{result['total']} "
                f"errors={result['errors']} accuracy={result['accuracy']:.6f} "
                f"min_conf={result['minimum_top1_confidence']:.6f} "
                f"below_0.90={result['below_0_90']} "
                f"time={result['elapsed_sec']:.1f}s",
                flush=True,
            )

    pair_audits = write_pair_audits(results, labels, report_path)
    class_scale_pass = {
        label: all(
            results[str(scale)]["per_class"][label]["errors"] == 0
            and results[str(scale)]["per_class"][label]["below_0_90"] == 0
            for scale in SCALES
        )
        for label in labels
    }
    all_pairs_pass = (
        len(labels) == 10
        and pair_audits["all_pass"]
        and all(results[str(scale)]["all_pairs_separated"] for scale in SCALES)
    )
    all_confidence_pass = all(
        results[str(scale)]["all_images_at_least_0_90"] for scale in SCALES
    )
    report = {
        "status": (
            "success"
            if all_pairs_pass and all_confidence_pass
            else "validation_failed"
        ),
        "model": str(model_path),
        "model_size_bytes": len(model_bytes),
        "model_size_limit_bytes": MAX_MODEL_BYTES,
        "model_size_pass": len(model_bytes) <= MAX_MODEL_BYTES,
        "model_sha256": hashlib.sha256(model_bytes).hexdigest().upper(),
        "input_dtype": input_detail["dtype"].__name__,
        "output_dtype": output_detail["dtype"].__name__,
        "dataset_root": str(dataset_root),
        "dataset_total": len(items),
        "dataset_counts": dataset_counts,
        "labels": labels,
        "rois": {
            name: list(roi) for name, roi in training.RUNTIME_ROIS
        },
        "scales": list(SCALES),
        "total_inferences": len(items) * len(SCALES) * len(training.RUNTIME_ROIS),
        "per_image_audit_csv": str(audit_path),
        "class_pair_audit_100_csv": pair_audits["audit_100"],
        "class_pair_audit_500_csv": pair_audits["audit_500"],
        "class_pair_audit_1500_csv": pair_audits["audit_1500"],
        "class_scale_pass": class_scale_pass,
        "all_ten_classes_pass": all(class_scale_pass.values()),
        "all_class_pairs_pass": all_pairs_pass,
        "minimum_confidence_required": MINIMUM_CONFIDENCE,
        "all_images_confidence_pass": all_confidence_pass,
        "results": results,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "status",
        "dataset_total",
        "total_inferences",
        "class_scale_pass",
        "all_ten_classes_pass",
        "all_class_pairs_pass",
        "all_images_confidence_pass",
    )}, ensure_ascii=False, indent=2))
    if not (
        report["model_size_pass"]
        and report["input_dtype"] == "uint8"
        and report["output_dtype"] == "uint8"
        and report["all_ten_classes_pass"]
        and report["all_class_pairs_pass"]
        and report["all_images_confidence_pass"]
    ):
        raise SystemExit("Exhaustive ten-class validation failed")


if __name__ == "__main__":
    main()
