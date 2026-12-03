#!/usr/bin/env python3
"""Train, freeze, and evaluate the Phase78 pure-PD Direct-MLP baseline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

from common import (  # noqa: E402
    environment_record,
    load_json,
    refresh_manifest,
    run_git,
    sha256,
    utc_now,
    validate_result_tree,
    verify_pinned_inputs,
    write_json,
)


METHODS = ("h0", "h0_plus_dnn_residual", "direct_gbdt", "direct_mlp")
IDS = (
    "profile_id",
    "split_role",
    "source",
    "segment",
    "source_split",
    "window_id",
    "cutoff_ms",
    "model",
)


def load_frozen_module(name: str, source: Path, expected_sha256: str):
    if sha256(source) != expected_sha256:
        raise RuntimeError(f"frozen source hash mismatch: {source}")
    module_spec = importlib.util.spec_from_file_location(name, source)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError(f"cannot load frozen source: {source}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def workflow_digest() -> dict[str, str]:
    names = (
        "experiment.json",
        "README_CN.md",
        "expected_outputs.json",
        "run.py",
        "verify.py",
    )
    return {
        name: sha256(HERE / name)
        for name in names
        if (HERE / name).is_file()
    }


def key(row: dict[str, Any]) -> tuple[str, str]:
    return str(row["profile_id"]), str(row["model"])


def predict_ensemble(
    mlp,
    gbdt,
    models: list[dict[str, Any]],
    x: np.ndarray,
    transform: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    calls = np.zeros((len(x), 12), dtype=np.float64)
    logical = np.zeros((len(x), 12), dtype=np.float64)
    for model in models:
        encoded = mlp.predict_encoded(model, x, transform)
        model_calls, model_bytes = gbdt.decode_histograms(encoded)
        calls += model_calls
        logical += model_bytes
    return calls / len(models), logical / len(models)


def train_candidate(
    mlp,
    gbdt,
    config: dict[str, Any],
    seeds: list[int],
    x_train: np.ndarray,
    encoded_train: np.ndarray,
    x_validation: np.ndarray,
    encoded_validation: np.ndarray,
    validation_calls: np.ndarray,
    validation_bytes: np.ndarray,
    feature_names: list[str],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    transform = mlp.fit_transform(x_train, encoded_train, feature_names)
    normalized_train_x = mlp.transform_inputs(x_train, transform)
    normalized_train_y = mlp.transform_targets(encoded_train, transform)
    normalized_validation_x = mlp.transform_inputs(x_validation, transform)
    normalized_validation_y = mlp.transform_targets(encoded_validation, transform)
    models = []
    audits = []
    for seed in seeds:
        model, audit = mlp.fit_model(
            normalized_train_x,
            normalized_train_y,
            config,
            seed,
            validation=(normalized_validation_x, normalized_validation_y),
        )
        models.append(model)
        audits.append({"seed": seed, **audit})
        print(
            json.dumps(
                {
                    "event": "candidate_seed_completed",
                    "candidate_id": config["candidate_id"],
                    "seed": seed,
                    **audit,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    predicted_calls, predicted_bytes = predict_ensemble(
        mlp, gbdt, models, x_validation, transform
    )
    metric = gbdt.metric_bundle(
        predicted_calls,
        predicted_bytes,
        validation_calls,
        validation_bytes,
    )
    calls_wape = float(metric["calls_histogram_wape"])
    bytes_wape = float(metric["bytes_histogram_wape"])
    return {
        "calls_histogram_wape": calls_wape,
        "bytes_histogram_wape": bytes_wape,
        "selection_score": 0.5 * (calls_wape + bytes_wape),
    }, audits


def prediction_rows(
    features: list[dict[str, str]],
    calls: np.ndarray,
    logical: np.ndarray,
    candidate_id: str,
) -> list[dict[str, Any]]:
    output = []
    for row, call_histogram, byte_histogram in zip(features, calls, logical):
        output.append(
            {
                **{name: row[name] for name in IDS},
                "method": "direct_mlp",
                "selected_candidate_id": candidate_id,
                "predicted_total_calls_per_1000": float(call_histogram.sum()),
                "predicted_total_logical_bytes_per_1000": float(byte_histogram.sum()),
                **{
                    f"predicted_calls_bin_{index:02d}": float(call_histogram[index])
                    for index in range(12)
                },
                **{
                    f"predicted_logical_bytes_bin_{index:02d}": float(
                        byte_histogram[index]
                    )
                    for index in range(12)
                },
            }
        )
    return output


def predicted_arrays(
    rows: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    calls = np.asarray(
        [
            [float(row[f"predicted_calls_bin_{index:02d}"]) for index in range(12)]
            for row in rows
        ],
        dtype=np.float64,
    )
    logical = np.asarray(
        [
            [
                float(row[f"predicted_logical_bytes_bin_{index:02d}"])
                for index in range(12)
            ]
            for row in rows
        ],
        dtype=np.float64,
    )
    if calls.shape != (len(rows), 12) or logical.shape != (len(rows), 12):
        raise RuntimeError("unexpected prediction shape")
    return calls, logical


def aligned_method_arrays(
    features: list[dict[str, str]],
    rows_by_method: dict[str, list[dict[str, Any]]],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    ordered_keys = [key(row) for row in features]
    output = {}
    for method, rows in rows_by_method.items():
        mapping = {key(row): row for row in rows}
        if set(mapping) != set(ordered_keys) or len(mapping) != len(rows):
            raise RuntimeError(f"prediction alignment mismatch: {method}")
        output[method] = predicted_arrays([mapping[value] for value in ordered_keys])
    return output


def evaluate(
    gbdt,
    features: list[dict[str, str]],
    targets: list[dict[str, str]],
    methods: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    ordered_keys = [key(row) for row in features]
    target_by_key = {key(row): row for row in targets}
    if set(target_by_key) != set(ordered_keys) or len(target_by_key) != len(targets):
        raise RuntimeError("target alignment mismatch")
    ordered_targets = [target_by_key[value] for value in ordered_keys]
    target_calls, target_bytes = gbdt.histogram_arrays(ordered_targets, "target")
    aggregate = [
        {
            "method": method,
            **gbdt.metric_bundle(
                methods[method][0],
                methods[method][1],
                target_calls,
                target_bytes,
            ),
        }
        for method in METHODS
    ]
    model_metrics = {}
    for model_name in sorted({row["model"] for row in features}):
        indices = np.asarray(
            [index for index, row in enumerate(features) if row["model"] == model_name],
            dtype=int,
        )
        model_metrics[model_name] = {
            method: gbdt.metric_bundle(
                methods[method][0][indices],
                methods[method][1][indices],
                target_calls[indices],
                target_bytes[indices],
            )
            for method in METHODS
        }
    segment_metrics = {}
    for segment in sorted({row["segment"] for row in features}):
        indices = np.asarray(
            [index for index, row in enumerate(features) if row["segment"] == segment],
            dtype=int,
        )
        segment_metrics[segment] = {
            method: gbdt.metric_bundle(
                methods[method][0][indices],
                methods[method][1][indices],
                target_calls[indices],
                target_bytes[indices],
            )
            for method in METHODS
        }
    per_bin = []
    for method in METHODS:
        for kind, predicted, target in (
            ("calls", methods[method][0], target_calls),
            ("logical_bytes", methods[method][1], target_bytes),
        ):
            for index in range(12):
                absolute_error = float(
                    np.abs(predicted[:, index] - target[:, index]).sum()
                )
                target_sum = float(target[:, index].sum())
                per_bin.append(
                    {
                        "method": method,
                        "kind": kind,
                        "bin": index,
                        "predicted_sum": float(predicted[:, index].sum()),
                        "target_sum": target_sum,
                        "absolute_error_sum": absolute_error,
                        "wape": absolute_error / max(target_sum, 1e-12),
                    }
                )
    per_unit = []
    for method in METHODS:
        predicted_calls, predicted_bytes = methods[method]
        for index, row in enumerate(features):
            per_unit.append(
                {
                    "profile_id": row["profile_id"],
                    "model": row["model"],
                    "segment": row["segment"],
                    "method": method,
                    **gbdt.metric_bundle(
                        predicted_calls[index : index + 1],
                        predicted_bytes[index : index + 1],
                        target_calls[index : index + 1],
                        target_bytes[index : index + 1],
                    ),
                }
            )
    return {
        "aggregate": aggregate,
        "models": model_metrics,
        "segments": segment_metrics,
        "per_bin": per_bin,
        "per_unit": per_unit,
    }


def scientific_outcome(
    aggregate: list[dict[str, Any]],
) -> tuple[str, dict[str, bool]]:
    metrics = {row["method"]: row for row in aggregate}
    keys = ("calls_histogram_wape", "bytes_histogram_wape")
    comparisons = {
        "direct_mlp_beats_direct_gbdt_on_both": all(
            float(metrics["direct_mlp"][name])
            < float(metrics["direct_gbdt"][name])
            for name in keys
        ),
        "direct_mlp_beats_h0_dnn_on_both": all(
            float(metrics["direct_mlp"][name])
            < float(metrics["h0_plus_dnn_residual"][name])
            for name in keys
        ),
        "h0_dnn_beats_direct_mlp_on_both": all(
            float(metrics["h0_plus_dnn_residual"][name])
            < float(metrics["direct_mlp"][name])
            for name in keys
        ),
    }
    if comparisons["direct_mlp_beats_h0_dnn_on_both"]:
        outcome = "TARGET_OPEN_PD_DIRECT_MLP_BEATS_H0_DNN"
    elif comparisons["direct_mlp_beats_direct_gbdt_on_both"]:
        outcome = "TARGET_OPEN_PD_DIRECT_MLP_BEATS_DIRECT_GBDT_NOT_H0_DNN"
    else:
        outcome = "TARGET_OPEN_PD_DIRECT_MLP_DOES_NOT_BEAT_DIRECT_GBDT_ON_BOTH"
    return outcome, comparisons


def run(output: Path) -> dict[str, Any]:
    started = time.perf_counter()
    spec = load_json(HERE / "experiment.json")
    if output.exists():
        raise RuntimeError(f"refuse overwrite: {output}")
    if run_git(["rev-parse", "HEAD"]) != spec["workflow_base_head"]:
        raise RuntimeError("repository HEAD differs from Phase78 contract base")
    pins = verify_pinned_inputs(spec)
    frozen = spec["frozen_sources"]
    mlp = load_frozen_module(
        "phase76_frozen_mlp_for_pd",
        ROOT / frozen["phase76_mlp"]["path"],
        frozen["phase76_mlp"]["sha256"],
    )
    gbdt = load_frozen_module(
        "phase73_frozen_gbdt_for_pd_mlp",
        ROOT / frozen["phase73_gbdt"]["path"],
        frozen["phase73_gbdt"]["sha256"],
    )
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}
    counts = spec["expected_counts"]

    examples = gbdt.read_csv_gz(paths["phase48_examples"])
    features = gbdt.read_csv_gz(paths["phase49_features"])
    if len(examples) != counts["phase48_rows"]:
        raise RuntimeError("Phase48 row count mismatch")
    if len(features) != counts["phase49_feature_rows"]:
        raise RuntimeError("Phase49 row count mismatch")
    if Counter(row["split_role"] for row in examples) != Counter(
        {
            "expanded_train": counts["phase48_train_rows"],
            "expanded_validation": counts["phase48_validation_rows"],
        }
    ):
        raise RuntimeError("Phase48 split mismatch")
    if len({row["profile_id"] for row in examples}) != counts["phase48_profiles"]:
        raise RuntimeError("Phase48 profile count mismatch")
    if len({row["profile_id"] for row in features}) != counts["phase49_profiles"]:
        raise RuntimeError("Phase49 profile count mismatch")
    if len({row["model"] for row in examples + features}) != counts["models"]:
        raise RuntimeError("model inventory mismatch")

    train_rows = [row for row in examples if row["split_role"] == "expanded_train"]
    validation_rows = [
        row for row in examples if row["split_role"] == "expanded_validation"
    ]
    feature_names = gbdt.direct_feature_names(train_rows)
    if any(name not in features[0] for name in feature_names):
        raise RuntimeError("feature schema mismatch")
    x_train = gbdt.feature_matrix(train_rows, feature_names)
    x_validation = gbdt.feature_matrix(validation_rows, feature_names)
    x_all = gbdt.feature_matrix(examples, feature_names)
    blind_x = gbdt.feature_matrix(features, feature_names)
    train_calls, train_bytes = gbdt.histogram_arrays(train_rows, "target")
    validation_calls, validation_bytes = gbdt.histogram_arrays(
        validation_rows, "target"
    )
    all_calls, all_bytes = gbdt.histogram_arrays(examples, "target")
    encoded_train = gbdt.encode_histograms(train_calls, train_bytes)
    encoded_validation = gbdt.encode_histograms(
        validation_calls, validation_bytes
    )
    encoded_all = gbdt.encode_histograms(all_calls, all_bytes)
    seeds = [int(value) for value in spec["selection"]["seeds"]]

    output.mkdir(parents=True)
    for name in ("contracts", "checkpoints", "predictions", "analysis", "audit", "logs"):
        (output / name).mkdir()
    write_json(output / "contracts/experiment.json", spec)
    write_json(
        output / "audit/input_freeze.json",
        {
            "schema_version": "phase78-input-freeze-v1",
            "status": "PASS",
            "base_repository_head": run_git(["rev-parse", "HEAD"]),
            "workflow_files_sha256": workflow_digest(),
            "pinned_inputs": pins,
            "phase48_rows": len(examples),
            "phase49_rows": len(features),
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "h0_inputs": 0,
            "phase50_target_values_loaded": False,
        },
    )

    candidate_rows = []
    candidate_audits: dict[str, list[dict[str, Any]]] = {}
    for candidate in spec["selection"]["candidates"]:
        candidate_started = time.perf_counter()
        print(
            json.dumps(
                {
                    "event": "candidate_started",
                    "candidate_id": candidate["candidate_id"],
                    "completed_candidates": len(candidate_rows),
                    "total_candidates": len(spec["selection"]["candidates"]),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        metric, audits = train_candidate(
            mlp,
            gbdt,
            candidate,
            seeds,
            x_train,
            encoded_train,
            x_validation,
            encoded_validation,
            validation_calls,
            validation_bytes,
            feature_names,
        )
        candidate_audits[candidate["candidate_id"]] = audits
        candidate_rows.append(
            {
                **candidate,
                "best_epochs_json": json.dumps(
                    [int(audit["best_epoch"]) for audit in audits],
                    separators=(",", ":"),
                ),
                **metric,
                "elapsed_seconds": time.perf_counter() - candidate_started,
            }
        )
        print(
            json.dumps(
                {"event": "candidate_completed", **candidate_rows[-1]},
                ensure_ascii=False,
            ),
            flush=True,
        )
    selected_row = min(
        candidate_rows,
        key=lambda row: (
            row["selection_score"],
            row["width"],
            row["depth"],
            row["candidate_id"],
        ),
    )
    for row in candidate_rows:
        row["selected"] = row["candidate_id"] == selected_row["candidate_id"]
    selected = next(
        candidate
        for candidate in spec["selection"]["candidates"]
        if candidate["candidate_id"] == selected_row["candidate_id"]
    )
    selected_audits = candidate_audits[selected["candidate_id"]]
    selected_epochs = int(
        np.clip(
            round(
                statistics.median(
                    int(audit["best_epoch"]) for audit in selected_audits
                )
            ),
            1,
            int(selected["max_epochs"]),
        )
    )
    print(
        json.dumps(
            {
                "event": "selected_candidate_refit_started",
                "candidate_id": selected["candidate_id"],
                "selected_epochs": selected_epochs,
                "final_models": len(seeds),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    final_transform = mlp.fit_transform(x_all, encoded_all, feature_names)
    normalized_x = mlp.transform_inputs(x_all, final_transform)
    normalized_y = mlp.transform_targets(encoded_all, final_transform)
    final_models = []
    final_audits = []
    for seed in seeds:
        model, audit = mlp.fit_model(
            normalized_x,
            normalized_y,
            selected,
            seed,
            fixed_epochs=selected_epochs,
        )
        final_models.append(model)
        final_audits.append({"seed": seed, **audit})
        print(
            json.dumps(
                {"event": "final_model_completed", "seed": seed, **audit},
                ensure_ascii=False,
            ),
            flush=True,
        )
    blind_calls, blind_bytes = predict_ensemble(
        mlp, gbdt, final_models, blind_x, final_transform
    )
    checkpoint = {
        "schema_version": "phase78-pd-direct-mlp-ensemble-v1",
        "feature_names": feature_names,
        "transform": final_transform,
        "selected_candidate": selected,
        "selected_epochs": selected_epochs,
        "seeds": seeds,
        "ensemble_rule": spec["selection"]["blind_prediction_ensemble"],
        "pd_bin_edges_bytes": spec["target_contract"]["pd_bin_edges_bytes"],
        "models": [mlp.model_to_json(model) for model in final_models],
        "h0_inputs": 0,
        "pseudo_requests": 0,
        "teacher_calls": 0,
    }
    checkpoint_path = output / "checkpoints/pd_direct_mlp_ensemble.json.gz"
    gbdt.write_json_gz(checkpoint_path, checkpoint)
    direct_rows = prediction_rows(
        features, blind_calls, blind_bytes, selected["candidate_id"]
    )
    prediction_path = output / "predictions/phase50_pd_direct_mlp_predictions.csv.gz"
    gbdt.write_csv_gz(prediction_path, direct_rows)
    gbdt.write_csv(output / "analysis/candidate_validation.csv", candidate_rows)
    write_json(
        output / "audit/training.json",
        {
            "schema_version": "phase78-training-audit-v1",
            "selected_candidate": selected,
            "selected_epochs": selected_epochs,
            "candidate_rows_without_elapsed": [
                {key: value for key, value in row.items() if key != "elapsed_seconds"}
                for row in candidate_rows
            ],
            "candidate_seed_audits": candidate_audits,
            "final_model_audits": final_audits,
            "seeds": seeds,
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "h0_inputs": 0,
            "phase50_labels_loaded_during_selection_or_prediction": False,
        },
    )
    prediction_freeze = {
        "schema_version": "phase78-prediction-freeze-v1",
        "created_at_utc": utc_now(),
        "checkpoint_sha256": sha256(checkpoint_path),
        "prediction_sha256": sha256(prediction_path),
        "prediction_rows": len(direct_rows),
        "prediction_keys_sha256": hashlib.sha256(
            "\n".join(
                sorted(f"{row['profile_id']}\t{row['model']}" for row in direct_rows)
            ).encode()
        ).hexdigest(),
        "phase50_target_values_loaded": False,
    }
    write_json(output / "audit/prediction_freeze.json", prediction_freeze)

    # Target-open scoring begins only after the Direct-MLP checkpoint and predictions are frozen.
    frozen_predictions = gbdt.read_csv_gz(paths["phase49_predictions"])
    gbdt_rows = gbdt.read_csv_gz(paths["phase73_pd_direct_gbdt_predictions"])
    targets = gbdt.read_csv_gz(paths["phase50_targets"])
    rows_by_method = {
        "h0": [row for row in frozen_predictions if row["method"] == "h0"],
        "h0_plus_dnn_residual": [
            row
            for row in frozen_predictions
            if row["method"] == "h0_plus_dnn_residual"
        ],
        "direct_gbdt": gbdt_rows,
        "direct_mlp": direct_rows,
    }
    for method, rows in rows_by_method.items():
        count_key = {
            "h0": "h0_rows",
            "h0_plus_dnn_residual": "h0_dnn_rows",
            "direct_gbdt": "direct_gbdt_rows",
            "direct_mlp": "direct_mlp_rows",
        }[method]
        if len(rows) != counts[count_key]:
            raise RuntimeError(f"method row count mismatch: {method}")
    method_arrays = aligned_method_arrays(features, rows_by_method)
    result = evaluate(gbdt, features, targets, method_arrays)
    if len(result["per_bin"]) != counts["per_bin_rows"]:
        raise RuntimeError("per-bin row count mismatch")
    if len(result["per_unit"]) != counts["per_unit_rows"]:
        raise RuntimeError("per-unit row count mismatch")
    outcome, comparisons = scientific_outcome(result["aggregate"])
    gbdt.write_csv(output / "analysis/aggregate_metrics.csv", result["aggregate"])
    gbdt.write_csv(output / "analysis/per_bin_metrics.csv", result["per_bin"])
    gbdt.write_csv_gz(output / "analysis/per_unit_metrics.csv.gz", result["per_unit"])
    write_json(output / "analysis/model_metrics.json", result["models"])
    write_json(output / "analysis/segment_metrics.json", result["segments"])
    overall = {row["method"]: row for row in result["aggregate"]}
    mlp_overall = overall["direct_mlp"]
    summary = {
        "schema_version": "phase78-pd-direct-mlp-baseline-result-v1",
        "status": "PASS",
        "scientific_outcome": outcome,
        "comparisons": comparisons,
        "completed_at_utc": utc_now(),
        "base_repository_head": run_git(["rev-parse", "HEAD"]),
        "benchmark_classification": spec["benchmark_classification"],
        "selected_candidate": selected,
        "selected_epochs": selected_epochs,
        "counts": {
            **counts,
            "selected_features": len(feature_names),
        },
        "headline": {
            method: {
                "calls_histogram_wape": overall[method]["calls_histogram_wape"],
                "bytes_histogram_wape": overall[method]["bytes_histogram_wape"],
            }
            for method in METHODS
        },
        "overall_metrics": overall,
        "training_scope": {
            "phase48_only_for_selection_and_refit": True,
            "phase50_labels_loaded_after_prediction_freeze": True,
            "prediction_freeze_sha256": prediction_freeze["prediction_sha256"],
        },
        "execution": {
            "gpu_used": False,
            "network_used_during_experiment": False,
            "raw_used": False,
            "teacher_executed": False,
            "pseudo_requests_constructed": False,
            "h0_used_as_direct_input": False,
            "elapsed_seconds": time.perf_counter() - started,
        },
    }
    write_json(output / "summary.json", summary)
    write_json(
        output / "audit/environment.json",
        {
            **environment_record(),
            "numpy": np.__version__,
            "gpu_used": False,
            "network_used_during_experiment": False,
            "raw_used": False,
            "teacher_executed": False,
            "pseudo_requests_constructed": False,
            "h0_used_as_direct_input": False,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
    )
    (output / "README.md").write_text(
        "# Phase78：纯PD Direct-MLP baseline\n\n"
        f"状态：`PASS`；科学结果：`{outcome}`。"
        "Direct-MLP与冻结的Direct-GBDT、H0+DNN在相同1800条Phase50样本上比较。"
        f"原始12桶Direct-MLP calls/bytes histogram WAPE为"
        f"{float(mlp_overall['calls_histogram_wape']):.2%}/"
        f"{float(mlp_overall['bytes_histogram_wape']):.2%}。\n",
        encoding="utf-8",
    )
    (output / "logs/runtime.log").write_text(
        f"completed={utc_now()}\n"
        f"selected={selected['candidate_id']} epochs={selected_epochs} features={len(feature_names)} models={len(final_models)}\n"
        f"outcome={outcome}\n"
        f"direct_mlp_calls_histogram_wape={float(mlp_overall['calls_histogram_wape']):.12f} "
        f"direct_mlp_bytes_histogram_wape={float(mlp_overall['bytes_histogram_wape']):.12f}\n"
        "gpu=false network_during_experiment=false raw=false teacher=false pseudo=false h0_input=false fresh_blind=false\n",
        encoding="utf-8",
    )
    (output / "DONE").write_text("PASS\n", encoding="utf-8")
    refresh_manifest(output)
    tree = validate_result_tree(output)
    if not tree["ok"]:
        raise RuntimeError(tree)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiment-results/phase78_pd_direct_mlp_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
