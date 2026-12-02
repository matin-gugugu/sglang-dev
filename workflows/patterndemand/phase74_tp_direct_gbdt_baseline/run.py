#!/usr/bin/env python3
"""Train, freeze, and evaluate the Phase74 TP Direct-GBDT baseline."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import math
import os
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
PATTERNDEMAND_DIR = HERE.parent
ROOT = HERE.parents[2]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(PATTERNDEMAND_DIR))
sys.path.insert(0, str(SCRIPTS))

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
METHODS = ("h0", "h0_plus_dnn_residual", "direct_gbdt")
PHASES = ("prefill", "decode")
COMMON_REFERENCE_LAUNCH_US = 5.0
COMMON_REFERENCE_BANDWIDTH_GBPS = 100.0
SIX_MODELS = (
    "deepseek-v2-lite",
    "qwen3-8b",
    "qwen3-30b-a3b",
    "llama-3.2-3b-instruct",
    "qwen2.5-14b-instruct",
    "mixtral-8x7b-instruct-v0.1",
)


def vector(row: dict[str, Any], name: str) -> np.ndarray:
    return np.asarray(json.loads(row[name]), dtype=np.float64)


def normalized_log_emd(
    predicted: np.ndarray, actual: np.ndarray, edges: np.ndarray
) -> float:
    predicted_total = max(float(predicted.sum()), 1e-12)
    actual_total = max(float(actual.sum()), 1e-12)
    predicted_cdf = np.cumsum(predicted / predicted_total)
    actual_cdf = np.cumsum(actual / actual_total)
    centers = (np.log2(edges[:-1]) + np.log2(edges[1:])) / 2
    area = float(
        np.sum(
            np.abs(predicted_cdf[:-1] - actual_cdf[:-1]) * np.diff(centers)
        )
    )
    return area / (math.log2(edges[-1]) - math.log2(edges[0]))


def histogram_tv(predicted: np.ndarray, actual: np.ndarray) -> float:
    predicted_total = max(float(predicted.sum()), 1e-12)
    actual_total = max(float(actual.sum()), 1e-12)
    return float(
        np.abs(predicted / predicted_total - actual / actual_total).sum() / 2
    )


def common_reference_cost(calls: np.ndarray, logical_bytes: np.ndarray) -> float:
    return float(
        COMMON_REFERENCE_LAUNCH_US * calls.sum()
        + logical_bytes.sum() / (COMMON_REFERENCE_BANDWIDTH_GBPS * 1e9) * 1e6
    )


def official_case_record(
    row: dict[str, Any],
    method: str,
    phase: str,
    actual_calls: np.ndarray,
    actual_bytes: np.ndarray,
    predicted_calls: np.ndarray,
    predicted_bytes: np.ndarray,
    edges: np.ndarray,
) -> dict[str, Any]:
    actual_calls_total = float(actual_calls.sum())
    predicted_calls_total = float(predicted_calls.sum())
    actual_bytes_total = float(actual_bytes.sum())
    predicted_bytes_total = float(predicted_bytes.sum())
    actual_cost = common_reference_cost(actual_calls, actual_bytes)
    predicted_cost = common_reference_cost(predicted_calls, predicted_bytes)
    tv = histogram_tv(predicted_calls, actual_calls)
    return {
        "profile_id": row["profile_id"],
        "segment": row["segment"],
        "parallel_size": row["parallel_size"],
        "policy": row["policy"],
        "method": method,
        "phase": phase,
        "actual_total_calls": actual_calls_total,
        "predicted_total_calls": predicted_calls_total,
        "calls_absolute_error": abs(predicted_calls_total - actual_calls_total),
        "calls_ape": abs(predicted_calls_total - actual_calls_total)
        / max(actual_calls_total, 1e-12),
        "actual_total_logical_bytes": actual_bytes_total,
        "predicted_total_logical_bytes": predicted_bytes_total,
        "bytes_absolute_error": abs(predicted_bytes_total - actual_bytes_total),
        "bytes_ape": abs(predicted_bytes_total - actual_bytes_total)
        / max(actual_bytes_total, 1e-12),
        "histogram_l1": 2 * tv,
        "histogram_tv": tv,
        "normalized_log_payload_emd": normalized_log_emd(
            predicted_calls, actual_calls, edges
        ),
        "actual_common_reference_cost_us": actual_cost,
        "predicted_common_reference_cost_us": predicted_cost,
        "cost_absolute_error": abs(predicted_cost - actual_cost),
        "cost_ape": abs(predicted_cost - actual_cost) / max(actual_cost, 1e-12),
    }


def official_evaluation_records(
    predictions: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    edges: np.ndarray,
) -> list[dict[str, Any]]:
    target_by_id = {row["example_id"]: row for row in targets}
    if len(target_by_id) != len(targets):
        raise RuntimeError("duplicate target ids")
    records = []
    grouped: dict[tuple[str, ...], list[tuple[Any, ...]]] = defaultdict(list)
    for prediction in predictions:
        target = target_by_id[prediction["example_id"]]
        actual_calls = vector(target, "target_calls_by_12bin_json")
        actual_bytes = vector(target, "target_logical_bytes_by_12bin_json")
        predicted_calls = vector(prediction, "predicted_calls_by_12bin_json")
        predicted_bytes = vector(
            prediction, "predicted_logical_bytes_by_12bin_json"
        )
        record = official_case_record(
            prediction,
            prediction["method"],
            prediction["phase"],
            actual_calls,
            actual_bytes,
            predicted_calls,
            predicted_bytes,
            edges,
        )
        record.update(
            {
                "example_id": prediction["example_id"],
                "source": prediction["source"],
                "model": prediction["model"],
                "parallelism": prediction["parallelism"],
            }
        )
        records.append(record)
        key = (
            prediction["profile_id"],
            prediction["model"],
            prediction["parallelism"],
            prediction["parallel_size"],
            prediction["policy"],
            prediction["method"],
        )
        grouped[key].append(
            (
                prediction,
                actual_calls,
                actual_bytes,
                predicted_calls,
                predicted_bytes,
            )
        )
    for values in grouped.values():
        if len(values) != 2 or {value[0]["phase"] for value in values} != set(PHASES):
            raise RuntimeError("configuration does not contain exactly two phases")
        values.sort(key=lambda value: value[0]["phase"])
        representative = values[0][0]
        actual_calls = sum((value[1] for value in values))
        actual_bytes = sum((value[2] for value in values))
        predicted_calls = sum((value[3] for value in values))
        predicted_bytes = sum((value[4] for value in values))
        total = official_case_record(
            representative,
            representative["method"],
            "total",
            actual_calls,
            actual_bytes,
            predicted_calls,
            predicted_bytes,
            edges,
        )
        actual_phase_calls = np.concatenate([value[1] for value in values])
        predicted_phase_calls = np.concatenate([value[3] for value in values])
        total["histogram_l1"] = float(
            np.abs(
                actual_phase_calls / max(actual_phase_calls.sum(), 1e-12)
                - predicted_phase_calls
                / max(predicted_phase_calls.sum(), 1e-12)
            ).sum()
        )
        total["histogram_tv"] = total["histogram_l1"] / 2
        total.update(
            {
                "example_id": representative["example_id"].rsplit("/", 1)[0]
                + "/total",
                "source": representative["source"],
                "model": representative["model"],
                "parallelism": representative["parallelism"],
            }
        )
        records.append(total)
    return records


def official_metric_row(
    values: list[dict[str, Any]],
    *,
    parallelism: str,
    method: str,
    phase: str,
    slice_type: str,
    slice_value: str,
) -> dict[str, Any]:
    actual_calls = sum(float(row["actual_total_calls"]) for row in values)
    actual_bytes = sum(float(row["actual_total_logical_bytes"]) for row in values)
    actual_cost = sum(float(row["actual_common_reference_cost_us"]) for row in values)
    return {
        "parallelism": parallelism,
        "method": method,
        "phase": phase,
        "slice_type": slice_type,
        "slice_value": slice_value,
        "cases": len(values),
        "calls_mape": statistics.fmean(float(row["calls_ape"]) for row in values),
        "calls_wape": sum(float(row["calls_absolute_error"]) for row in values)
        / max(actual_calls, 1e-12),
        "bytes_mape": statistics.fmean(float(row["bytes_ape"]) for row in values),
        "bytes_wape": sum(float(row["bytes_absolute_error"]) for row in values)
        / max(actual_bytes, 1e-12),
        "mean_histogram_l1": statistics.fmean(
            float(row["histogram_l1"]) for row in values
        ),
        "mean_histogram_tv": statistics.fmean(
            float(row["histogram_tv"]) for row in values
        ),
        "mean_normalized_log_payload_emd": statistics.fmean(
            float(row["normalized_log_payload_emd"]) for row in values
        ),
        "common_reference_cost_mape": statistics.fmean(
            float(row["cost_ape"]) for row in values
        ),
        "common_reference_cost_wape": sum(
            float(row["cost_absolute_error"]) for row in values
        )
        / max(actual_cost, 1e-12),
    }


def load_phase73_gbdt(spec: dict[str, Any]):
    source = ROOT / spec["workflow_source_gbdt"]["path"]
    if sha256(source) != spec["workflow_source_gbdt"]["sha256"]:
        raise RuntimeError("Phase73 GBDT source hash mismatch")
    module_spec = importlib.util.spec_from_file_location("phase73_frozen_gbdt", source)
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("cannot load Phase73 GBDT source")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def read_csv(path: Path) -> list[dict[str, str]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def target_arrays(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    calls = np.asarray(
        [json.loads(row["target_calls_by_12bin_json"]) for row in rows],
        dtype=np.float64,
    )
    logical = np.asarray(
        [json.loads(row["target_logical_bytes_by_12bin_json"]) for row in rows],
        dtype=np.float64,
    )
    if calls.shape != (len(rows), 12) or logical.shape != (len(rows), 12):
        raise RuntimeError("unexpected target histogram shape")
    if not np.isfinite(calls).all() or not np.isfinite(logical).all():
        raise RuntimeError("non-finite target histogram")
    return calls, logical


def predicted_arrays(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    calls = np.asarray(
        [json.loads(row["predicted_calls_by_12bin_json"]) for row in rows],
        dtype=np.float64,
    )
    logical = np.asarray(
        [json.loads(row["predicted_logical_bytes_by_12bin_json"]) for row in rows],
        dtype=np.float64,
    )
    if calls.shape != (len(rows), 12) or logical.shape != (len(rows), 12):
        raise RuntimeError("unexpected predicted histogram shape")
    if not np.isfinite(calls).all() or not np.isfinite(logical).all():
        raise RuntimeError("non-finite predicted histogram")
    return calls, logical


def histogram_metric_row(
    predicted_calls: np.ndarray,
    predicted_bytes: np.ndarray,
    target_calls: np.ndarray,
    target_bytes: np.ndarray,
    *,
    method: str,
    slice_type: str,
    slice_value: str,
) -> dict[str, Any]:
    calls_error = float(np.abs(predicted_calls - target_calls).sum())
    bytes_error = float(np.abs(predicted_bytes - target_bytes).sum())
    calls_total = float(target_calls.sum())
    bytes_total = float(target_bytes.sum())
    return {
        "method": method,
        "scope": "phase_observations_original_12bin",
        "slice_type": slice_type,
        "slice_value": slice_value,
        "cases": int(len(target_calls)),
        "calls_histogram_absolute_error_sum": calls_error,
        "calls_target_sum": calls_total,
        "calls_histogram_wape": calls_error / max(calls_total, 1e-12),
        "bytes_histogram_absolute_error_sum": bytes_error,
        "bytes_target_sum": bytes_total,
        "bytes_histogram_wape": bytes_error / max(bytes_total, 1e-12),
    }


def histogram_metrics(
    predictions: list[dict[str, Any]], targets: list[dict[str, str]]
) -> list[dict[str, Any]]:
    target_by_id = {row["example_id"]: row for row in targets}
    output = []
    for method in METHODS:
        method_rows = [row for row in predictions if row["method"] == method]
        if {row["example_id"] for row in method_rows} != set(target_by_id):
            raise RuntimeError(f"histogram metric ID mismatch: {method}")
        method_rows.sort(key=lambda row: row["example_id"])
        method_targets = [target_by_id[row["example_id"]] for row in method_rows]
        predicted_calls, predicted_bytes = predicted_arrays(method_rows)
        actual_calls, actual_bytes = target_arrays(method_targets)
        output.append(
            histogram_metric_row(
                predicted_calls,
                predicted_bytes,
                actual_calls,
                actual_bytes,
                method=method,
                slice_type="overall",
                slice_value="all",
            )
        )
        for field in ("model", "policy", "parallel_size", "phase", "source"):
            for value in sorted({str(row[field]) for row in method_rows}):
                indices = np.asarray(
                    [
                        index
                        for index, row in enumerate(method_rows)
                        if str(row[field]) == value
                    ],
                    dtype=int,
                )
                output.append(
                    histogram_metric_row(
                        predicted_calls[indices],
                        predicted_bytes[indices],
                        actual_calls[indices],
                        actual_bytes[indices],
                        method=method,
                        slice_type=field,
                        slice_value=value,
                    )
                )
    return output


def decode_tp(encoded: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = []
    for offset in (0, 13):
        total = np.expm1(np.clip(encoded[:, offset], 0, 40))
        logits = np.clip(encoded[:, offset + 1 : offset + 13], -50, 50)
        logits -= logits.max(axis=1, keepdims=True)
        shares = np.exp(logits)
        shares /= shares.sum(axis=1, keepdims=True)
        values.append(total[:, None] * shares)
    calls = np.maximum(values[0], 0.0)
    logical = np.maximum(values[1], 0.0)
    logical = np.minimum(
        np.maximum(logical, calls * edges[:-1]),
        calls * edges[1:],
    )
    return calls, logical


def fold_map(rows: list[dict[str, str]], folds: int) -> dict[str, int]:
    segments: dict[str, list[str]] = {}
    for row in rows:
        segments.setdefault(row["segment"], []).append(row["profile_id"])
    output: dict[str, int] = {}
    for segment, values in sorted(segments.items()):
        profiles = sorted(
            set(values),
            key=lambda value: hashlib.sha256(
                f"phase34-fold:{segment}:{value}".encode()
            ).hexdigest(),
        )
        for index, profile in enumerate(profiles):
            output[profile] = index % folds
    return output


def prediction_rows(
    rows: list[dict[str, str]],
    calls: np.ndarray,
    logical: np.ndarray,
    *,
    method: str,
    candidate_id: str,
    prediction_set: str,
) -> list[dict[str, Any]]:
    identifiers = (
        "example_id",
        "profile_id",
        "split_role",
        "source",
        "segment",
        "window_id",
        "model",
        "parallelism",
        "parallel_size",
        "policy",
        "phase",
    )
    output = []
    for row, call_histogram, byte_histogram in zip(rows, calls, logical):
        output.append(
            {
                **{name: row[name] for name in identifiers},
                "method": method,
                "selected_candidate_id": candidate_id,
                "predicted_total_calls_per_1000": float(call_histogram.sum()),
                "predicted_total_logical_bytes_per_1000": float(byte_histogram.sum()),
                "predicted_calls_by_12bin_json": json.dumps(
                    call_histogram.tolist(), separators=(",", ":")
                ),
                "predicted_logical_bytes_by_12bin_json": json.dumps(
                    byte_histogram.tolist(), separators=(",", ":")
                ),
                "prediction_set": prediction_set,
            }
        )
    return output


def aggregate_tp(
    records: list[dict[str, Any]], methods: tuple[str, ...] = METHODS
) -> list[dict[str, Any]]:
    output = []
    for method in methods:
        for phase in (*PHASES, "total"):
            base = [
                row
                for row in records
                if row["parallelism"] == "tp"
                and row["method"] == method
                and row["phase"] == phase
            ]
            if not base:
                raise RuntimeError(f"empty aggregate slice: {method}/{phase}")
            output.append(
                official_metric_row(
                    base,
                    parallelism="tp",
                    method=method,
                    phase=phase,
                    slice_type="overall",
                    slice_value="all",
                )
            )
            for field in ("model", "policy", "parallel_size", "source"):
                for value in sorted({str(row[field]) for row in base}):
                    subset = [row for row in base if str(row[field]) == value]
                    output.append(
                        official_metric_row(
                            subset,
                            parallelism="tp",
                            method=method,
                            phase=phase,
                            slice_type=field,
                            slice_value=value,
                        )
                    )
    return output


def find_official_metric(
    metrics: list[dict[str, Any]],
    method: str,
    *,
    phase: str = "total",
    slice_type: str = "overall",
    slice_value: str = "all",
) -> dict[str, Any]:
    return next(
        row
        for row in metrics
        if row["method"] == method
        and row["phase"] == phase
        and row["slice_type"] == slice_type
        and str(row["slice_value"]) == str(slice_value)
    )


def find_histogram_metric(
    metrics: list[dict[str, Any]],
    method: str,
    *,
    slice_type: str = "overall",
    slice_value: str = "all",
) -> dict[str, Any]:
    return next(
        row
        for row in metrics
        if row["method"] == method
        and row["slice_type"] == slice_type
        and str(row["slice_value"]) == str(slice_value)
    )


def development_metric(
    rows: list[dict[str, str]],
    calls: np.ndarray,
    logical: np.ndarray,
    candidate_id: str,
) -> dict[str, float]:
    target_calls, target_bytes = target_arrays(rows)
    metric = histogram_metric_row(
        calls,
        logical,
        target_calls,
        target_bytes,
        method="direct_gbdt",
        slice_type="overall",
        slice_value="all",
    )
    return {
        "calls_histogram_wape": float(metric["calls_histogram_wape"]),
        "bytes_histogram_wape": float(metric["bytes_histogram_wape"]),
        "selection_score": 0.5
        * (
            float(metric["calls_histogram_wape"])
            + float(metric["bytes_histogram_wape"])
        ),
    }


def train_candidate_oof(
    gbdt,
    rows: list[dict[str, str]],
    x: np.ndarray,
    encoded: np.ndarray,
    feature_names: list[str],
    config: dict[str, Any],
    folds: dict[str, int],
    seeds: list[int],
    fold_count: int,
    edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    call_sum = np.zeros((len(rows), 12), dtype=np.float64)
    byte_sum = np.zeros((len(rows), 12), dtype=np.float64)
    counts = np.zeros(len(rows), dtype=np.int64)
    for seed in seeds:
        for fold in range(fold_count):
            fit_indices = np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if folds[row["profile_id"]] != fold
                ],
                dtype=int,
            )
            held_indices = np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if folds[row["profile_id"]] == fold
                ],
                dtype=int,
            )
            model = gbdt.fit_model(
                x[fit_indices],
                encoded[fit_indices],
                feature_names,
                config,
                seed + fold * 1009,
            )
            calls, logical = decode_tp(
                gbdt.predict_encoded(model, x[held_indices]), edges
            )
            call_sum[held_indices] += calls
            byte_sum[held_indices] += logical
            counts[held_indices] += 1
            print(
                json.dumps(
                    {
                        "event": "candidate_fold_completed",
                        "candidate_id": config["candidate_id"],
                        "seed": seed,
                        "fold": fold,
                        "fit_rows": len(fit_indices),
                        "held_rows": len(held_indices),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    if not np.all(counts == len(seeds)):
        raise RuntimeError({"unexpected_oof_counts": Counter(counts.tolist())})
    return call_sum / counts[:, None], byte_sum / counts[:, None]


def train_selected_ensemble(
    gbdt,
    rows: list[dict[str, str]],
    x: np.ndarray,
    encoded: np.ndarray,
    blind_x: np.ndarray,
    feature_names: list[str],
    config: dict[str, Any],
    folds: dict[str, int],
    seeds: list[int],
    fold_count: int,
    edges: np.ndarray,
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    models = []
    blind_call_sum = np.zeros((len(blind_x), 12), dtype=np.float64)
    blind_byte_sum = np.zeros((len(blind_x), 12), dtype=np.float64)
    for seed in seeds:
        for fold in range(fold_count):
            fit_indices = np.asarray(
                [
                    index
                    for index, row in enumerate(rows)
                    if folds[row["profile_id"]] != fold
                ],
                dtype=int,
            )
            model = gbdt.fit_model(
                x[fit_indices],
                encoded[fit_indices],
                feature_names,
                config,
                seed + fold * 1009,
            )
            calls, logical = decode_tp(
                gbdt.predict_encoded(model, blind_x), edges
            )
            blind_call_sum += calls
            blind_byte_sum += logical
            models.append(
                {
                    "seed": seed,
                    "fold": fold,
                    "fit_profiles": sorted(
                        {
                            rows[index]["profile_id"]
                            for index in fit_indices.tolist()
                        }
                    ),
                    "model": model,
                }
            )
            print(
                json.dumps(
                    {
                        "event": "blind_ensemble_fold_completed",
                        "candidate_id": config["candidate_id"],
                        "seed": seed,
                        "fold": fold,
                        "completed_models": len(models),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    count = len(models)
    return models, blind_call_sum / count, blind_byte_sum / count


def ensemble_importance(gbdt, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    splits: Counter[str] = Counter()
    fractions: Counter[str] = Counter()
    for bundle in models:
        for row in gbdt.feature_importance(bundle["model"]):
            splits[row["feature"]] += int(row["split_count"])
            fractions[row["feature"]] += float(row["gain_fraction"])
    total = max(sum(fractions.values()), 1e-12)
    return [
        {
            "feature": name,
            "split_count": splits[name],
            "ensemble_gain_fraction": fractions[name] / total,
        }
        for name in sorted(fractions, key=lambda value: (-fractions[value], value))
    ]


def grouped_metrics(
    metrics: list[dict[str, Any]], slice_type: str
) -> dict[str, dict[str, dict[str, Any]]]:
    values = sorted(
        {
            str(row["slice_value"])
            for row in metrics
            if row["slice_type"] == slice_type
        }
    )
    return {
        value: {
            method: find_histogram_metric(
                metrics, method, slice_type=slice_type, slice_value=value
            )
            for method in METHODS
        }
        for value in values
    }


def scientific_outcome(metrics: list[dict[str, Any]]) -> str:
    h0 = find_histogram_metric(metrics, "h0")
    dnn = find_histogram_metric(metrics, "h0_plus_dnn_residual")
    direct = find_histogram_metric(metrics, "direct_gbdt")
    beats_h0 = all(
        float(direct[key]) < float(h0[key])
        for key in ("calls_histogram_wape", "bytes_histogram_wape")
    )
    beats_dnn = all(
        float(direct[key]) < float(dnn[key])
        for key in ("calls_histogram_wape", "bytes_histogram_wape")
    )
    if beats_dnn:
        return "TARGET_OPEN_TP_DIRECT_GBDT_BEATS_H0_DNN"
    if beats_h0:
        return "TARGET_OPEN_TP_DIRECT_GBDT_BEATS_H0_NOT_H0_DNN"
    return "TARGET_OPEN_TP_DIRECT_GBDT_DOES_NOT_BEAT_H0"


def reproduce_phase34_metrics(
    metrics: list[dict[str, Any]], official_rows: list[dict[str, str]]
) -> dict[str, bool]:
    checks = {}
    for method in ("h0", "h0_plus_dnn_residual"):
        for phase in (*PHASES, "total"):
            current = find_official_metric(metrics, method, phase=phase)
            official = next(
                row
                for row in official_rows
                if row["evidence_set"] == "phase34_blind_six_model"
                and row["parallelism"] == "tp"
                and row["method"] == method
                and row["phase"] == phase
                and row["slice_type"] == "overall"
                and row["slice_value"] == "all"
            )
            checks[f"{method}_{phase}"] = all(
                math.isclose(
                    float(current[key]),
                    float(official[key]),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
                for key in (
                    "calls_wape",
                    "bytes_wape",
                    "mean_histogram_tv",
                    "mean_normalized_log_payload_emd",
                    "common_reference_cost_wape",
                )
            )
    if not all(checks.values()):
        raise RuntimeError({"phase34_metric_reproduction": checks})
    return checks


def workflow_digest() -> dict[str, str]:
    names = ("experiment.json", "README_CN.md", "expected_outputs.json", "run.py", "verify.py")
    return {name: sha256(HERE / name) for name in names if (HERE / name).is_file()}


def run(output: Path) -> dict[str, Any]:
    started = time.perf_counter()
    spec = load_json(HERE / "experiment.json")
    if output.exists():
        raise RuntimeError(f"refuse overwrite: {output}")
    if run_git(["rev-parse", "HEAD"]) != spec["workflow_base_head"]:
        raise RuntimeError("repository HEAD differs from Phase74 contract base")
    pins = verify_pinned_inputs(spec)
    gbdt = load_phase73_gbdt(spec)
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}

    development = read_csv(paths["phase34b_tp_development"])
    blind = read_csv(paths["phase34a_tp_blind_features"])
    counts = spec["expected_counts"]
    if len(development) != counts["development_rows"]:
        raise RuntimeError("development row count mismatch")
    if len(blind) != counts["blind_feature_rows"]:
        raise RuntimeError("blind feature row count mismatch")
    if Counter(row["split_role"] for row in development) != Counter(
        {
            "development_train": counts["development_train_rows"],
            "development_validation": counts["development_validation_rows"],
        }
    ):
        raise RuntimeError("development role mismatch")
    if {row["parallelism"] for row in development + blind} != {"tp"}:
        raise RuntimeError("non-TP rows present")
    if len({row["profile_id"] for row in development}) != counts["development_profiles"]:
        raise RuntimeError("development profile count mismatch")
    if len({row["profile_id"] for row in blind}) != counts["blind_profiles"]:
        raise RuntimeError("blind profile count mismatch")
    if {row["model"] for row in development + blind} != set(SIX_MODELS):
        raise RuntimeError("model inventory mismatch")

    feature_names = gbdt.direct_feature_names(development)
    if not feature_names or not all(name in blind[0] for name in feature_names):
        raise RuntimeError("feature schema mismatch")
    if any(
        not name.startswith("feature_")
        or name.startswith(("h0_", "target_", "residual_"))
        for name in feature_names
    ):
        raise RuntimeError("forbidden Direct-GBDT feature")
    x = gbdt.feature_matrix(development, feature_names)
    blind_x = gbdt.feature_matrix(blind, feature_names)
    calls, logical = target_arrays(development)
    encoded = gbdt.encode_histograms(calls, logical)
    fold_count = int(spec["selection"]["folds"])
    folds = fold_map(development, fold_count)
    seeds = [int(value) for value in spec["selection"]["seeds"]]
    edges = np.asarray(spec["target_contract"]["tp_bin_edges_bytes"], dtype=np.float64)
    if edges.shape != (13,) or not np.all(np.diff(edges) > 0):
        raise RuntimeError("invalid TP bin edges")
    if len(set(folds.values())) != fold_count or any(
        len({folds[row["profile_id"]] for row in development if row["profile_id"] == profile}) != 1
        for profile in folds
    ):
        raise RuntimeError("profile fold isolation failure")

    output.mkdir(parents=True)
    for name in ("contracts", "checkpoints", "predictions", "analysis", "audit", "logs"):
        (output / name).mkdir()
    write_json(output / "contracts/experiment.json", spec)
    input_audit = {
        "schema_version": "phase74-input-freeze-v1",
        "status": "PASS",
        "base_repository_head": run_git(["rev-parse", "HEAD"]),
        "workflow_files_sha256": workflow_digest(),
        "pinned_inputs": pins,
        "development_rows": len(development),
        "development_profiles": len(folds),
        "blind_rows": len(blind),
        "blind_profiles": len({row["profile_id"] for row in blind}),
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "h0_inputs": 0,
        "phase34d_target_values_loaded": False,
    }
    write_json(output / "audit/input_freeze.json", input_audit)

    candidate_rows = []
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
        oof_calls, oof_bytes = train_candidate_oof(
            gbdt,
            development,
            x,
            encoded,
            feature_names,
            candidate,
            folds,
            seeds,
            fold_count,
            edges,
        )
        metric = development_metric(
            development, oof_calls, oof_bytes, candidate["candidate_id"]
        )
        candidate_rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "max_depth": candidate["max_depth"],
                "estimators": candidate["estimators"],
                "learning_rate": candidate["learning_rate"],
                "min_leaf": candidate["min_leaf"],
                "row_subsample": candidate["row_subsample"],
                "feature_fraction": candidate["feature_fraction"],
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
            row["max_depth"],
            row["estimators"],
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
    print(
        json.dumps(
            {
                "event": "selected_candidate_retraining_started",
                "candidate_id": selected["candidate_id"],
                "ensemble_models": counts["ensemble_models"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    models, blind_calls, blind_bytes = train_selected_ensemble(
        gbdt,
        development,
        x,
        encoded,
        blind_x,
        feature_names,
        selected,
        folds,
        seeds,
        fold_count,
        edges,
    )
    if len(models) != counts["ensemble_models"]:
        raise RuntimeError("ensemble model count mismatch")
    checkpoint = {
        "schema_version": "phase74-tp-direct-gbdt-ensemble-v1",
        "feature_names": feature_names,
        "selected_candidate": selected,
        "seeds": seeds,
        "folds": fold_count,
        "ensemble_rule": spec["selection"]["blind_prediction_ensemble"],
        "tp_bin_edges_bytes": edges.tolist(),
        "models": models,
        "h0_inputs": 0,
        "pseudo_requests": 0,
        "teacher_calls": 0,
    }
    checkpoint_path = output / "checkpoints/tp_direct_gbdt_ensemble.json.gz"
    gbdt.write_json_gz(checkpoint_path, checkpoint)
    direct_rows = prediction_rows(
        blind,
        blind_calls,
        blind_bytes,
        method="direct_gbdt",
        candidate_id=selected["candidate_id"],
        prediction_set="phase34_blind_new",
    )
    prediction_path = output / "predictions/phase34_tp_direct_gbdt_predictions.csv.gz"
    gbdt.write_csv_gz(prediction_path, direct_rows)
    gbdt.write_csv(output / "analysis/candidate_validation.csv", candidate_rows)
    write_json(
        output / "audit/training.json",
        {
            "schema_version": "phase74-training-audit-v1",
            "selected_candidate": selected,
            "candidate_rows_without_elapsed": [
                {key: value for key, value in row.items() if key != "elapsed_seconds"}
                for row in candidate_rows
            ],
            "fold_assignment": folds,
            "fold_profile_counts": Counter(folds.values()),
            "seeds": seeds,
            "models_in_blind_ensemble": len(models),
            "feature_count": len(feature_names),
            "feature_names": feature_names,
            "h0_inputs": 0,
            "phase34d_labels_loaded_during_selection_or_prediction": False,
        },
    )
    prediction_freeze = {
        "schema_version": "phase74-prediction-freeze-v1",
        "created_at_utc": utc_now(),
        "checkpoint_sha256": sha256(checkpoint_path),
        "prediction_sha256": sha256(prediction_path),
        "prediction_rows": len(direct_rows),
        "prediction_example_ids_sha256": hashlib.sha256(
            "\n".join(sorted(row["example_id"] for row in direct_rows)).encode()
        ).hexdigest(),
        "phase34d_target_values_loaded": False,
    }
    write_json(output / "audit/prediction_freeze.json", prediction_freeze)

    # Target-open scoring begins only after the Direct-GBDT model and predictions are frozen.
    existing = read_csv(paths["phase34c_tp_frozen_predictions"])
    existing = [
        row
        for row in existing
        if row["prediction_set"] == "phase34_blind_new"
        and row["method"] in ("h0", "h0_plus_dnn_residual")
    ]
    targets = [
        row
        for row in read_csv(paths["phase34d_hfull_targets"])
        if row["parallelism"] == "tp"
    ]
    expected_ids = {row["example_id"] for row in blind}
    if len(expected_ids) != counts["blind_feature_rows"]:
        raise RuntimeError("duplicate blind example ids")
    if {row["example_id"] for row in targets} != expected_ids:
        raise RuntimeError("target IDs do not match blind features")
    for method in ("h0", "h0_plus_dnn_residual"):
        method_rows = [row for row in existing if row["method"] == method]
        if len(method_rows) != counts[f"{method.replace('_plus_dnn_residual', '_dnn')}_rows"]:
            raise RuntimeError(f"{method} row count mismatch")
        if {row["example_id"] for row in method_rows} != expected_ids:
            raise RuntimeError(f"{method} IDs do not match blind features")
    if {row["example_id"] for row in direct_rows} != expected_ids:
        raise RuntimeError("Direct-GBDT IDs do not match blind features")

    combined = existing + direct_rows
    records = official_evaluation_records(combined, targets, edges)
    official_metrics = aggregate_tp(records)
    metrics = histogram_metrics(combined, targets)
    official_rows = read_csv(paths["phase34d_aggregate_metrics"])
    reproduction = reproduce_phase34_metrics(official_metrics, official_rows)
    outcome = scientific_outcome(metrics)
    gbdt.write_csv(output / "analysis/aggregate_metrics.csv", metrics)
    gbdt.write_csv(
        output / "analysis/official_phase34_metrics.csv", official_metrics
    )
    gbdt.write_csv_gz(output / "analysis/per_case_metrics.csv.gz", records)
    write_json(output / "analysis/model_metrics.json", grouped_metrics(metrics, "model"))
    write_json(output / "analysis/policy_metrics.json", grouped_metrics(metrics, "policy"))
    write_json(
        output / "analysis/parallel_size_metrics.json",
        grouped_metrics(metrics, "parallel_size"),
    )
    gbdt.write_csv(
        output / "analysis/feature_importance.csv",
        ensemble_importance(gbdt, models),
    )
    overall = {method: find_histogram_metric(metrics, method) for method in METHODS}
    official_overall = {
        method: find_official_metric(official_metrics, method) for method in METHODS
    }
    direct = overall["direct_gbdt"]
    summary = {
        "schema_version": "phase74-tp-direct-gbdt-baseline-result-v1",
        "status": "PASS",
        "scientific_outcome": outcome,
        "completed_at_utc": utc_now(),
        "base_repository_head": run_git(["rev-parse", "HEAD"]),
        "benchmark_classification": spec["benchmark_classification"],
        "selected_candidate": selected,
        "counts": {
            **counts,
            "selected_features": len(feature_names),
            "combined_phase_prediction_rows": len(combined),
            "per_case_rows_including_total": len(records),
        },
        "headline": {
            "h0_calls_histogram_wape": overall["h0"]["calls_histogram_wape"],
            "h0_bytes_histogram_wape": overall["h0"]["bytes_histogram_wape"],
            "h0_dnn_calls_histogram_wape": overall["h0_plus_dnn_residual"]["calls_histogram_wape"],
            "h0_dnn_bytes_histogram_wape": overall["h0_plus_dnn_residual"]["bytes_histogram_wape"],
            "direct_gbdt_calls_histogram_wape": direct["calls_histogram_wape"],
            "direct_gbdt_bytes_histogram_wape": direct["bytes_histogram_wape"],
        },
        "overall_metrics": overall,
        "secondary_official_phase34_total_metrics": official_overall,
        "phase34_metric_reproduction": reproduction,
        "training_scope": {
            "development_only_for_selection": True,
            "phase34d_labels_loaded_after_prediction_freeze": True,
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
        "# Phase74：TP Direct-GBDT baseline\n\n"
        f"状态：`PASS`；科学结果：`{outcome}`。"
        "Direct-GBDT 与 Phase34C 冻结的 H0、H0+DNN 在相同1296条TP phase样本上比较。"
        f"原始12桶 calls/bytes histogram WAPE 为 "
        f"{float(direct['calls_histogram_wape']):.2%}/"
        f"{float(direct['bytes_histogram_wape']):.2%}。\n",
        encoding="utf-8",
    )
    (output / "logs/runtime.log").write_text(
        f"completed={utc_now()}\n"
        f"selected={selected['candidate_id']} features={len(feature_names)} ensemble_models={len(models)}\n"
        f"outcome={outcome}\n"
        f"direct_calls_histogram_wape={float(direct['calls_histogram_wape']):.12f} "
        f"direct_bytes_histogram_wape={float(direct['bytes_histogram_wape']):.12f}\n"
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
        default=ROOT / "experiment-results/phase74_tp_direct_gbdt_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
