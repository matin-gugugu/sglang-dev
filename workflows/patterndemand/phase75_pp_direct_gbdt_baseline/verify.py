#!/usr/bin/env python3
"""Independently replay and verify the Phase75 PP Direct-GBDT result."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent))

from common import (  # noqa: E402
    load_json,
    sha256,
    verify_pinned_inputs,
    verify_result_manifest,
)
import run as phase75  # noqa: E402


def compare_rows(
    actual: list[dict[str, str]], expected: list[dict[str, Any]], name: str
) -> None:
    if len(actual) != len(expected):
        raise RuntimeError(f"{name} row count mismatch")
    for index, (left, right) in enumerate(zip(actual, expected)):
        if set(left) != set(right):
            raise RuntimeError(f"{name} columns mismatch at row {index}")
        for key in left:
            try:
                left_number = float(left[key])
                right_number = float(right[key])
            except (TypeError, ValueError):
                if str(left[key]) != str(right[key]):
                    raise RuntimeError(
                        f"{name} value mismatch at row {index}, column {key}"
                    )
            else:
                if not math.isclose(
                    left_number, right_number, rel_tol=1e-12, abs_tol=1e-9
                ):
                    raise RuntimeError(
                        f"{name} numeric mismatch at row {index}, column {key}"
                    )


def verify(output: Path) -> dict[str, Any]:
    spec = load_json(HERE / "experiment.json")
    expected_outputs = set(load_json(HERE / "expected_outputs.json")["required"])
    actual_outputs = {
        str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()
    }
    if actual_outputs != expected_outputs:
        raise RuntimeError(
            {
                "missing_outputs": sorted(expected_outputs - actual_outputs),
                "unexpected_outputs": sorted(actual_outputs - expected_outputs),
            }
        )
    manifest = verify_result_manifest(output)
    if not manifest["ok"]:
        raise RuntimeError({"result_manifest": manifest})
    verify_pinned_inputs(spec)
    core = phase75.load_phase74_core(spec)
    gbdt = core.load_phase73_gbdt(spec)
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}
    input_audit = load_json(output / "audit/input_freeze.json")
    if input_audit["workflow_files_sha256"] != phase75.workflow_digest():
        raise RuntimeError("workflow changed after input freeze")

    freeze = load_json(output / "audit/prediction_freeze.json")
    checkpoint_path = output / "checkpoints/pp_direct_gbdt_ensemble.json.gz"
    prediction_path = output / "predictions/phase34_pp_direct_gbdt_predictions.csv.gz"
    if sha256(checkpoint_path) != freeze["checkpoint_sha256"]:
        raise RuntimeError("checkpoint freeze hash mismatch")
    if sha256(prediction_path) != freeze["prediction_sha256"]:
        raise RuntimeError("prediction freeze hash mismatch")

    checkpoint = gbdt.read_json_gz(checkpoint_path)
    blind = core.read_csv(paths["phase34a_pp_blind_features"])
    predictions = core.read_csv(prediction_path)
    counts = spec["expected_counts"]
    if len(checkpoint["models"]) != counts["ensemble_models"]:
        raise RuntimeError("checkpoint ensemble size mismatch")
    if len(predictions) != counts["blind_feature_rows"]:
        raise RuntimeError("prediction row count mismatch")
    feature_names = list(checkpoint["feature_names"])
    if not feature_names or any(
        not name.startswith("feature_")
        or name.startswith(("h0_", "target_", "residual_"))
        for name in feature_names
    ):
        raise RuntimeError("checkpoint feature scope violation")
    if checkpoint.get("h0_inputs") != 0 or checkpoint.get("pseudo_requests") != 0:
        raise RuntimeError("checkpoint independence claim mismatch")

    blind_x = gbdt.feature_matrix(blind, feature_names)
    edges = np.asarray(checkpoint["pp_bin_edges_bytes"], dtype=np.float64)
    replay_calls = np.zeros((len(blind), 12), dtype=np.float64)
    replay_bytes = np.zeros((len(blind), 12), dtype=np.float64)
    for bundle in checkpoint["models"]:
        calls, logical = core.decode_tp(
            gbdt.predict_encoded(bundle["model"], blind_x), edges
        )
        replay_calls += calls
        replay_bytes += logical
    replay_calls /= len(checkpoint["models"])
    replay_bytes /= len(checkpoint["models"])
    saved_calls, saved_bytes = core.predicted_arrays(predictions)
    if not np.allclose(replay_calls, saved_calls, rtol=1e-12, atol=1e-9):
        raise RuntimeError("saved calls predictions do not replay")
    if not np.allclose(replay_bytes, saved_bytes, rtol=1e-12, atol=1e-6):
        raise RuntimeError("saved bytes predictions do not replay")

    identifier_digest = hashlib.sha256(
        "\n".join(sorted(row["example_id"] for row in predictions)).encode()
    ).hexdigest()
    if identifier_digest != freeze["prediction_example_ids_sha256"]:
        raise RuntimeError("prediction example ID digest mismatch")

    existing = [
        row
        for row in core.read_csv(paths["phase34c_pp_frozen_predictions"])
        if row["prediction_set"] == "phase34_blind_new"
        and row["method"] in ("h0", "h0_plus_dnn_residual")
    ]
    targets = [
        row
        for row in core.read_csv(paths["phase34d_hfull_targets"])
        if row["parallelism"] == "pp"
    ]
    combined = existing + predictions
    recalculated_histogram = core.histogram_metrics(combined, targets)
    saved_histogram = core.read_csv(output / "analysis/aggregate_metrics.csv")
    compare_rows(saved_histogram, recalculated_histogram, "histogram metrics")

    records = core.official_evaluation_records(combined, targets, edges)
    recalculated_official = phase75.aggregate_pp(core, records)
    saved_official = core.read_csv(output / "analysis/official_phase34_metrics.csv")
    compare_rows(saved_official, recalculated_official, "official Phase34 metrics")
    reproduction = phase75.reproduce_phase34_metrics(
        core,
        recalculated_official,
        core.read_csv(paths["phase34d_aggregate_metrics"]),
    )

    summary = load_json(output / "summary.json")
    outcome = phase75.scientific_outcome(core, recalculated_histogram)
    if summary["scientific_outcome"] != outcome:
        raise RuntimeError("summary scientific outcome mismatch")
    overall = {
        method: core.find_histogram_metric(recalculated_histogram, method)
        for method in phase75.METHODS
    }
    expected_headline = {
        "h0_calls_histogram_wape": overall["h0"]["calls_histogram_wape"],
        "h0_bytes_histogram_wape": overall["h0"]["bytes_histogram_wape"],
        "h0_dnn_calls_histogram_wape": overall["h0_plus_dnn_residual"]["calls_histogram_wape"],
        "h0_dnn_bytes_histogram_wape": overall["h0_plus_dnn_residual"]["bytes_histogram_wape"],
        "direct_gbdt_calls_histogram_wape": overall["direct_gbdt"]["calls_histogram_wape"],
        "direct_gbdt_bytes_histogram_wape": overall["direct_gbdt"]["bytes_histogram_wape"],
    }
    for key, value in expected_headline.items():
        if not math.isclose(
            float(summary["headline"][key]), value, rel_tol=1e-12, abs_tol=1e-12
        ):
            raise RuntimeError(f"summary headline mismatch: {key}")
    if not all(reproduction.values()) or (output / "DONE").read_text() != "PASS\n":
        raise RuntimeError("formal completion markers failed")

    return {
        "status": "PASS",
        "result_dir": str(output),
        "prediction_rows": len(predictions),
        "ensemble_models": len(checkpoint["models"]),
        "feature_count": len(feature_names),
        "scientific_outcome": outcome,
        "headline": expected_headline,
        "phase34_official_metric_reproduction": reproduction,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiment-results/phase75_pp_direct_gbdt_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
