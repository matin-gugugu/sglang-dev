#!/usr/bin/env python3
"""Independently replay and verify the Phase78 pure-PD Direct-MLP result."""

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
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    load_json,
    sha256,
    verify_pinned_inputs,
    verify_result_manifest,
)
import run as phase78  # noqa: E402


def compare_rows(
    actual: list[dict[str, str]], expected: list[dict[str, Any]], name: str
) -> None:
    if len(actual) != len(expected):
        raise RuntimeError(f"{name} row count mismatch")
    for index, (left, right) in enumerate(zip(actual, expected)):
        if set(left) != set(right):
            raise RuntimeError(f"{name} columns mismatch at row {index}")
        for column in left:
            try:
                left_number = float(left[column])
                right_number = float(right[column])
            except (TypeError, ValueError):
                if str(left[column]) != str(right[column]):
                    raise RuntimeError(
                        f"{name} value mismatch at row {index}, column {column}"
                    )
            else:
                if not math.isclose(
                    left_number, right_number, rel_tol=1e-12, abs_tol=1e-6
                ):
                    raise RuntimeError(
                        f"{name} numeric mismatch at row {index}, column {column}"
                    )


def verify(output: Path) -> dict[str, Any]:
    spec = load_json(HERE / "experiment.json")
    required = set(load_json(HERE / "expected_outputs.json")["required"])
    actual = {
        str(path.relative_to(output))
        for path in output.rglob("*")
        if path.is_file()
    }
    if actual != required:
        raise RuntimeError(
            {
                "missing_outputs": sorted(required - actual),
                "unexpected_outputs": sorted(actual - required),
            }
        )
    manifest = verify_result_manifest(output)
    if not manifest["ok"]:
        raise RuntimeError({"result_manifest": manifest})
    verify_pinned_inputs(spec)
    frozen = spec["frozen_sources"]
    mlp = phase78.load_frozen_module(
        "phase76_verify_mlp_for_pd",
        ROOT / frozen["phase76_mlp"]["path"],
        frozen["phase76_mlp"]["sha256"],
    )
    gbdt = phase78.load_frozen_module(
        "phase73_verify_gbdt_for_pd_mlp",
        ROOT / frozen["phase73_gbdt"]["path"],
        frozen["phase73_gbdt"]["sha256"],
    )
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}

    freeze = load_json(output / "audit/prediction_freeze.json")
    checkpoint_path = output / "checkpoints/pd_direct_mlp_ensemble.json.gz"
    prediction_path = output / "predictions/phase50_pd_direct_mlp_predictions.csv.gz"
    if sha256(checkpoint_path) != freeze["checkpoint_sha256"]:
        raise RuntimeError("checkpoint freeze hash mismatch")
    if sha256(prediction_path) != freeze["prediction_sha256"]:
        raise RuntimeError("prediction freeze hash mismatch")
    checkpoint = gbdt.read_json_gz(checkpoint_path)
    features = gbdt.read_csv_gz(paths["phase49_features"])
    predictions = gbdt.read_csv_gz(prediction_path)
    counts = spec["expected_counts"]
    if len(checkpoint["models"]) != counts["final_ensemble_models"]:
        raise RuntimeError("checkpoint ensemble size mismatch")
    if len(predictions) != counts["direct_mlp_rows"]:
        raise RuntimeError("prediction row count mismatch")
    feature_names = list(checkpoint["feature_names"])
    if not feature_names or any(
        not name.startswith("feature_")
        or name.startswith(("h0_", "target_", "residual_"))
        for name in feature_names
    ):
        raise RuntimeError("checkpoint feature scope violation")
    if (
        checkpoint.get("h0_inputs") != 0
        or checkpoint.get("pseudo_requests") != 0
        or checkpoint.get("teacher_calls") != 0
    ):
        raise RuntimeError("checkpoint independence claim mismatch")
    if not np.allclose(
        np.asarray(checkpoint["pd_bin_edges_bytes"], dtype=np.float64),
        gbdt.BIN_EDGES_BYTES,
        rtol=0,
        atol=0,
    ):
        raise RuntimeError("PD bin edges mismatch")

    blind_x = gbdt.feature_matrix(features, feature_names)
    models = [mlp.model_from_json(value) for value in checkpoint["models"]]
    replay_calls, replay_bytes = phase78.predict_ensemble(
        mlp, gbdt, models, blind_x, checkpoint["transform"]
    )
    saved_calls, saved_bytes = phase78.predicted_arrays(predictions)
    if not np.allclose(replay_calls, saved_calls, rtol=1e-12, atol=1e-9):
        raise RuntimeError("saved calls predictions do not replay")
    if not np.allclose(replay_bytes, saved_bytes, rtol=1e-12, atol=1e-6):
        raise RuntimeError("saved bytes predictions do not replay")
    key_digest = hashlib.sha256(
        "\n".join(
            sorted(f"{row['profile_id']}\t{row['model']}" for row in predictions)
        ).encode()
    ).hexdigest()
    if key_digest != freeze["prediction_keys_sha256"]:
        raise RuntimeError("prediction key digest mismatch")

    frozen_predictions = gbdt.read_csv_gz(paths["phase49_predictions"])
    rows_by_method = {
        "h0": [row for row in frozen_predictions if row["method"] == "h0"],
        "h0_plus_dnn_residual": [
            row
            for row in frozen_predictions
            if row["method"] == "h0_plus_dnn_residual"
        ],
        "direct_gbdt": gbdt.read_csv_gz(
            paths["phase73_pd_direct_gbdt_predictions"]
        ),
        "direct_mlp": predictions,
    }
    methods = phase78.aligned_method_arrays(features, rows_by_method)
    recalculated = phase78.evaluate(
        gbdt,
        features,
        gbdt.read_csv_gz(paths["phase50_targets"]),
        methods,
    )
    compare_rows(
        gbdt.read_csv_gz(output / "analysis/per_unit_metrics.csv.gz"),
        recalculated["per_unit"],
        "per-unit metrics",
    )
    compare_rows(
        read_csv_plain(output / "analysis/aggregate_metrics.csv"),
        recalculated["aggregate"],
        "aggregate metrics",
    )
    compare_rows(
        read_csv_plain(output / "analysis/per_bin_metrics.csv"),
        recalculated["per_bin"],
        "per-bin metrics",
    )
    if load_json(output / "analysis/model_metrics.json") != recalculated["models"]:
        raise RuntimeError("model metrics mismatch")
    if load_json(output / "analysis/segment_metrics.json") != recalculated["segments"]:
        raise RuntimeError("segment metrics mismatch")

    summary = load_json(output / "summary.json")
    outcome, comparisons = phase78.scientific_outcome(recalculated["aggregate"])
    if summary["scientific_outcome"] != outcome:
        raise RuntimeError("summary scientific outcome mismatch")
    if summary["comparisons"] != comparisons:
        raise RuntimeError("summary comparisons mismatch")
    overall = {row["method"]: row for row in recalculated["aggregate"]}
    for method in phase78.METHODS:
        for metric in ("calls_histogram_wape", "bytes_histogram_wape"):
            if not math.isclose(
                float(summary["headline"][method][metric]),
                float(overall[method][metric]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise RuntimeError(f"summary headline mismatch: {method}/{metric}")
    input_freeze = load_json(output / "audit/input_freeze.json")
    training = load_json(output / "audit/training.json")
    if input_freeze["phase50_target_values_loaded"] is not False:
        raise RuntimeError("input freeze target isolation mismatch")
    if training["phase50_labels_loaded_during_selection_or_prediction"] is not False:
        raise RuntimeError("training target isolation mismatch")
    if len(training["candidate_rows_without_elapsed"]) != counts["candidates"]:
        raise RuntimeError("candidate count mismatch")
    if (output / "DONE").read_text() != "PASS\n":
        raise RuntimeError("formal completion marker failed")

    return {
        "status": "PASS",
        "result_dir": str(output),
        "prediction_rows": len(predictions),
        "ensemble_models": len(models),
        "feature_count": len(feature_names),
        "scientific_outcome": outcome,
        "headline": {
            method: {
                "calls_histogram_wape": overall[method]["calls_histogram_wape"],
                "bytes_histogram_wape": overall[method]["bytes_histogram_wape"],
            }
            for method in phase78.METHODS
        },
    }


def read_csv_plain(path: Path) -> list[dict[str, str]]:
    import csv

    with path.open("r", newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiment-results/phase78_pd_direct_mlp_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
