#!/usr/bin/env python3
"""Independently replay and verify the Phase77 PP Direct-MLP result."""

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
import run as phase77  # noqa: E402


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
                    left_number, right_number, rel_tol=1e-12, abs_tol=1e-6
                ):
                    raise RuntimeError(
                        f"{name} numeric mismatch at row {index}, column {key}"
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
    if sha256(ROOT / frozen["phase76_mlp"]["path"]) != frozen["phase76_mlp"]["sha256"]:
        raise RuntimeError("Phase76 MLP source hash mismatch")
    phase76 = phase77.load_frozen_module(
        "phase76_verify_run_for_pp",
        ROOT / frozen["phase76_run"]["path"],
        frozen["phase76_run"]["sha256"],
    )
    phase75 = phase77.load_frozen_module(
        "phase75_verify_run_for_mlp",
        ROOT / frozen["phase75_run"]["path"],
        frozen["phase75_run"]["sha256"],
    )
    core = phase77.load_frozen_module(
        "phase74_verify_core_for_pp_mlp",
        ROOT / frozen["phase74_core"]["path"],
        frozen["phase74_core"]["sha256"],
    )
    gbdt = phase77.load_frozen_module(
        "phase73_verify_gbdt_for_pp_mlp",
        ROOT / frozen["phase73_gbdt"]["path"],
        frozen["phase73_gbdt"]["sha256"],
    )
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}

    freeze = load_json(output / "audit/prediction_freeze.json")
    checkpoint_path = output / "checkpoints/pp_direct_mlp_ensemble.json.gz"
    prediction_path = output / "predictions/phase34_pp_direct_mlp_predictions.csv.gz"
    if sha256(checkpoint_path) != freeze["checkpoint_sha256"]:
        raise RuntimeError("checkpoint freeze hash mismatch")
    if sha256(prediction_path) != freeze["prediction_sha256"]:
        raise RuntimeError("prediction freeze hash mismatch")

    checkpoint = gbdt.read_json_gz(checkpoint_path)
    blind = core.read_csv(paths["phase34a_pp_blind_features"])
    predictions = core.read_csv(prediction_path)
    counts = spec["expected_counts"]
    if len(checkpoint["models"]) != counts["final_ensemble_models"]:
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
    if (
        checkpoint.get("h0_inputs") != 0
        or checkpoint.get("pseudo_requests") != 0
        or checkpoint.get("teacher_calls") != 0
    ):
        raise RuntimeError("checkpoint independence claim mismatch")

    blind_x = gbdt.feature_matrix(blind, feature_names)
    models = [phase76.mlp.model_from_json(value) for value in checkpoint["models"]]
    replay_calls, replay_bytes = phase76.predict_histogram_ensemble(
        core,
        models,
        blind_x,
        checkpoint["transform"],
        np.asarray(checkpoint["pp_bin_edges_bytes"], dtype=np.float64),
    )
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
    gbdt_rows = core.read_csv(paths["phase75_pp_direct_gbdt_predictions"])
    targets = [
        row
        for row in core.read_csv(paths["phase34d_hfull_targets"])
        if row["parallelism"] == "pp"
    ]
    combined = existing + gbdt_rows + predictions
    recalculated_histogram = phase76.histogram_metrics(core, combined, targets)
    saved_histogram = core.read_csv(output / "analysis/aggregate_metrics.csv")
    compare_rows(saved_histogram, recalculated_histogram, "histogram metrics")

    records = core.official_evaluation_records(
        combined,
        targets,
        np.asarray(spec["target_contract"]["pp_bin_edges_bytes"], dtype=np.float64),
    )
    recalculated_official = phase75.aggregate_pp(
        core, records, methods=phase77.METHODS
    )
    saved_official = core.read_csv(output / "analysis/official_phase34_metrics.csv")
    compare_rows(saved_official, recalculated_official, "official Phase34 metrics")
    reproduction = phase75.reproduce_phase34_metrics(
        core,
        recalculated_official,
        core.read_csv(paths["phase34d_aggregate_metrics"]),
    )

    summary = load_json(output / "summary.json")
    outcome, comparisons = phase77.scientific_outcome(
        phase76, core, recalculated_histogram
    )
    if summary["scientific_outcome"] != outcome:
        raise RuntimeError("summary scientific outcome mismatch")
    if summary["comparisons"] != comparisons:
        raise RuntimeError("summary comparisons mismatch")
    overall = {
        method: phase76.find_metric(core, recalculated_histogram, method)
        for method in phase77.METHODS
    }
    for method in phase77.METHODS:
        for key in ("calls_histogram_wape", "bytes_histogram_wape"):
            if not math.isclose(
                float(summary["headline"][method][key]),
                float(overall[method][key]),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise RuntimeError(f"summary headline mismatch: {method}/{key}")
    input_freeze = load_json(output / "audit/input_freeze.json")
    training = load_json(output / "audit/training.json")
    if input_freeze["phase34d_target_values_loaded"] is not False:
        raise RuntimeError("input freeze target isolation mismatch")
    if training["phase34d_labels_loaded_during_selection_or_prediction"] is not False:
        raise RuntimeError("training target isolation mismatch")
    if len(training["candidate_rows_without_elapsed"]) != counts["candidates"]:
        raise RuntimeError("candidate count mismatch")
    if not all(reproduction.values()) or (output / "DONE").read_text() != "PASS\n":
        raise RuntimeError("formal completion markers failed")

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
            for method in phase77.METHODS
        },
        "phase34_official_metric_reproduction": reproduction,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiment-results/phase77_pp_direct_mlp_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
