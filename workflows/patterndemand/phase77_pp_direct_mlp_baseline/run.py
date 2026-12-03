#!/usr/bin/env python3
"""Train, freeze, and evaluate the Phase77 PP Direct-MLP baseline."""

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
POLICIES = ("mb1", "mb4", "mb16")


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


def scientific_outcome(
    phase76, core, metrics: list[dict[str, Any]]
) -> tuple[str, dict[str, bool]]:
    mlp_metric = phase76.find_metric(core, metrics, "direct_mlp")
    gbdt_metric = phase76.find_metric(core, metrics, "direct_gbdt")
    dnn_metric = phase76.find_metric(core, metrics, "h0_plus_dnn_residual")
    keys = ("calls_histogram_wape", "bytes_histogram_wape")
    comparisons = {
        "direct_mlp_beats_direct_gbdt_on_both": all(
            float(mlp_metric[key]) < float(gbdt_metric[key]) for key in keys
        ),
        "direct_mlp_beats_h0_dnn_on_both": all(
            float(mlp_metric[key]) < float(dnn_metric[key]) for key in keys
        ),
        "h0_dnn_beats_direct_mlp_on_both": all(
            float(dnn_metric[key]) < float(mlp_metric[key]) for key in keys
        ),
    }
    if comparisons["direct_mlp_beats_h0_dnn_on_both"]:
        outcome = "TARGET_OPEN_PP_DIRECT_MLP_BEATS_H0_DNN"
    elif comparisons["direct_mlp_beats_direct_gbdt_on_both"]:
        outcome = "TARGET_OPEN_PP_DIRECT_MLP_BEATS_DIRECT_GBDT_NOT_H0_DNN"
    else:
        outcome = "TARGET_OPEN_PP_DIRECT_MLP_DOES_NOT_BEAT_DIRECT_GBDT_ON_BOTH"
    return outcome, comparisons


def run(output: Path) -> dict[str, Any]:
    started = time.perf_counter()
    spec = load_json(HERE / "experiment.json")
    if output.exists():
        raise RuntimeError(f"refuse overwrite: {output}")
    if run_git(["rev-parse", "HEAD"]) != spec["workflow_base_head"]:
        raise RuntimeError("repository HEAD differs from Phase77 contract base")
    pins = verify_pinned_inputs(spec)
    frozen = spec["frozen_sources"]
    if sha256(ROOT / frozen["phase76_mlp"]["path"]) != frozen["phase76_mlp"]["sha256"]:
        raise RuntimeError("Phase76 MLP source hash mismatch")
    phase76 = load_frozen_module(
        "phase76_frozen_run_for_pp",
        ROOT / frozen["phase76_run"]["path"],
        frozen["phase76_run"]["sha256"],
    )
    phase75 = load_frozen_module(
        "phase75_frozen_run_for_mlp",
        ROOT / frozen["phase75_run"]["path"],
        frozen["phase75_run"]["sha256"],
    )
    core = load_frozen_module(
        "phase74_frozen_core_for_pp_mlp",
        ROOT / frozen["phase74_core"]["path"],
        frozen["phase74_core"]["sha256"],
    )
    gbdt = load_frozen_module(
        "phase73_frozen_gbdt_for_pp_mlp",
        ROOT / frozen["phase73_gbdt"]["path"],
        frozen["phase73_gbdt"]["sha256"],
    )
    mlp = phase76.mlp
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}
    counts = spec["expected_counts"]

    development = core.read_csv(paths["phase34b_pp_development"])
    blind = core.read_csv(paths["phase34a_pp_blind_features"])
    if len(development) != counts["development_rows"]:
        raise RuntimeError("development row count mismatch")
    if len(blind) != counts["blind_feature_rows"]:
        raise RuntimeError("blind row count mismatch")
    if Counter(row["split_role"] for row in development) != Counter(
        {
            "development_train": counts["development_train_rows"],
            "development_validation": counts["development_validation_rows"],
        }
    ):
        raise RuntimeError("development split mismatch")
    if {row["parallelism"] for row in development + blind} != {"pp"}:
        raise RuntimeError("non-PP rows present")
    if {row["policy"] for row in development + blind} != set(POLICIES):
        raise RuntimeError("policy inventory mismatch")
    if {row["parallel_size"] for row in development + blind} != {"2", "4", "8"}:
        raise RuntimeError("parallel-size inventory mismatch")
    if {row["model"] for row in development + blind} != set(core.SIX_MODELS):
        raise RuntimeError("model inventory mismatch")

    feature_names = gbdt.direct_feature_names(development)
    x = gbdt.feature_matrix(development, feature_names)
    blind_x = gbdt.feature_matrix(blind, feature_names)
    target_calls, target_bytes = core.target_arrays(development)
    encoded = gbdt.encode_histograms(target_calls, target_bytes)
    train_indices = np.asarray(
        [
            index
            for index, row in enumerate(development)
            if row["split_role"] == "development_train"
        ],
        dtype=int,
    )
    validation_indices = np.asarray(
        [
            index
            for index, row in enumerate(development)
            if row["split_role"] == "development_validation"
        ],
        dtype=int,
    )
    validation_rows = [development[index] for index in validation_indices]
    seeds = [int(value) for value in spec["selection"]["seeds"]]
    edges = np.asarray(spec["target_contract"]["pp_bin_edges_bytes"], dtype=np.float64)
    if edges.shape != (13,) or not np.all(np.diff(edges) > 0):
        raise RuntimeError("invalid PP bin edges")
    if any(
        not name.startswith("feature_")
        or name.startswith(("h0_", "target_", "residual_"))
        for name in feature_names
    ):
        raise RuntimeError("forbidden Direct-MLP feature")

    output.mkdir(parents=True)
    for name in ("contracts", "checkpoints", "predictions", "analysis", "audit", "logs"):
        (output / name).mkdir()
    write_json(output / "contracts/experiment.json", spec)
    write_json(
        output / "audit/input_freeze.json",
        {
            "schema_version": "phase77-input-freeze-v1",
            "status": "PASS",
            "base_repository_head": run_git(["rev-parse", "HEAD"]),
            "workflow_files_sha256": workflow_digest(),
            "pinned_inputs": pins,
            "development_rows": len(development),
            "development_profiles": len({row["profile_id"] for row in development}),
            "blind_rows": len(blind),
            "blind_profiles": len({row["profile_id"] for row in blind}),
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "h0_inputs": 0,
            "phase34d_target_values_loaded": False,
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
        metric, audits = phase76.train_candidate(
            core,
            candidate,
            seeds,
            x[train_indices],
            encoded[train_indices],
            x[validation_indices],
            encoded[validation_indices],
            feature_names,
            validation_rows,
            edges,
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
    selected_seed_audits = candidate_audits[selected["candidate_id"]]
    selected_epochs = int(
        np.clip(
            round(
                statistics.median(
                    int(audit["best_epoch"]) for audit in selected_seed_audits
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

    final_transform = mlp.fit_transform(x, encoded, feature_names)
    normalized_x = mlp.transform_inputs(x, final_transform)
    normalized_y = mlp.transform_targets(encoded, final_transform)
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
    blind_calls, blind_bytes = phase76.predict_histogram_ensemble(
        core, final_models, blind_x, final_transform, edges
    )
    checkpoint = {
        "schema_version": "phase77-pp-direct-mlp-ensemble-v1",
        "feature_names": feature_names,
        "transform": final_transform,
        "selected_candidate": selected,
        "selected_epochs": selected_epochs,
        "seeds": seeds,
        "ensemble_rule": spec["selection"]["blind_prediction_ensemble"],
        "pp_bin_edges_bytes": edges.tolist(),
        "models": [mlp.model_to_json(model) for model in final_models],
        "h0_inputs": 0,
        "pseudo_requests": 0,
        "teacher_calls": 0,
    }
    checkpoint_path = output / "checkpoints/pp_direct_mlp_ensemble.json.gz"
    gbdt.write_json_gz(checkpoint_path, checkpoint)
    direct_rows = core.prediction_rows(
        blind,
        blind_calls,
        blind_bytes,
        method="direct_mlp",
        candidate_id=selected["candidate_id"],
        prediction_set="phase34_blind_new",
    )
    prediction_path = output / "predictions/phase34_pp_direct_mlp_predictions.csv.gz"
    gbdt.write_csv_gz(prediction_path, direct_rows)
    gbdt.write_csv(output / "analysis/candidate_validation.csv", candidate_rows)
    write_json(
        output / "audit/training.json",
        {
            "schema_version": "phase77-training-audit-v1",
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
            "phase34d_labels_loaded_during_selection_or_prediction": False,
        },
    )
    prediction_freeze = {
        "schema_version": "phase77-prediction-freeze-v1",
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

    # Target-open scoring begins only after the Direct-MLP checkpoint and predictions are frozen.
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
    expected_ids = {row["example_id"] for row in blind}
    if {row["example_id"] for row in targets} != expected_ids:
        raise RuntimeError("target IDs do not match blind features")
    method_rows = {
        "h0": [row for row in existing if row["method"] == "h0"],
        "h0_plus_dnn_residual": [
            row for row in existing if row["method"] == "h0_plus_dnn_residual"
        ],
        "direct_gbdt": gbdt_rows,
        "direct_mlp": direct_rows,
    }
    for method, rows in method_rows.items():
        count_key = {
            "h0": "h0_rows",
            "h0_plus_dnn_residual": "h0_dnn_rows",
            "direct_gbdt": "direct_gbdt_rows",
            "direct_mlp": "direct_mlp_rows",
        }[method]
        if len(rows) != counts[count_key] or {row["example_id"] for row in rows} != expected_ids:
            raise RuntimeError(f"method alignment mismatch: {method}")
    combined = [row for method in METHODS for row in method_rows[method]]
    records = core.official_evaluation_records(combined, targets, edges)
    official_metrics = phase75.aggregate_pp(core, records, methods=METHODS)
    metrics = phase76.histogram_metrics(core, combined, targets)
    official_rows = core.read_csv(paths["phase34d_aggregate_metrics"])
    reproduction = phase75.reproduce_phase34_metrics(
        core, official_metrics, official_rows
    )
    outcome, comparisons = scientific_outcome(phase76, core, metrics)
    gbdt.write_csv(output / "analysis/aggregate_metrics.csv", metrics)
    gbdt.write_csv(output / "analysis/official_phase34_metrics.csv", official_metrics)
    gbdt.write_csv_gz(output / "analysis/per_case_metrics.csv.gz", records)
    write_json(
        output / "analysis/model_metrics.json",
        phase76.grouped_metrics(core, metrics, "model"),
    )
    write_json(
        output / "analysis/policy_metrics.json",
        phase76.grouped_metrics(core, metrics, "policy"),
    )
    write_json(
        output / "analysis/parallel_size_metrics.json",
        phase76.grouped_metrics(core, metrics, "parallel_size"),
    )
    overall = {
        method: phase76.find_metric(core, metrics, method) for method in METHODS
    }
    mlp_overall = overall["direct_mlp"]
    summary = {
        "schema_version": "phase77-pp-direct-mlp-baseline-result-v1",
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
            "combined_phase_prediction_rows": len(combined),
            "per_case_rows_including_total": len(records),
        },
        "headline": {
            method: {
                "calls_histogram_wape": overall[method]["calls_histogram_wape"],
                "bytes_histogram_wape": overall[method]["bytes_histogram_wape"],
            }
            for method in METHODS
        },
        "overall_metrics": overall,
        "phase34_metric_reproduction": reproduction,
        "training_scope": {
            "development_only_for_selection_and_refit": True,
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
        "# Phase77：PP Direct-MLP baseline\n\n"
        f"状态：`PASS`；科学结果：`{outcome}`。"
        "Direct-MLP与冻结的Direct-GBDT、H0+DNN在相同1296条PP phase样本上比较。"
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
        default=ROOT / "experiment-results/phase77_pp_direct_mlp_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
