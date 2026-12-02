#!/usr/bin/env python3
"""Train, freeze, and evaluate the Phase75 PP Direct-GBDT baseline."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np


HERE = Path(__file__).resolve().parent
PATTERNDEMAND_DIR = HERE.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(PATTERNDEMAND_DIR))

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
POLICIES = ("mb1", "mb4", "mb16")


def load_phase74_core(spec: dict[str, Any]):
    source = ROOT / spec["workflow_source_phase74_core"]["path"]
    if sha256(source) != spec["workflow_source_phase74_core"]["sha256"]:
        raise RuntimeError("Phase74 core source hash mismatch")
    module_spec = importlib.util.spec_from_file_location(
        "phase74_frozen_direct_gbdt_core", source
    )
    if module_spec is None or module_spec.loader is None:
        raise RuntimeError("cannot load Phase74 core source")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def aggregate_pp(
    core,
    records: list[dict[str, Any]],
    methods: tuple[str, ...] = METHODS,
) -> list[dict[str, Any]]:
    output = []
    for method in methods:
        for phase in (*PHASES, "total"):
            base = [
                row
                for row in records
                if row["parallelism"] == "pp"
                and row["method"] == method
                and row["phase"] == phase
            ]
            if not base:
                raise RuntimeError(f"empty aggregate slice: {method}/{phase}")
            output.append(
                core.official_metric_row(
                    base,
                    parallelism="pp",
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
                        core.official_metric_row(
                            subset,
                            parallelism="pp",
                            method=method,
                            phase=phase,
                            slice_type=field,
                            slice_value=value,
                        )
                    )
    return output


def reproduce_phase34_metrics(
    core,
    metrics: list[dict[str, Any]],
    official_rows: list[dict[str, str]],
) -> dict[str, bool]:
    checks = {}
    for method in ("h0", "h0_plus_dnn_residual"):
        for phase in (*PHASES, "total"):
            current = core.find_official_metric(metrics, method, phase=phase)
            official = next(
                row
                for row in official_rows
                if row["evidence_set"] == "phase34_blind_six_model"
                and row["parallelism"] == "pp"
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


def scientific_outcome(core, metrics: list[dict[str, Any]]) -> str:
    h0 = core.find_histogram_metric(metrics, "h0")
    dnn = core.find_histogram_metric(metrics, "h0_plus_dnn_residual")
    direct = core.find_histogram_metric(metrics, "direct_gbdt")
    beats_h0 = all(
        float(direct[key]) < float(h0[key])
        for key in ("calls_histogram_wape", "bytes_histogram_wape")
    )
    beats_dnn = all(
        float(direct[key]) < float(dnn[key])
        for key in ("calls_histogram_wape", "bytes_histogram_wape")
    )
    if beats_dnn:
        return "TARGET_OPEN_PP_DIRECT_GBDT_BEATS_H0_DNN"
    if beats_h0:
        return "TARGET_OPEN_PP_DIRECT_GBDT_BEATS_H0_NOT_H0_DNN"
    return "TARGET_OPEN_PP_DIRECT_GBDT_DOES_NOT_BEAT_H0"


def workflow_digest() -> dict[str, str]:
    names = (
        "experiment.json",
        "README_CN.md",
        "expected_outputs.json",
        "run.py",
        "verify.py",
    )
    return {name: sha256(HERE / name) for name in names if (HERE / name).is_file()}


def run(output: Path) -> dict[str, Any]:
    started = time.perf_counter()
    spec = load_json(HERE / "experiment.json")
    if output.exists():
        raise RuntimeError(f"refuse overwrite: {output}")
    if run_git(["rev-parse", "HEAD"]) != spec["workflow_base_head"]:
        raise RuntimeError("repository HEAD differs from Phase75 contract base")
    pins = verify_pinned_inputs(spec)
    core = load_phase74_core(spec)
    gbdt = core.load_phase73_gbdt(spec)
    paths = {item["name"]: ROOT / item["path"] for item in spec["pinned_inputs"]}

    development = core.read_csv(paths["phase34b_pp_development"])
    blind = core.read_csv(paths["phase34a_pp_blind_features"])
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
    if {row["parallelism"] for row in development + blind} != {"pp"}:
        raise RuntimeError("non-PP rows present")
    if {row["policy"] for row in development + blind} != set(POLICIES):
        raise RuntimeError("policy inventory mismatch")
    if {row["parallel_size"] for row in development + blind} != {"2", "4", "8"}:
        raise RuntimeError("parallel-size inventory mismatch")
    if len({row["profile_id"] for row in development}) != counts["development_profiles"]:
        raise RuntimeError("development profile count mismatch")
    if len({row["profile_id"] for row in blind}) != counts["blind_profiles"]:
        raise RuntimeError("blind profile count mismatch")
    if {row["model"] for row in development + blind} != set(core.SIX_MODELS):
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
    calls, logical = core.target_arrays(development)
    encoded = gbdt.encode_histograms(calls, logical)
    fold_count = int(spec["selection"]["folds"])
    folds = core.fold_map(development, fold_count)
    seeds = [int(value) for value in spec["selection"]["seeds"]]
    edges = np.asarray(spec["target_contract"]["pp_bin_edges_bytes"], dtype=np.float64)
    if edges.shape != (13,) or not np.all(np.diff(edges) > 0):
        raise RuntimeError("invalid PP bin edges")
    if len(set(folds.values())) != fold_count or any(
        len(
            {
                folds[row["profile_id"]]
                for row in development
                if row["profile_id"] == profile
            }
        )
        != 1
        for profile in folds
    ):
        raise RuntimeError("profile fold isolation failure")

    output.mkdir(parents=True)
    for name in ("contracts", "checkpoints", "predictions", "analysis", "audit", "logs"):
        (output / name).mkdir()
    write_json(output / "contracts/experiment.json", spec)
    write_json(
        output / "audit/input_freeze.json",
        {
            "schema_version": "phase75-input-freeze-v1",
            "status": "PASS",
            "base_repository_head": run_git(["rev-parse", "HEAD"]),
            "workflow_files_sha256": workflow_digest(),
            "phase74_core_sha256": sha256(
                ROOT / spec["workflow_source_phase74_core"]["path"]
            ),
            "pinned_inputs": pins,
            "development_rows": len(development),
            "development_profiles": len(folds),
            "blind_rows": len(blind),
            "blind_profiles": len({row["profile_id"] for row in blind}),
            "feature_names": feature_names,
            "feature_count": len(feature_names),
            "h0_inputs": 0,
            "phase34d_target_values_loaded": False,
        },
    )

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
        oof_calls, oof_bytes = core.train_candidate_oof(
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
        metric = core.development_metric(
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
    models, blind_calls, blind_bytes = core.train_selected_ensemble(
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
        "schema_version": "phase75-pp-direct-gbdt-ensemble-v1",
        "feature_names": feature_names,
        "selected_candidate": selected,
        "seeds": seeds,
        "folds": fold_count,
        "ensemble_rule": spec["selection"]["blind_prediction_ensemble"],
        "pp_bin_edges_bytes": edges.tolist(),
        "models": models,
        "h0_inputs": 0,
        "pseudo_requests": 0,
        "teacher_calls": 0,
    }
    checkpoint_path = output / "checkpoints/pp_direct_gbdt_ensemble.json.gz"
    gbdt.write_json_gz(checkpoint_path, checkpoint)
    direct_rows = core.prediction_rows(
        blind,
        blind_calls,
        blind_bytes,
        method="direct_gbdt",
        candidate_id=selected["candidate_id"],
        prediction_set="phase34_blind_new",
    )
    prediction_path = output / "predictions/phase34_pp_direct_gbdt_predictions.csv.gz"
    gbdt.write_csv_gz(prediction_path, direct_rows)
    gbdt.write_csv(output / "analysis/candidate_validation.csv", candidate_rows)
    write_json(
        output / "audit/training.json",
        {
            "schema_version": "phase75-training-audit-v1",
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
        "schema_version": "phase75-prediction-freeze-v1",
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
    existing = core.read_csv(paths["phase34c_pp_frozen_predictions"])
    existing = [
        row
        for row in existing
        if row["prediction_set"] == "phase34_blind_new"
        and row["method"] in ("h0", "h0_plus_dnn_residual")
    ]
    targets = [
        row
        for row in core.read_csv(paths["phase34d_hfull_targets"])
        if row["parallelism"] == "pp"
    ]
    expected_ids = {row["example_id"] for row in blind}
    if len(expected_ids) != counts["blind_feature_rows"]:
        raise RuntimeError("duplicate blind example ids")
    if {row["example_id"] for row in targets} != expected_ids:
        raise RuntimeError("target IDs do not match blind features")
    for method in ("h0", "h0_plus_dnn_residual"):
        method_rows = [row for row in existing if row["method"] == method]
        count_key = "h0_dnn_rows" if method == "h0_plus_dnn_residual" else "h0_rows"
        if len(method_rows) != counts[count_key]:
            raise RuntimeError(f"{method} row count mismatch")
        if {row["example_id"] for row in method_rows} != expected_ids:
            raise RuntimeError(f"{method} IDs do not match blind features")
    if {row["example_id"] for row in direct_rows} != expected_ids:
        raise RuntimeError("Direct-GBDT IDs do not match blind features")

    combined = existing + direct_rows
    records = core.official_evaluation_records(combined, targets, edges)
    official_metrics = aggregate_pp(core, records)
    metrics = core.histogram_metrics(combined, targets)
    official_rows = core.read_csv(paths["phase34d_aggregate_metrics"])
    reproduction = reproduce_phase34_metrics(core, official_metrics, official_rows)
    outcome = scientific_outcome(core, metrics)
    gbdt.write_csv(output / "analysis/aggregate_metrics.csv", metrics)
    gbdt.write_csv(output / "analysis/official_phase34_metrics.csv", official_metrics)
    gbdt.write_csv_gz(output / "analysis/per_case_metrics.csv.gz", records)
    write_json(output / "analysis/model_metrics.json", core.grouped_metrics(metrics, "model"))
    write_json(output / "analysis/policy_metrics.json", core.grouped_metrics(metrics, "policy"))
    write_json(
        output / "analysis/parallel_size_metrics.json",
        core.grouped_metrics(metrics, "parallel_size"),
    )
    gbdt.write_csv(
        output / "analysis/feature_importance.csv",
        core.ensemble_importance(gbdt, models),
    )
    overall = {
        method: core.find_histogram_metric(metrics, method) for method in METHODS
    }
    official_overall = {
        method: core.find_official_metric(official_metrics, method)
        for method in METHODS
    }
    direct = overall["direct_gbdt"]
    summary = {
        "schema_version": "phase75-pp-direct-gbdt-baseline-result-v1",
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
        "# Phase75：PP Direct-GBDT baseline\n\n"
        f"状态：`PASS`；科学结果：`{outcome}`。"
        "Direct-GBDT 与 Phase34C 冻结的 H0、H0+DNN 在相同1296条PP phase样本上比较。"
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
        default=ROOT / "experiment-results/phase75_pp_direct_gbdt_baseline",
    )
    arguments = parser.parse_args()
    print(json.dumps(run(arguments.output_dir.resolve()), ensure_ascii=False, indent=2))
