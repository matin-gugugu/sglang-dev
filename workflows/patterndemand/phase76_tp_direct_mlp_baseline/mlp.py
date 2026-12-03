#!/usr/bin/env python3
"""Deterministic NumPy MLP for the Phase76 TP direct-learning baseline."""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np


OUTPUTS = 26


def fit_transform(
    x: np.ndarray, encoded: np.ndarray, feature_names: list[str]
) -> dict[str, Any]:
    if x.ndim != 2 or encoded.shape != (len(x), OUTPUTS):
        raise ValueError("unexpected transform input shape")
    if x.shape[1] != len(feature_names):
        raise ValueError("feature name count mismatch")
    input_mean = x.mean(axis=0)
    input_scale = x.std(axis=0)
    input_scale[input_scale < 1e-12] = 1.0
    output_mean = encoded.mean(axis=0)
    output_scale = encoded.std(axis=0)
    output_scale[output_scale < 1e-8] = 1.0
    return {
        "feature_names": list(feature_names),
        "input_mean": input_mean.tolist(),
        "input_scale": input_scale.tolist(),
        "output_mean": output_mean.tolist(),
        "output_scale": output_scale.tolist(),
    }


def transform_inputs(x: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    value = (x - np.asarray(transform["input_mean"], dtype=np.float64)) / np.asarray(
        transform["input_scale"], dtype=np.float64
    )
    if not np.isfinite(value).all():
        raise ValueError("non-finite normalized input")
    return np.clip(value, -8.0, 8.0)


def transform_targets(encoded: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    value = (
        encoded - np.asarray(transform["output_mean"], dtype=np.float64)
    ) / np.asarray(transform["output_scale"], dtype=np.float64)
    if not np.isfinite(value).all():
        raise ValueError("non-finite normalized target")
    return np.clip(value, -10.0, 10.0)


def inverse_targets(normalized: np.ndarray, transform: dict[str, Any]) -> np.ndarray:
    return normalized * np.asarray(
        transform["output_scale"], dtype=np.float64
    ) + np.asarray(transform["output_mean"], dtype=np.float64)


def init_model(input_dim: int, width: int, depth: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    dims = [input_dim] + [width] * depth + [OUTPUTS]
    weights = []
    biases = []
    for left, right in zip(dims[:-1], dims[1:]):
        limit = math.sqrt(6.0 / (left + right))
        weights.append(rng.uniform(-limit, limit, size=(left, right)))
        biases.append(np.zeros(right, dtype=np.float64))
    return {"weights": weights, "biases": biases}


def forward(
    model: dict[str, Any], x: np.ndarray, *, cache: bool = False
) -> Any:
    activations = [x]
    value = x
    last = len(model["weights"]) - 1
    for index, (weight, bias) in enumerate(
        zip(model["weights"], model["biases"])
    ):
        # NumPy 2.0 linked against macOS Accelerate can emit spurious floating
        # point warnings for finite matrix products.  Suppress those warnings
        # locally and enforce finiteness explicitly instead.
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            value = value @ weight + bias
        if not np.isfinite(value).all():
            raise FloatingPointError(f"non-finite activation at layer {index}")
        if index != last:
            value = np.tanh(value)
        activations.append(value)
    return (value, activations) if cache else value


def fit_model(
    x: np.ndarray,
    y: np.ndarray,
    config: dict[str, Any],
    seed: int,
    *,
    validation: tuple[np.ndarray, np.ndarray] | None = None,
    fixed_epochs: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model = init_model(
        x.shape[1], int(config["width"]), int(config["depth"]), seed
    )
    m_w = [np.zeros_like(value) for value in model["weights"]]
    v_w = [np.zeros_like(value) for value in model["weights"]]
    m_b = [np.zeros_like(value) for value in model["biases"]]
    v_b = [np.zeros_like(value) for value in model["biases"]]
    rng = np.random.default_rng(seed + 9187)
    learning_rate = float(config["learning_rate"])
    weight_decay = float(config["weight_decay"])
    maximum = int(fixed_epochs if fixed_epochs is not None else config["max_epochs"])
    patience = int(config["patience"])
    batch_size = min(int(config["batch_size"]), len(x))
    best_model = copy.deepcopy(model)
    best_loss = math.inf
    best_epoch = 0
    stale = 0
    step = 0
    epoch = 0

    for epoch in range(1, maximum + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            indices = order[start : start + batch_size]
            batch_x = x[indices]
            batch_y = y[indices]
            prediction, activations = forward(model, batch_x, cache=True)
            delta = 2.0 * (prediction - batch_y) / (
                len(batch_x) * batch_y.shape[1]
            )
            grad_w: list[np.ndarray] = [np.empty(0)] * len(model["weights"])
            grad_b: list[np.ndarray] = [np.empty(0)] * len(model["biases"])
            for layer in range(len(model["weights"]) - 1, -1, -1):
                with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                    grad_w[layer] = (
                        activations[layer].T @ delta
                        + weight_decay * model["weights"][layer]
                    )
                grad_b[layer] = delta.sum(axis=0)
                if not np.isfinite(grad_w[layer]).all() or not np.isfinite(
                    grad_b[layer]
                ).all():
                    raise FloatingPointError(f"non-finite gradient at layer {layer}")
                if layer:
                    with np.errstate(
                        divide="ignore", over="ignore", invalid="ignore"
                    ):
                        delta = (delta @ model["weights"][layer].T) * (
                            1.0 - activations[layer] ** 2
                        )
                    if not np.isfinite(delta).all():
                        raise FloatingPointError(
                            f"non-finite backpropagation value at layer {layer}"
                        )
            step += 1
            correction1 = 1.0 - 0.9**step
            correction2 = 1.0 - 0.999**step
            for layer in range(len(model["weights"])):
                grad_w[layer] = np.clip(grad_w[layer], -5.0, 5.0)
                grad_b[layer] = np.clip(grad_b[layer], -5.0, 5.0)
                m_w[layer] = 0.9 * m_w[layer] + 0.1 * grad_w[layer]
                v_w[layer] = 0.999 * v_w[layer] + 0.001 * grad_w[layer] ** 2
                m_b[layer] = 0.9 * m_b[layer] + 0.1 * grad_b[layer]
                v_b[layer] = 0.999 * v_b[layer] + 0.001 * grad_b[layer] ** 2
                model["weights"][layer] -= learning_rate * (
                    m_w[layer] / correction1
                ) / (np.sqrt(v_w[layer] / correction2) + 1e-8)
                model["biases"][layer] -= learning_rate * (
                    m_b[layer] / correction1
                ) / (np.sqrt(v_b[layer] / correction2) + 1e-8)

        if validation is None:
            best_model = copy.deepcopy(model)
            best_epoch = epoch
            continue
        validation_prediction = forward(model, validation[0])
        validation_loss = float(
            np.mean((validation_prediction - validation[1]) ** 2)
        )
        if validation_loss < best_loss - 1e-7:
            best_loss = validation_loss
            best_epoch = epoch
            best_model = copy.deepcopy(model)
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    training_loss = float(np.mean((forward(best_model, x) - y) ** 2))
    return best_model, {
        "best_epoch": best_epoch,
        "best_validation_loss": None if validation is None else best_loss,
        "training_loss": training_loss,
        "epochs_ran": epoch,
        "optimizer_steps": step,
    }


def model_to_json(model: dict[str, Any]) -> dict[str, Any]:
    return {
        "weights": [value.tolist() for value in model["weights"]],
        "biases": [value.tolist() for value in model["biases"]],
    }


def model_from_json(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "weights": [np.asarray(item, dtype=np.float64) for item in value["weights"]],
        "biases": [np.asarray(item, dtype=np.float64) for item in value["biases"]],
    }


def predict_encoded(
    model: dict[str, Any], x: np.ndarray, transform: dict[str, Any]
) -> np.ndarray:
    normalized_x = transform_inputs(x, transform)
    normalized_y = forward(model, normalized_x)
    return inverse_targets(normalized_y, transform)
