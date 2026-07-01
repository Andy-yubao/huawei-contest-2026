"""Re-evaluate the exported v2 model under validation-distribution variants.

This reproduces the legacy v2 feature pipeline on purpose.  It reports the
effect of cell embeddings and of evaluating imputed targets as ground truth.
No model artifact is modified.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np


HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
sys.path.insert(0, HERE)

from data_pipeline import (  # noqa: E402
    build_sliding_windows,
    fill_nil,
    load_parameter,
    load_train_data,
    load_weather,
)
from evaluation import compute_mapeauc  # noqa: E402
from feature_engineering_v2 import (  # noqa: E402
    build_features_for_sample_v2,
    build_global_vocabs_v2,
    extract_date_from_time,
    parse_time_to_absolute_hour,
)


def load_inference_module():
    path = os.path.join(MODEL_DIR, "function.py")
    spec = importlib.util.spec_from_file_location("v2_inference", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def evaluate_raw_nil(y_filled, y_nil_mask, prediction):
    y_raw = y_filled.copy()
    y_raw[y_nil_mask.astype(bool)] = np.nan
    return compute_mapeauc(y_raw.reshape(-1, 4), prediction.reshape(-1, 4))


def show(name, result):
    score, details = result
    ratios = details.get("ratios", {})
    ratio_text = ", ".join(f"R{t:.1f}={float(v):.4f}" for t, v in ratios.items())
    print(f"{name}: MAPEAUC={float(score):.4f}; {ratio_text}; n_final={details.get('n_final')}")


def main():
    raw = load_train_data()
    filled = fill_nil(raw)
    params = load_parameter()
    weather = load_weather()
    samples = build_sliding_windows(filled)
    cell_vocab, weather_vocab, scene_vocab = build_global_vocabs_v2(params, weather, filled)

    rows = []
    for index, sample in enumerate(samples):
        cell = sample["cell"]
        start = sample["start_idx"]
        data = filled[cell]
        input_start = data["times"][start]
        pred_start = data["times"][start + 336]
        cont, cat = build_features_for_sample_v2(
            sample["X"], cell, params, weather,
            cell_vocab, weather_vocab, scene_vocab,
            parse_time_to_absolute_hour(input_start),
            extract_date_from_time(pred_start),
        )
        rows.append((
            parse_time_to_absolute_hour(pred_start), cont, cat,
            sample["Y"], data["nil_mask"][start + 336 : start + 360],
        ))
        if (index + 1) % 2000 == 0:
            print(f"features={index + 1}/{len(samples)}")

    rows.sort(key=lambda item: item[0])
    split = int(len(rows) * 0.8)
    val = rows[split:]
    print(f"samples={len(rows)} split={split} val={len(val)}")

    cont = np.asarray([row[1] for row in val])
    y = np.asarray([row[3] for row in val])
    y_nil = np.asarray([row[4] for row in val])
    cell = np.asarray([row[2]["cell_idx"] for row in val], dtype=np.int64)
    scene = np.asarray([row[2]["scene_idx"] for row in val], dtype=np.int64)
    weather_idx = np.asarray([row[2]["weather_idx"] for row in val], dtype=np.int64)
    hour = np.asarray([row[2]["hour_idx"] for row in val], dtype=np.int64)
    dow = np.asarray([row[2]["dow_idx"] for row in val], dtype=np.int64)

    cont_mu = np.load(os.path.join(MODEL_DIR, "scaler_cont_mu.npy"))
    cont_sigma = np.load(os.path.join(MODEL_DIR, "scaler_cont_sigma.npy"))
    target_mu = np.load(os.path.join(MODEL_DIR, "target_mu.npy"))
    target_sigma = np.load(os.path.join(MODEL_DIR, "target_sigma.npy"))
    cont = (cont - cont_mu) / cont_sigma

    module = load_inference_module()
    model = module.TabularResNetNumpy()
    model.load(MODEL_DIR)

    def predict(cell_indices):
        outputs = []
        for start in range(0, len(cont), 256):
            end = start + 256
            pred_std = model.forward(cont[start:end], {
                "cell_idx": cell_indices[start:end],
                "scene_idx": scene[start:end],
                "weather_idx": weather_idx[start:end],
                "hour_idx": hour[start:end],
                "dow_idx": dow[start:end],
            })
            outputs.append(pred_std * target_sigma + target_mu)
        return np.maximum(np.concatenate(outputs).reshape(-1, 24, 4), 0.0)

    known = predict(cell)
    unknown = predict(np.zeros_like(cell))
    show("v2/known-cell/imputed-target", compute_mapeauc(y.reshape(-1, 4), known.reshape(-1, 4)))
    show("v2/known-cell/raw-NIL-target", evaluate_raw_nil(y, y_nil, known))
    show("v2/UNK-cell/imputed-target", compute_mapeauc(y.reshape(-1, 4), unknown.reshape(-1, 4)))
    show("v2/UNK-cell/raw-NIL-target", evaluate_raw_nil(y, y_nil, unknown))


if __name__ == "__main__":
    main()
