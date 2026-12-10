"""Patient-disjoint calibration comparison using only the released Train/Val OOF data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from constants import DISEASES
from fit_calibrators import MODELS, PROJECT_DIR, fit_global_temperature, sigmoid
from metrics import binary_ece

OUTPUT = PROJECT_DIR / "reports/weighted_temperature"
METHODS = ("raw", "temperature", "unweighted_logit", "unweighted_temperature")


def log_weight(labels):
    positive = labels.sum(axis=0)
    if np.any((positive == 0) | (positive == len(labels))):
        raise ValueError("Training split lacks a positive or negative class")
    return np.log((len(labels) - positive) / positive)


def summarize(labels, scores, fold, method):
    return [dict(Fold=fold, Method=method, Disease=d, N=len(labels),
                 Prevalence=labels[:, j].mean(), Mean_probability=scores[:, j].mean(),
                 ECE=binary_ece(labels[:, j], scores[:, j]))
            for j, d in enumerate(DISEASES)]


def main():
    splits = PROJECT_DIR / "splits"
    base = pd.read_csv(splits/"final_trainval.csv").set_index("Image Index").sort_index()
    if not base.index.is_unique or base["Patient ID"].isna().any():
        raise ValueError("Invalid Train/Val manifest")
    labels = base[DISEASES].to_numpy()
    groups = base["Patient ID"].to_numpy()
    logits = {}
    fold_ids = np.zeros(len(base), dtype=int)
    offsets = np.empty_like(labels, dtype=float)
    for fold in range(1, 6):
        val = pd.read_csv(splits/f"fold_{fold}/val.csv")
        indices = base.index.get_indexer(val["Image Index"])
        if (indices < 0).any() or not val["Image Index"].is_unique or np.any(fold_ids[indices]):
            raise ValueError("Invalid validation partition")
        fold_ids[indices] = fold
        training = pd.read_csv(splits/f"fold_{fold}/train.csv")
        if (set(training["Patient ID"]) & set(groups[indices]) or
                not training["Image Index"].is_unique or
                set(training["Image Index"]) != set(base.index).difference(val["Image Index"])):
            raise ValueError("Invalid backbone training partition")
        offsets[indices] = log_weight(training[DISEASES].to_numpy())
    if not fold_ids.all():
        raise ValueError("Missing validation rows")
    for model in MODELS:
        frame = pd.read_csv(PROJECT_DIR/f"reports/oof/{model}/{model}_oof.csv.gz")
        frame = frame.set_index("Image Index").sort_index()
        if (not frame.index.equals(base.index) or not np.array_equal(frame.Fold, fold_ids)
                or not frame[[*DISEASES,"Patient ID"]].equals(base[[*DISEASES,"Patient ID"]])):
            raise ValueError(f"OOF alignment failed for {model}")
        logits[model] = frame[[f"logit_{d}" for d in DISEASES]].to_numpy()

    scores = {method: np.zeros_like(labels, dtype=float) for method in METHODS}
    rows = []
    for fold in range(1, 6):
        idx = np.flatnonzero(fold_ids == fold)
        # Both halves use the same backbone, trained entirely outside this fold.
        for fit, valid in GroupKFold(2).split(idx, groups=groups[idx]):
            fit, valid = idx[fit], idx[valid]
            for x in logits.values():
                for baseline, calibrated, offset in [
                        ("raw", "temperature", 0),
                        ("unweighted_logit", "unweighted_temperature", offsets[idx[0]])]:
                    temp, _ = fit_global_temperature(x[fit]-offset, labels[fit])
                    z = x[valid]-offset
                    scores[baseline][valid] += sigmoid(z)/len(MODELS)
                    scores[calibrated][valid] += sigmoid(z/temp)/len(MODELS)
        for method in METHODS:
            rows.extend(summarize(labels[idx], scores[method][idx], fold, method))
    for method in METHODS:
        rows.extend(summarize(labels, scores[method], "pooled", method))
    detail = pd.DataFrame(rows)
    OUTPUT.mkdir(exist_ok=True, parents=True)
    detail.to_csv(OUTPUT/"oof_diseases.csv", index=False)
    detail.groupby(["Fold","Method"], sort=False)[["ECE","Mean_probability","Prevalence"]].mean().to_csv(
        OUTPUT/"oof_summary.csv")
    final_offset = log_weight(labels)
    params = dict(diseases=DISEASES, log_pos_weight=final_offset.tolist(),
                  temperatures={m: fit_global_temperature(x-offsets, labels)[0] for m,x in logits.items()})
    (OUTPUT/"parameters.json").write_text(json.dumps(params, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
