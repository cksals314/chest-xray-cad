"""Retrospective NIH Test comparison with frozen OOF parameters; fits nothing."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from fit_calibrators import apply_unweighted_temperature

from validate_weighted_temperature import OUTPUT, PROJECT_DIR, MODELS, DISEASES, summarize, sigmoid


def main():
    params = json.loads((OUTPUT/"parameters.json").read_text())
    if params["diseases"] != DISEASES:
        raise ValueError("Calibration class order mismatch")
    cols = [f"{m}_raw_{d}" for m in MODELS for d in DISEASES]
    data = pd.read_csv(PROJECT_DIR/"data/test_predictions_with_metadata.csv",
                       usecols=["Image Index", *DISEASES, *cols])
    data = data.set_index("Image Index").sort_index()
    official = pd.read_csv(PROJECT_DIR/"splits/final_test.csv").set_index("Image Index").sort_index()
    if not data[DISEASES].equals(official[DISEASES]) or not data.index.is_unique:
        raise ValueError("Test labels or IDs differ from official manifest")
    labels = data[DISEASES].to_numpy()
    methods = ("raw", "temperature", "unweighted_logit", "unweighted_temperature")
    scores = {m: np.zeros_like(labels, dtype=float) for m in methods}
    probability_floor = np.zeros(len(DISEASES))
    for model in MODELS:
        raw = data[[f"{model}_raw_{d}" for d in DISEASES]].to_numpy()
        if not ((raw > 0) & (raw < 1)).all():
            raise ValueError("Cannot recover finite logits from raw probabilities")
        z = logit(raw)
        # A positive logit remains positive for every finite positive temperature.
        probability_floor += 0.5 * (raw > 0.5).mean(axis=0) / len(MODELS)
        legacy = json.loads((PROJECT_DIR/f"reports/calibration/{model}/calibration_parameters.json").read_text())
        corrected = z - np.asarray(params["log_pos_weight"])
        scores["raw"] += raw / len(MODELS)
        scores["temperature"] += sigmoid(z/legacy["temperature_scaling"]["temperature"]) / len(MODELS)
        scores["unweighted_logit"] += sigmoid(corrected) / len(MODELS)
        scores["unweighted_temperature"] += apply_unweighted_temperature(z, model, params) / len(MODELS)
    detail = pd.DataFrame(row for method in methods for row in summarize(labels, scores[method], "test", method))
    detail.to_csv(OUTPUT/"test_diseases.csv", index=False)
    summary = detail.groupby("Method")[["ECE","Mean_probability","Prevalence"]].mean()
    summary.to_csv(OUTPUT/"test_summary.csv")
    lower_bound = np.maximum(probability_floor - labels.mean(axis=0), 0)
    pd.DataFrame({"Disease": DISEASES, "pure_temperature_ECE_lower_bound": lower_bound}).to_csv(
        OUTPUT/"test_temperature_bound.csv", index=False)
    print(f"Mean ECE lower bound for temperature alone: {lower_bound.mean():.6f}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
