"""Plot official Test calibration curves for the three frozen ensemble variants."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from constants import DISEASES

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("raw", "temperature", "platt")


def plot(csv, output):
    cols = [f"soft_voting_ensemble_{m}_{d}" for m in METHODS for d in DISEASES]
    df = pd.read_csv(csv, usecols=["Image Index", *DISEASES, *cols])
    ids = pd.read_csv(ROOT/"splits/final_test.csv", usecols=["Image Index"])
    if df["Image Index"].duplicated().any() or set(df["Image Index"]) != set(ids["Image Index"]):
        raise ValueError("Expected the full official NIH Test split")
    fig, axes = plt.subplots(4, 4, figsize=(14, 13), sharex=True, sharey=True)
    records = []
    for disease, ax in zip(DISEASES, axes.flat):
        y = df[disease].to_numpy()
        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"Invalid labels for {disease}")
        ax.plot([0, 1], [0, 1], ":", color="gray")
        for method in METHODS:
            p = df[f"soft_voting_ensemble_{method}_{disease}"].to_numpy()
            if not ((p >= 0) & (p <= 1)).all():
                raise ValueError(f"Invalid probabilities for {disease}")
            bins = np.minimum((p*15).astype(int), 14)
            count = np.bincount(bins, minlength=15)
            mean_p, observed = [np.bincount(bins, weights=v, minlength=15) /
                                np.where(count, count, np.nan) for v in (p, y)]
            ax.plot(mean_p, observed, ".-", lw=1, label=method)
            for i in range(15):
                records.append((disease, method, i/15, (i+1)/15, count[i], mean_p[i], observed[i]))
        ax.set_title(disease)
        ax.set(xlim=(0, 1), ylim=(0, 1))
    for ax in axes.flat[len(DISEASES):]:
        ax.set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower right", bbox_to_anchor=(0.88,0.13))
    fig.supxlabel("Mean predicted probability")
    fig.supylabel("Observed positive fraction")
    fig.suptitle("NIH Test | Disease-wise ensemble reliability | 15 equal-width bins")
    fig.tight_layout()
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output/"reliability.png", dpi=150)
    plt.close(fig)
    pd.DataFrame(records, columns=["Disease","Method","Lower","Upper","N","Predicted","Observed"]).to_csv(
        output/"reliability_bins.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT/"data/test_predictions_with_metadata.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"reports/validation")
    args = parser.parse_args()
    plot(args.csv, args.output)
