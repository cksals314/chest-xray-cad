"""Audit joined NIH Test predictions, select errors and evaluate subgroups."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from constants import DISEASES

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "soft_voting_ensemble_platt_"
IMAGE = "Image Index"
PATIENT = "Patient ID"
AGE = "Patient Age (years)"
AXES = {"Patient Gender": ["F", "M"], "View Position": ["PA", "AP"],
        "Age group": ["0-39", "40-59", "60+"]}


def read_test(path):
    scores = [PREFIX + d for d in DISEASES]
    fields = [IMAGE, PATIENT, *DISEASES, *scores]
    ref = pd.read_csv(ROOT / "reports/test_evaluation/test_predictions_public.csv.gz",
                      usecols=fields).set_index(IMAGE, verify_integrity=True)
    df = pd.read_csv(path, usecols=fields + [AGE, "Patient Gender", "View Position"])
    df = df.set_index(IMAGE, verify_integrity=True)
    if not ref.index.sort_values().equals(df.index.sort_values()):
        raise ValueError("Image IDs differ from official Test predictions")
    ref = ref.loc[df.index]
    if not df[[PATIENT, *DISEASES]].equals(ref[[PATIENT, *DISEASES]]):
        raise ValueError("Patient IDs or labels differ from the reference")
    if not np.allclose(df[scores], ref[scores], rtol=0, atol=1e-6):
        raise ValueError("Probabilities differ from the released ensemble")
    return df


def select_errors(df, out):
    op = pd.read_csv(ROOT / "reports/operating_points/thresholds_oof.csv")
    thresholds = op.query("Model == 'soft_voting_ensemble' and Criterion == 'YoudenJ'").set_index("Disease")
    selected, counts = [], []
    for disease in DISEASES:
        threshold = thresholds.at[disease, "Threshold"]
        p = df[PREFIX + disease]
        positive = p >= threshold
        for kind, mask in [("FP", positive & df[disease].eq(0)), ("FN", ~positive & df[disease].eq(1))]:
            cases = p[mask].sort_values(ascending=kind == "FN", kind="stable")
            counts.append((disease, kind, len(cases)))
            selected.append((cases.index[0], disease, kind, int(kind == "FN"), cases.iloc[0], threshold))
    pd.DataFrame(counts, columns=["Disease","Error","Count"]).to_csv(out/"error_counts.csv", index=False)
    pd.DataFrame(selected, columns=[IMAGE,"Disease","Error","Label","Probability","Threshold"]).to_csv(
        out/"error_cases.csv", index=False)


def subgroups(df, out):
    age = pd.to_numeric(df[AGE], errors="coerce")
    df["Age group"] = pd.cut(age.where(age.between(0, 120)), [0,40,60,121],
                             right=False, labels=AXES["Age group"])
    details, summary, gaps = [], [], []
    for axis, groups in AXES.items():
        scores = {}
        for group in groups:
            subset = df[df[axis].eq(group)]
            scores[group] = {}
            for disease in DISEASES:
                y = subset[disease]
                auc = roc_auc_score(y, subset[PREFIX+disease]) if y.nunique() == 2 else np.nan
                scores[group][disease] = auc
                details.append((axis, group, disease, int(y.sum()), len(y)-int(y.sum()), auc))
        comparable = pd.DataFrame(scores).dropna()
        for group in groups:
            subset = df[df[axis].eq(group)]
            summary.append((axis, group, len(subset), subset[PATIENT].nunique(),
                            (~df[axis].isin(groups)).sum(), len(comparable), comparable[group].mean()))
        for a,b in combinations(groups, 2):
            delta = comparable[a] - comparable[b]
            for disease, value in [("Macro", delta.mean()), *delta.items()]:
                gaps.append((axis, a, b, disease, value, abs(value)>=0.10))
    for name, rows, columns in [
        ("subgroups",summary,["Axis","Group","Images","Patients","Excluded_on_axis","Common_labels","AUROC"]),
        ("subgroup_diseases",details,["Axis","Group","Disease","Positive","Negative","AUROC"]),
        ("subgroup_gaps",gaps,["Axis","A","B","Disease","AUROC_A_minus_B","Flag_0.10"])]:
        pd.DataFrame(rows, columns=columns).to_csv(out/(name+".csv"), index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT/"data/test_predictions_with_metadata.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"reports/validation")
    args = parser.parse_args()
    frame = read_test(args.csv)
    args.output.mkdir(parents=True, exist_ok=True)
    select_errors(frame, args.output)
    subgroups(frame, args.output)
