"""Evaluate frozen NIH ensemble on the frontal CheXpert validation cohort."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from cxr_inference import FrozenEnsemble, image_tensor, ROOT
from constants import DISEASES

# Five CheXpert benchmark findings shared with NIH.
MAPPING = {"Atelectasis": "Atelectasis", "Cardiomegaly": "Cardiomegaly",
           "Consolidation": "Consolidation", "Edema": "Edema", "Effusion": "Pleural Effusion"}


def write_shift_report(cohort, scores, detail, macro, output):
    """Describe observed shifts and the evidence available for each hypothesis."""
    views = cohort["AP/PA"].fillna("Unknown")
    nih = pd.read_csv(ROOT/"reports/validation/subgroup_diseases.csv")
    nih = nih[nih.Axis.eq("View Position")].set_index(["Group", "Disease"])
    lines = ["# CheXpert 외부 검증", "",
             f"정면 영상 {len(cohort)}장. 비교 가능한 공통 소견 {detail.External_AUROC.count()}개. "
             f"외부−NIH 평균 AUROC 차이 {macro.Delta_AUROC:+.4f}, AP 차이 {macro.Delta_AP:+.4f}.",
             "", "## 촬영 방향과 성능", "",
             "|방향|소견|NIH 영상 수|외부 영상 수|NIH AUROC|외부 AUROC|",
             "|---|---|---:|---:|---:|---:|"]
    for view in ("AP", "PA"):
        for disease, column in MAPPING.items():
            valid = views.eq(view) & cohort[column].isin([0, 1])
            y = cohort.loc[valid, column]
            auc = roc_auc_score(y, scores[valid, DISEASES.index(disease)]) if y.nunique()==2 else np.nan
            ref = nih.loc[(view, disease)]
            lines.append(f"|{view}|{disease}|{int(ref.Positive+ref.Negative)}|{len(y)}|{ref.AUROC:.4f}|{auc:.4f}|")
    lines += ["", f"방향 미상 또는 기타 영상 {sum(~views.isin(['AP','PA']))}장. 외부 표본 수는 소견별 유효 라벨 기준이다. "
              "방향별 표본 구성과 같은 방향 안에서의 성능 차이를 함께 비교한다.",
              "", "## 유병률과 평균 정밀도", "",
              "|소견|NIH 유병률|외부 유병률|외부−NIH AP|", "|---|---:|---:|---:|"]
    for row in detail.itertuples():
        lines.append(f"|{row.Disease}|{row.NIH_prevalence:.3f}|{row.Prevalence:.3f}|{row.Delta_AP:+.4f}|")
    paired = detail.dropna(subset=["External_AUROC", "External_AP"])
    if not paired.empty:
        changes = paired.Prevalence - paired.NIH_prevalence
        index = changes.abs().idxmax()
        row = paired.loc[index]
        lines += ["", f"유병률 절대 차이가 가장 큰 소견은 {row.Disease}이며 차이는 {changes[index]:+.4f}이다. "
                  f"같은 소견에서 AP 차이는 {row.Delta_AP:+.4f}, AUROC 차이는 {row.Delta_AUROC:+.4f}였다."]
    lines += ["", "AP는 양성 비율에 영향을 받으므로 유병률 차이가 있는 소견에서는 AP 변화와 AUROC 변화를 함께 해석한다.",
              "", "## 라벨 정의와 평가 대상", "",
              "|NIH 소견|CheXpert 소견|불확실 제외|결측 제외|평가 양성|평가 음성|", "|---|---|---:|---:|---:|---:|"]
    for row in detail.itertuples():
        label = cohort[MAPPING[row.Disease]]
        lines.append(f"|{row.Disease}|{MAPPING[row.Disease]}|{label.eq(-1).sum()}|{label.isna().sum()}|{row.Positive}|{row.Negative}|")
    lines += ["", "제외 건수는 소견별 평가 모집단의 변화를 나타낸다. NIH 자동 라벨과 외부 참조 라벨의 판독 차이, "
              "촬영 조건 및 유병률의 개별 인과 효과는 이 관찰 비교만으로 분리하기 어렵다. "
              "표의 nan은 유효한 양성·음성 쌍이 부족하여 계산할 수 없는 지표다."]
    (output/"domain_shift.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def evaluate(csv, image_root, output, batch_size, device):
    if batch_size < 1:
        raise ValueError("batch-size must be positive")
    source = pd.read_csv(csv)
    if "AP/PA" not in source:
        source["AP/PA"] = "Unknown"
    cohort = source.loc[source["Frontal/Lateral"].eq("Frontal")].copy()
    if cohort.empty or cohort.Path.isna().any() or cohort.Path.duplicated().any():
        raise ValueError("Expected a nonempty frontal cohort with unique image paths")
    paths = [(image_root / p).resolve() for p in cohort.Path]
    if any(not p.is_relative_to(image_root.resolve()) or not p.is_file() for p in paths):
        raise ValueError("Missing image or path outside --image-root; check official CSV path prefix")
    model = FrozenEnsemble(device)
    batches = []
    for start in range(0, len(paths), batch_size):
        batch = []
        for path in paths[start:start+batch_size]:
            with Image.open(path) as image:
                batch.append(image_tensor(image))
        batches.append(model.predict(torch.stack(batch)).numpy())
    scores = np.concatenate(batches)
    reference = pd.read_csv(ROOT/"reports/test_evaluation/test_per_disease_metrics.csv")
    reference = reference.query("Model == 'soft_voting_ensemble' and Method == 'platt'").set_index("Disease")
    rows = []
    for disease, column in MAPPING.items():
        label = cohort[column]
        if not label.dropna().isin([-1,0,1]).all():
            raise ValueError(f"Unexpected labels for {column}")
        valid = label.isin([0,1])
        y = label[valid]
        p = scores[valid, DISEASES.index(disease)]
        auc = ap = np.nan
        if y.nunique() == 2:
            auc, ap = roc_auc_score(y,p), average_precision_score(y,p)
        ref = reference.loc[disease]
        rows.append(dict(Disease=disease, Positive=int(y.sum()), Negative=len(y)-int(y.sum()),
                         Excluded=int((~valid).sum()), Prevalence=y.mean(),
                         NIH_prevalence=ref.Positive_Count/(ref.Positive_Count+ref.Negative_Count),
                         NIH_AUROC=ref.AUROC, External_AUROC=auc, Delta_AUROC=auc-ref.AUROC,
                         NIH_AP=ref.AUPRC, External_AP=ap, Delta_AP=ap-ref.AUPRC))
    output.mkdir(exist_ok=True, parents=True)
    detail = pd.DataFrame(rows)
    detail.to_csv(output/"chexpert_diseases.csv",index=False)
    comparable = detail.dropna(subset=["External_AUROC"])
    macro = comparable[["NIH_AUROC","External_AUROC","Delta_AUROC","NIH_AP","External_AP","Delta_AP"]].mean()
    patients = cohort.Path.str.extract(r"(?:^|/)(patient\d+)(?:/|$)",expand=False)
    if patients.isna().any():
        raise ValueError("Expected official CheXpert patient directory names")
    pd.DataFrame([{**macro.to_dict(), "Eligible_diseases":len(comparable),
                   "Source_images":len(source),"Frontal_images":len(cohort),
                   "Patients":patients.nunique(),"Failed_images":0}]).to_csv(output/"chexpert_macro.csv",index=False)
    write_shift_report(cohort, scores, detail, macro, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv",type=Path,required=True)
    parser.add_argument("--image-root",type=Path,required=True,help="Directory relative to which CSV paths resolve")
    parser.add_argument("--output",type=Path,default=ROOT/"reports/validation")
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    evaluate(args.csv,args.image_root,args.output,args.batch_size,args.device)
