"""Render NIH error case overlays and compare replay scores with saved predictions."""
import argparse
import base64
import io
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw
import torch
from cxr_inference import FrozenEnsemble, ROOT


def render(image_dir, cases, output, device):
    model = FrozenEnsemble(device)
    output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(cases)
    for kind, subset in rows.groupby("Error"):
        sheet = Image.new("RGB", (4*280, ((len(subset)+3)//4)*174), "white")
        draw = ImageDraw.Draw(sheet)
        for position, (idx, row) in enumerate(subset.iterrows()):
            name = row["Image Index"]
            with Image.open(image_dir/name) as original:
                result = model.explain(original, row.Disease)
                png = base64.b64decode(result["overlay_base64"])
                stem = f"{kind}_{row.Disease}_{Path(name).stem}"
                (output/(stem+".png")).write_bytes(png)
                x, y = position%4*280, position//4*174
                sheet.paste(original.convert("RGB").resize((136,136)), (x,y))
                sheet.paste(Image.open(io.BytesIO(png)).resize((136,136)), (x+138,y))
                draw.text((x,y+137), f"{row.Disease} {name}", fill="black")
            rows.at[idx,"Replay_probability"] = result["probability"]
            rows.at[idx,"Replay_positive"] = int(result["probability"] >= row.Threshold)
        sheet.save(output/(kind+"_review.jpg"),quality=94)
    rows.to_csv(output/"replay.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir",type=Path,required=True)
    parser.add_argument("--cases",type=Path,default=ROOT/"reports/validation/error_cases.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"data/cam_review")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    render(args.image_dir,args.cases,args.output,args.device)
