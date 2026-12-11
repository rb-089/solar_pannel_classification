"""Classify one panel image with a trained model.

    python predict.py --image my_panel.jpg
    python predict.py --image my_panel.jpg --model shufflenet_v2_x0_5 --int8
"""
import argparse
from pathlib import Path

import torch
from PIL import Image

from src.config import MODEL_ORDER
from src.models import build_model
from src.torch_data import build_transforms
from src.utils import configure_quant_engine, load_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="mobilenet_v3_small", choices=MODEL_ORDER)
    ap.add_argument("--out", default="outputs", help="output folder of run_all.py")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--int8", action="store_true", help="use the INT8 dynamic-quantized model")
    a = ap.parse_args()

    out = Path(a.out)
    classes = load_json(out / "splits_meta.json")["classes"]
    ckpt = out / "checkpoints" / f"{a.model}_seed{a.seed}.pt"
    model = build_model(a.model, len(classes), pretrained=False)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    if a.int8:
        configure_quant_engine()
        from src.benchmark import quantize_dynamic_int8

        model = quantize_dynamic_int8(model)

    _, eval_tf = build_transforms()
    with Image.open(a.image) as im:
        x = eval_tf(im.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    for i in probs.argsort(descending=True).tolist():
        print(f"{classes[i]:<20} {probs[i].item() * 100:6.2f}%")


if __name__ == "__main__":
    main()
