"""Measure peak memory of loading one model and running inference. Run as:

    python -m src.memprobe --model mobilenet_v3_small --ckpt outputs/checkpoints/x.pt

Prints one JSON line. Called automatically by run_all.py in a fresh process.
"""
import argparse
import json
import sys

import psutil


def peak_rss_bytes():
    if sys.platform.startswith("win"):
        return psutil.Process().memory_info().peak_wset
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024  # Linux reports KB


def current_rss_bytes():
    return psutil.Process().memory_info().rss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-classes", type=int, default=6)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--int8", action="store_true")
    args = ap.parse_args()

    import torch

    from src.models import build_model
    from src.utils import configure_quant_engine

    baseline = current_rss_bytes()  # Python + PyTorch loaded, no model yet

    model = build_model(args.model, args.num_classes, pretrained=False)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True))
    model.eval()
    if args.int8:
        configure_quant_engine()
        from src.benchmark import quantize_dynamic_int8

        model = quantize_dynamic_int8(model)

    x = torch.randn(1, 3, args.img_size, args.img_size)
    with torch.inference_mode():
        for _ in range(args.runs):
            model(x)

    peak = peak_rss_bytes()
    print(json.dumps({
        "baseline_rss_mb": baseline / 2**20,
        "peak_rss_mb": peak / 2**20,
        "peak_minus_baseline_mb": (peak - baseline) / 2**20,
    }))


if __name__ == "__main__":
    main()
