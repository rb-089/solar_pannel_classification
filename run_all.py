"""Run the full experiment: split -> train -> evaluate -> CPU benchmark -> report.

Examples
    python run_all.py --data data --smoke-test      # 2-3 minute check that everything works
    python run_all.py --data data                   # full run (the paper's protocol)
    python run_all.py --data data --seeds 42 43 44  # repeat training with 3 seeds
"""
import argparse
import gc
import time
from pathlib import Path

from src.config import DISPLAY_NAMES, MODEL_ORDER, Config
from src.data import prepare_data
from src.utils import (configure_quant_engine, default_workers, get_logger, hardware_info,
                       save_json, set_seed)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data", help="folder containing the Kaggle dataset")
    ap.add_argument("--out", default=None, help="output folder (default: outputs)")
    ap.add_argument("--models", nargs="+", default=MODEL_ORDER, choices=MODEL_ORDER)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42],
                    help="training seeds; the data split always uses seed 42")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=None, help="DataLoader workers")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU threads for timing (default: PyTorch's choice)")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"],
                    help="device for training (benchmarks always run on CPU)")
    ap.add_argument("--skip-train", action="store_true",
                    help="reuse saved checkpoints instead of training again")
    ap.add_argument("--no-memory", action="store_true", help="skip the peak-memory probe")
    ap.add_argument("--smoke-test", action="store_true",
                    help="1 epoch, 2 batches, short timing: checks the pipeline only")
    return ap.parse_args()


def pick_device(choice):
    import torch

    if choice == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested but no CUDA GPU is available.")
    if choice == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps was requested but Apple MPS is not available.")
    return choice


def main():
    a = parse_args()
    cfg = Config(epochs=a.epochs, batch_size=a.batch_size, seeds=a.seeds)
    if a.smoke_test:
        cfg.epochs, cfg.max_batches = 1, 2
        cfg.warmup, cfg.runs, cfg.rounds, cfg.mem_runs = 2, 5, 1, 2
    out = Path(a.out or ("outputs_smoke" if a.smoke_test else "outputs")).resolve()
    log = get_logger(out).info

    import torch

    engine = configure_quant_engine()
    if a.threads:
        torch.set_num_threads(a.threads)
    hw = hardware_info()
    save_json(hw, out / "hardware.json")
    save_json(cfg.to_dict(), out / "config.json")
    log(f"CPU: {hw['cpu']} | {hw['torch_threads']} threads | RAM {hw['ram_gb']} GB | "
        f"PyTorch {hw['torch']} | quantized engine: {engine}")

    root, splits, classes, stats = prepare_data(a.data, out, cfg.split, cfg.split_seed, log)
    log(f"Dataset folder: {root}")
    log(f"Classes ({len(classes)}): {', '.join(classes)}")
    for r in stats:
        log(f"  {r['class']:<20} train {r['train']:>4}  val {r['val']:>4}  "
            f"test {r['test']:>4}  total {r['total']:>5}")

    device = pick_device(a.device)
    workers = a.workers if a.workers is not None else default_workers()
    log(f"Training device: {device} | DataLoader workers: {workers}")
    if a.smoke_test:
        log("SMOKE TEST: numbers from this run are meaningless; it only checks the pipeline.")

    from src import benchmark as bm
    from src.evaluate import classification_metrics, predict
    from src.models import build_model, count_params
    from src.torch_data import build_loaders
    from src.train import save_history, train_model

    for seed in cfg.seeds:
        for name in a.models:
            tag = f"{name}_seed{seed}"
            log(f"=== {DISPLAY_NAMES[name]} (seed {seed}) ===")
            set_seed(seed)
            loaders = build_loaders(root, splits, classes, cfg.batch_size, workers, seed,
                                    cfg.img_size, cfg.resize)
            ckpt = out / "checkpoints" / f"{tag}.pt"

            training = {}
            if a.skip_train and ckpt.exists():
                model = build_model(name, len(classes), pretrained=False)
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                model.to(device)
                log(f"  loaded checkpoint {ckpt.name}")
            else:
                model = build_model(name, len(classes), pretrained=True)
                t0 = time.time()
                hist, best_acc, best_ep = train_model(model, loaders, device, cfg, ckpt, log)
                training = {"best_val_acc": best_acc, "best_epoch": best_ep,
                            "epochs_run": len(hist), "train_seconds": time.time() - t0}
                save_history(hist, out / "logs" / f"history_{tag}.csv")
                log(f"  best validation accuracy {best_acc * 100:.2f}% at epoch {best_ep}")

            # --- accuracy, fp32 and INT8 -------------------------------------------------
            yt, yp = predict(model, loaders["test"], device, cfg.max_batches)
            m32 = classification_metrics(yt, yp, classes)
            log(f"  test accuracy {m32['accuracy'] * 100:.2f}%  macro-F1 {m32['macro_f1']:.4f}")

            model = model.cpu().eval()
            qmodel = bm.quantize_dynamic_int8(model)
            yt, yp = predict(qmodel, loaders["test"], "cpu", cfg.max_batches)
            m8 = classification_metrics(yt, yp, classes)
            log(f"  INT8 test accuracy {m8['accuracy'] * 100:.2f}%  macro-F1 {m8['macro_f1']:.4f}")

            # free DataLoader workers before timing so they do not steal CPU time
            del loaders
            gc.collect()

            # --- static cost --------------------------------------------------------------
            params = count_params(model)
            lin = bm.count_linear_params(model)
            macs, macs_method = bm.count_macs(model, cfg.img_size)
            size32, size8 = bm.state_dict_size_mb(model), bm.state_dict_size_mb(qmodel)
            log(f"  params {params / 1e6:.3f} M | GMACs {macs / 1e9:.4f} ({macs_method}) | "
                f"size {size32:.2f} -> {size8:.2f} MB")

            # --- latency ------------------------------------------------------------------
            lat = bm.measure_latency_pair(model, qmodel, cfg.img_size, cfg.warmup, cfg.runs,
                                          cfg.rounds)
            log(f"  latency fp32 mean {lat['fp32']['mean_ms']:.2f} ms  p95 "
                f"{lat['fp32']['p95_ms']:.2f} ms | INT8 mean {lat['int8']['mean_ms']:.2f} ms")

            # --- memory -------------------------------------------------------------------
            mem = None
            if not a.no_memory:
                mem = {k: bm.measure_peak_memory(name, ckpt.resolve(), len(classes), k == "int8",
                                                 cfg.img_size, cfg.mem_runs)
                       for k in ("fp32", "int8")}
                for k, v in mem.items():
                    if "error" in v:
                        log(f"  WARNING: memory probe ({k}) failed: {v['error'][:300]}")
                    else:
                        log(f"  peak RAM {k}: {v['peak_rss_mb']:.0f} MB")

            save_json({
                "model": name, "display_name": DISPLAY_NAMES[name], "seed": seed,
                "classes": classes, "smoke_test": a.smoke_test, "training": training,
                "fp32": m32, "int8": m8, "params": params, "linear_params": lin,
                "gmacs": macs / 1e9, "macs_method": macs_method,
                "size_mb": {"fp32": size32, "int8": size8},
                "latency": lat, "memory": mem,
            }, out / "metrics" / f"{tag}.json")
            del model, qmodel
            gc.collect()

    from src.report import make_report

    make_report(out, log)
    log(f"Done. Open {out / 'paper_numbers.md'} for every number the paper needs.")


if __name__ == "__main__":
    main()
