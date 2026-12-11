"""Check that Python packages, the dataset and the pretrained weights are ready.

    python check_setup.py --data data
"""
import argparse
import importlib
import sys

PACKAGES = ["torch", "torchvision", "numpy", "sklearn", "matplotlib", "PIL", "psutil", "thop"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--skip-weights", action="store_true",
                    help="do not try to download the ImageNet weights")
    a = ap.parse_args()
    ok = True

    print(f"Python {sys.version.split()[0]}")
    for p in PACKAGES:
        try:
            mod = importlib.import_module(p)
            print(f"  [ok] {p} {getattr(mod, '__version__', '')}")
        except Exception as e:
            optional = p == "thop"
            print(f"  [{'warn' if optional else 'MISSING'}] {p}: {e}")
            ok = ok and optional

    if ok:
        from src.utils import configure_quant_engine, hardware_info

        configure_quant_engine()
        hw = hardware_info()
        print(f"\nCPU: {hw['cpu']} ({hw['physical_cores']} cores), RAM {hw['ram_gb']} GB, "
              f"{hw['os']}")
        print(f"GPU for training: {hw['gpu'] or 'none (training will use the CPU)'}")
        print(f"Quantized engine: {hw['quant_engine']}")

    try:
        from src.data import find_dataset_root, scan_images

        root = find_dataset_root(a.data)
        items, classes, skipped = scan_images(root, verify=False)
        print(f"\nDataset found: {root}")
        print(f"  {len(items)} images in {len(classes)} classes: {', '.join(classes)}")
        if len(classes) != 6:
            print("  [warn] expected 6 classes; check that you extracted the right folder")
    except Exception as e:
        ok = False
        print(f"\n[MISSING] dataset: {e}")

    if ok and not a.skip_weights:
        from src.config import MODEL_ORDER
        from src.models import build_model

        print("\nDownloading / checking ImageNet weights ...")
        for name in MODEL_ORDER:
            try:
                build_model(name, 6, pretrained=True)
                print(f"  [ok] {name}")
            except Exception as e:
                ok = False
                print(f"  [FAILED] {name}: {e}")

    if ok:
        print(f"\nAll checks passed. Next: python run_all.py --data {a.data} --smoke-test")
    else:
        print("\nFix the items marked MISSING or FAILED above, then run this check again.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
