"""Dataset discovery, stratified 70/15/15 split and class statistics.

This module does not import PyTorch, so it can be used and tested on its own.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .utils import load_json, save_json

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}


def _image_files(folder: Path):
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]


def find_dataset_root(path):
    """Return the folder whose sub-folders are the classes.

    Works whether you point it at the extracted Kaggle folder, its parent, or the
    class folder directly (e.g. data/, data/solar-panel-images/ or
    data/Faulty_solar_panel/).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset path '{path}' does not exist. Download the Kaggle dataset and "
            "extract it there (see README.md, step 3)."
        )
    candidates = [path] + [p for p in path.rglob("*") if p.is_dir()]
    best, best_count = None, 0
    for d in candidates:
        try:
            subdirs = [s for s in d.iterdir() if s.is_dir()]
        except PermissionError:
            continue
        counts = [len(_image_files(s)) for s in subdirs]
        with_images = [c for c in counts if c > 0]
        if len(with_images) >= 2 and sum(with_images) > best_count:
            best, best_count = d, sum(with_images)
    if best is None:
        raise FileNotFoundError(
            f"No class folders with images were found under '{path}'. Expected "
            "something like <path>/Faulty_solar_panel/Clean/*.jpg"
        )
    return best


def scan_images(root, verify=True):
    """List (relative_path, class_name) for every readable image under root/<class>/."""
    root = Path(root)
    classes = sorted(d.name for d in root.iterdir() if d.is_dir() and _image_files(d))
    items, skipped = [], []
    for cls in classes:
        for img_path in sorted(_image_files(root / cls)):
            if verify:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception:
                    skipped.append(str(img_path))
                    continue
            items.append((img_path.relative_to(root).as_posix(), cls))
    return items, classes, skipped


def make_splits(items, ratios=(0.70, 0.15, 0.15), seed=42):
    """Stratified train/val/test split. Returns {'train': [...], 'val': [...], 'test': [...]}."""
    from sklearn.model_selection import train_test_split

    train_r, val_r, test_r = ratios
    if abs(train_r + val_r + test_r - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.")
    paths = [p for p, _ in items]
    labels = [c for _, c in items]
    p_train, p_tmp, y_train, y_tmp = train_test_split(
        paths, labels, test_size=val_r + test_r, stratify=labels, random_state=seed
    )
    p_val, p_test, y_val, y_test = train_test_split(
        p_tmp, y_tmp, test_size=test_r / (val_r + test_r), stratify=y_tmp, random_state=seed
    )
    return {
        "train": list(zip(p_train, y_train)),
        "val": list(zip(p_val, y_val)),
        "test": list(zip(p_test, y_test)),
    }


def save_splits(splits, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        for split_name in ("train", "val", "test"):
            for rel, label in splits[split_name]:
                w.writerow([rel, label, split_name])


def load_splits(path):
    splits = defaultdict(list)
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            splits[row["split"]].append((row["path"], row["label"]))
    return dict(splits)


def dataset_stats(splits, classes):
    """Per-class image counts for each split, plus a total row."""
    rows = []
    totals = Counter()
    for cls in classes:
        row = {"class": cls}
        for s in ("train", "val", "test"):
            row[s] = sum(1 for _, c in splits[s] if c == cls)
        row["total"] = row["train"] + row["val"] + row["test"]
        totals.update({k: row[k] for k in ("train", "val", "test", "total")})
        rows.append(row)
    rows.append({"class": "Total", **{k: totals[k] for k in ("train", "val", "test", "total")}})
    return rows


def save_stats_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["class", "train", "val", "test", "total"])
        w.writeheader()
        w.writerows(rows)


def prepare_data(data_path, out_dir, ratios=(0.70, 0.15, 0.15), seed=42, log=print):
    """Find the dataset, create (or reuse) the split, and write statistics.

    The split is saved once and reused, so every model and every training seed is
    evaluated on exactly the same test images.
    """
    out_dir = Path(out_dir)
    root = find_dataset_root(data_path)
    split_csv = out_dir / "splits.csv"
    meta_json = out_dir / "splits_meta.json"

    if split_csv.exists() and meta_json.exists():
        meta = load_json(meta_json)
        if Path(meta["root"]).resolve() == root.resolve() and meta.get("seed") == seed:
            splits = load_splits(split_csv)
            classes = meta["classes"]
            log(f"Reusing existing split from {split_csv}")
        else:
            raise RuntimeError(
                f"{split_csv} was made from a different dataset folder or seed. "
                "Delete it (or use another --out folder) to create a new split."
            )
    else:
        items, classes, skipped = scan_images(root)
        if skipped:
            log(f"Skipped {len(skipped)} unreadable image(s); listed in skipped_images.txt")
            (out_dir / "skipped_images.txt").parent.mkdir(parents=True, exist_ok=True)
            (out_dir / "skipped_images.txt").write_text("\n".join(skipped), encoding="utf-8")
        splits = make_splits(items, ratios, seed)
        save_splits(splits, split_csv)
        save_json({"root": str(root.resolve()), "seed": seed, "ratios": list(ratios),
                   "classes": classes}, meta_json)
        log(f"Created stratified split ({ratios}) with seed {seed}: {split_csv}")

    stats = dataset_stats(splits, classes)
    save_stats_csv(stats, out_dir / "tables" / "dataset_stats.csv")
    return root, splits, classes, stats
