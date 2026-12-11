"""Turn the per-model metric files into tables (CSV + LaTeX), figures and a numbers sheet.

Run on its own after an experiment with:  python -m src.report --out outputs
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .config import DISPLAY_NAMES, LATEX_NAMES, MODEL_ORDER, SHORT_NAMES  # noqa: E402

COLORS = {"mobilenet_v3_small": "#1f77b4", "squeezenet1_1": "#ff7f0e",
          "shufflenet_v2_x0_5": "#2ca02c"}


# ----------------------------------------------------------------------------- loading
def load_metrics(out_dir):
    files = sorted((Path(out_dir) / "metrics").glob("*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in files]


def _get(d, *keys, default=None):
    for k in keys:
        if d is None or k not in d:
            return default
        d = d[k]
    return d


def _row(m):
    """Flatten one metrics file into the numbers used by tables and figures."""
    lat32, lat8 = m["latency"]["fp32"], m["latency"]["int8"]
    s32, s8 = m["size_mb"]["fp32"], m["size_mb"]["int8"]
    mem32 = _get(m, "memory", "fp32", "peak_rss_mb")
    mem8 = _get(m, "memory", "int8", "peak_rss_mb")
    return {
        "acc": m["fp32"]["accuracy"] * 100,
        "f1": m["fp32"]["macro_f1"],
        "acc_int8": m["int8"]["accuracy"] * 100,
        "f1_int8": m["int8"]["macro_f1"],
        "params_m": m["params"] / 1e6,
        "linear_params_m": m["linear_params"] / 1e6,
        "size_fp32": s32,
        "size_int8": s8,
        "d_size_pct": (s8 - s32) / s32 * 100,
        "gmacs": m["gmacs"],
        "lat_mean": lat32["mean_ms"],
        "lat_median": lat32["median_ms"],
        "lat_p95": lat32["p95_ms"],
        "lat_std": lat32["std_ms"],
        "thr": lat32["throughput_ips"],
        "lat8_mean": lat8["mean_ms"],
        "lat8_p95": lat8["p95_ms"],
        "d_lat_pct": (lat8["mean_ms"] - lat32["mean_ms"]) / lat32["mean_ms"] * 100,
        "noise_cv": lat32.get("round_to_round_cv_pct", float("nan")),
        "mem_fp32": mem32 if mem32 is not None else float("nan"),
        "mem_int8": mem8 if mem8 is not None else float("nan"),
        "best_epoch": _get(m, "training", "best_epoch", default=float("nan")),
        "train_minutes": _get(m, "training", "train_seconds", default=float("nan")) / 60
        if _get(m, "training", "train_seconds") is not None else float("nan"),
    }


def aggregate(metrics):
    """{model: {field: (mean, std, n)}} over training seeds, in MODEL_ORDER."""
    by_model = {}
    for m in metrics:
        by_model.setdefault(m["model"], []).append(_row(m))
    agg = {}
    for name in [n for n in MODEL_ORDER if n in by_model] + \
            [n for n in by_model if n not in MODEL_ORDER]:
        rows = by_model[name]
        agg[name] = {}
        for k in rows[0]:
            vals = np.array([r[k] for r in rows], dtype=float)
            vals = vals[~np.isnan(vals)]
            if len(vals) == 0:
                agg[name][k] = (float("nan"), float("nan"), 0)
            else:
                agg[name][k] = (float(vals.mean()),
                                float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, len(vals))
    return agg


# ----------------------------------------------------------------------------- formatting
def _fmt(v, nd, std=None, n=1, latex=False):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--" if latex else "n/a"
    s = f"{v:.{nd}f}"
    if n > 1 and std is not None:
        s += (f" $\\pm$ {std:.{nd}f}" if latex else f" ± {std:.{nd}f}")
    return s


def _best(agg, key, mode):
    vals = {k: v[key][0] for k, v in agg.items() if not np.isnan(v[key][0])}
    if not vals:
        return None
    return (max if mode == "max" else min)(vals, key=vals.get)


def _cell(agg, name, key, nd, bold_key=None, latex=True, show_std=True):
    mean, std, n = agg[name][key]
    s = _fmt(mean, nd, std if show_std else None, n, latex)
    if latex and bold_key == name:
        s = f"\\textbf{{{s}}}"
    return s


# ----------------------------------------------------------------------------- tables
def write_summary_csv(agg, path):
    fields = list(next(iter(agg.values())).keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["model"]
        for k in fields:
            header += [k, f"{k}_std"]
        header.append("n_seeds")
        w.writerow(header)
        for name, d in agg.items():
            row = [DISPLAY_NAMES.get(name, name)]
            for k in fields:
                row += [round(d[k][0], 6), round(d[k][1], 6)]
            row.append(d["acc"][2])
            w.writerow(row)


def write_per_class_csv(metrics, path):
    first = {}
    for m in metrics:
        first.setdefault(m["model"], m)
    names = [n for n in MODEL_ORDER if n in first]
    classes = first[names[0]]["classes"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "support"] + [f"{DISPLAY_NAMES[n]} {k}" for n in names
                                           for k in ("precision", "recall", "f1")])
        for c in classes:
            pc0 = first[names[0]]["fp32"]["per_class"][c]
            row = [c, pc0["support"]]
            for n in names:
                pc = first[n]["fp32"]["per_class"][c]
                row += [round(pc["precision"], 4), round(pc["recall"], 4), round(pc["f1"], 4)]
            w.writerow(row)


def latex_tables(agg, metrics, stats_rows):
    names = list(agg.keys())
    L = []
    L.append("% Generated by src/report.py -- paste into the paper.\n"
             "% Requires \\usepackage{booktabs} and \\usepackage{adjustbox}.\n")

    # dataset
    if stats_rows:
        L.append("\\begin{table}[t]\n  \\centering\n"
                 "  \\caption{Images per class in each split.}\n  \\label{tab:data}\n"
                 "  \\begin{tabular}{lrrrr}\n    \\toprule\n"
                 "    Class & Train & Validation & Test & Total \\\\\n    \\midrule")
        for r in stats_rows:
            if r["class"] == "Total":
                L.append("    \\midrule")
            L.append(f"    {r['class']} & {r['train']} & {r['val']} & {r['test']} & "
                     f"{r['total']} \\\\")
        L.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")

    # classification
    ba, bf = _best(agg, "acc", "max"), _best(agg, "f1", "max")
    L.append("\\begin{table}[t]\n  \\centering\n"
             "  \\caption{Test-set classification results.}\n  \\label{tab:cls}\n"
             "  \\begin{tabular}{lcc}\n    \\toprule\n"
             "    Model & Accuracy (\\%) & Macro-F1 \\\\\n    \\midrule")
    for n in names:
        L.append(f"    {LATEX_NAMES.get(n, n)} & {_cell(agg, n, 'acc', 2, ba)} & "
                 f"{_cell(agg, n, 'f1', 4, bf)} \\\\")
    L.append("    \\bottomrule\n  \\end{tabular}\n\\end{table}\n")

    # deployment
    has_mem = any(not np.isnan(agg[n]["mem_fp32"][0]) for n in names)
    cols = "lcccccc" + ("c" if has_mem else "")
    head1 = "    Model & Params & Size & GMACs & Mean latency & p95 latency & Throughput"
    head2 = "          & (M)    & (MB) &       & (ms)         & (ms)        & (img/s)"
    if has_mem:
        head1 += " & Peak RAM"
        head2 += " & (MB)"
    L.append("\\begin{table}[t]\n  \\centering\n"
             "  \\caption{Deployment metrics in fp32 on CPU at batch size 1.}\n"
             "  \\label{tab:deploy}\n  \\begin{adjustbox}{max width=\\linewidth}\n"
             f"  \\begin{{tabular}}{{{cols}}}\n    \\toprule\n{head1} \\\\\n{head2} \\\\\n"
             "    \\midrule")
    b = {k: _best(agg, k, mode) for k, mode in
         [("params_m", "min"), ("size_fp32", "min"), ("gmacs", "min"), ("lat_mean", "min"),
          ("lat_p95", "min"), ("thr", "max"), ("mem_fp32", "min")]}
    for n in names:
        cells = [_cell(agg, n, "params_m", 2, b["params_m"], show_std=False),
                 _cell(agg, n, "size_fp32", 2, b["size_fp32"], show_std=False),
                 _cell(agg, n, "gmacs", 4, b["gmacs"], show_std=False),
                 _cell(agg, n, "lat_mean", 2, b["lat_mean"]),
                 _cell(agg, n, "lat_p95", 2, b["lat_p95"]),
                 _cell(agg, n, "thr", 1, b["thr"])]
        if has_mem:
            cells.append(_cell(agg, n, "mem_fp32", 0, b["mem_fp32"]))
        L.append(f"    {LATEX_NAMES.get(n, n)} & " + " & ".join(cells) + " \\\\")
    L.append("    \\bottomrule\n  \\end{tabular}\n  \\end{adjustbox}\n\\end{table}\n")

    # quantization
    L.append("\\begin{table}[t]\n  \\centering\n"
             "  \\caption{Effect of INT8 dynamic quantization (CPU, batch size 1).}\n"
             "  \\label{tab:quant}\n  \\begin{adjustbox}{max width=\\linewidth}\n"
             "  \\begin{tabular}{lccccc}\n    \\toprule\n"
             "    Model & Size fp32$\\to$INT8 (MB) & $\\Delta$ size & "
             "Latency fp32$\\to$INT8 (ms) & $\\Delta$ latency & "
             "Accuracy fp32$\\to$INT8 (\\%) \\\\\n    \\midrule")
    for n in names:
        a = agg[n]
        L.append(
            f"    {LATEX_NAMES.get(n, n)} & {a['size_fp32'][0]:.2f}$\\to${a['size_int8'][0]:.2f}"
            f" & ${a['d_size_pct'][0]:+.1f}\\%$ & {a['lat_mean'][0]:.2f}$\\to${a['lat8_mean'][0]:.2f}"
            f" & ${a['d_lat_pct'][0]:+.1f}\\%$ & {a['acc'][0]:.2f}$\\to${a['acc_int8'][0]:.2f} \\\\")
    L.append("    \\bottomrule\n  \\end{tabular}\n  \\end{adjustbox}\n\\end{table}\n")

    # per-class F1
    first = {}
    for m in metrics:
        first.setdefault(m["model"], m)
    classes = first[names[0]]["classes"]
    L.append("\\begin{table}[t]\n  \\centering\n"
             "  \\caption{Per-class F1 on the test split.}\n  \\label{tab:perclass}\n"
             "  \\begin{adjustbox}{max width=\\linewidth}\n"
             f"  \\begin{{tabular}}{{lc{'c' * len(names)}}}\n    \\toprule\n"
             "    Class & Test images & " + " & ".join(LATEX_NAMES.get(n, n) for n in names)
             + " \\\\\n    \\midrule")
    for c in classes:
        sup = first[names[0]]["fp32"]["per_class"][c]["support"]
        vals = [first[n]["fp32"]["per_class"][c]["f1"] for n in names]
        L.append(f"    {c} & {sup} & " + " & ".join(f"{v:.3f}" for v in vals) + " \\\\")
    L.append("    \\bottomrule\n  \\end{tabular}\n  \\end{adjustbox}\n\\end{table}\n")
    return "\n".join(L)


# ----------------------------------------------------------------------------- figures
def fig_results(agg, path_base):
    names = list(agg.keys())
    short = [SHORT_NAMES.get(n, n) for n in names]
    col = [COLORS.get(n, "gray") for n in names]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))

    x = np.arange(len(names))
    acc = [agg[n]["acc"][0] for n in names]
    f1 = [agg[n]["f1"][0] * 100 for n in names]
    ax[0].bar(x - 0.18, acc, 0.36, color=col, label="Accuracy")
    ax[0].bar(x + 0.18, f1, 0.36, color="lightgray", edgecolor="gray", label="Macro-F1")
    ax[0].set_xticks(x, short)
    ax[0].set_ylabel("Score (%)")
    lo = min(acc + f1)
    ax[0].set_ylim(max(0, lo - 10), 100)
    ax[0].set_title("(a) Accuracy vs. macro-F1", fontsize=10)
    ax[0].legend(fontsize=8)

    lat = [agg[n]["lat_mean"][0] for n in names]
    size = [agg[n]["size_fp32"][0] for n in names]
    ax[1].scatter(lat, acc, s=[s * 60 for s in size], c=col, alpha=0.6, edgecolors="k")
    for i, n in enumerate(names):
        ax[1].annotate(f"{short[i]} {size[i]:.2f} MB", (lat[i], acc[i]),
                       textcoords="offset points", xytext=(8, 6), fontsize=8)
    ax[1].set_xlabel("Mean latency (ms)")
    ax[1].set_ylabel("Accuracy (%)")
    ax[1].set_title("(b) Accuracy vs. latency (area ~ size)", fontsize=10)
    ax[1].margins(0.25)

    ref = names[0]
    metrics_ = [("params_m", "Params"), ("gmacs", "GMACs"), ("lat_mean", "Latency")]
    w = 0.8 / len(names)
    for i, n in enumerate(names):
        vals = [agg[n][k][0] / agg[ref][k][0] for k, _ in metrics_]
        ax[2].bar(np.arange(3) + (i - (len(names) - 1) / 2) * w, vals, w, color=col[i],
                  label=short[i])
    ax[2].set_xticks(np.arange(3), [lbl for _, lbl in metrics_])
    ax[2].set_ylabel(f"Relative to {short[0]}")
    ax[2].set_title(f"(c) Cost relative to {short[0]}", fontsize=10)
    ax[2].legend(fontsize=8)
    for a in ax:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(f"{path_base}.png", dpi=200)
    fig.savefig(f"{path_base}.pdf")
    plt.close(fig)


def fig_confusion(metrics, path):
    first = {}
    for m in metrics:
        first.setdefault(m["model"], m)
    names = [n for n in MODEL_ORDER if n in first]
    classes = first[names[0]]["classes"]
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.6))
    axes = np.atleast_1d(axes)
    for a, n in zip(axes, names):
        cm = np.array(first[n]["fp32"]["confusion_matrix"], dtype=float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        a.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                a.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=8,
                       color="white" if norm[i, j] > 0.5 else "black")
        a.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
        a.set_yticks(range(len(classes)), classes, fontsize=8)
        a.set_xlabel("Predicted")
        a.set_ylabel("True")
        a.set_title(DISPLAY_NAMES.get(n, n), fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_per_class_f1(metrics, path):
    first = {}
    for m in metrics:
        first.setdefault(m["model"], m)
    names = [n for n in MODEL_ORDER if n in first]
    classes = first[names[0]]["classes"]
    x = np.arange(len(classes))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, n in enumerate(names):
        vals = [first[n]["fp32"]["per_class"][c]["f1"] for c in classes]
        ax.bar(x + (i - (len(names) - 1) / 2) * w, vals, w, color=COLORS.get(n, "gray"),
               label=DISPLAY_NAMES.get(n, n))
    ax.set_xticks(x, classes, rotation=20, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, ncol=len(names))
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_training_curves(out_dir, path):
    logs = sorted((Path(out_dir) / "logs").glob("history_*.csv"))
    seen, curves = set(), []
    for f in logs:
        name = f.stem.replace("history_", "").rsplit("_seed", 1)[0]
        if name in seen:
            continue
        seen.add(name)
        with open(f, encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            curves.append((name, rows))
    if not curves:
        return False
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for name, rows in curves:
        ep = [int(r["epoch"]) for r in rows]
        c = COLORS.get(name, None)
        lbl = DISPLAY_NAMES.get(name, name)
        ax[0].plot(ep, [float(r["train_loss"]) for r in rows], "--", color=c)
        ax[0].plot(ep, [float(r["val_loss"]) for r in rows], "-", color=c, label=lbl)
        ax[1].plot(ep, [float(r["val_acc"]) * 100 for r in rows], "-o", ms=3, color=c,
                   label=lbl)
    ax[0].set_title("Loss (dashed = train, solid = validation)", fontsize=10)
    ax[0].set_xlabel("Epoch")
    ax[1].set_title("Validation accuracy (%)", fontsize=10)
    ax[1].set_xlabel("Epoch")
    for a in ax:
        a.grid(alpha=0.25)
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


# ----------------------------------------------------------------------------- numbers sheet
def numbers_markdown(agg, metrics, stats_rows, hw, cfg):
    L = ["# Numbers for the paper", "",
         "Every value below was measured by this run. Replace the corresponding values in "
         "the paper with these.", ""]
    if hw:
        L += ["## Hardware and software (Section 5)", "",
              f"- CPU: {hw.get('cpu')} ({hw.get('physical_cores')} physical / "
              f"{hw.get('logical_cores')} logical cores)",
              f"- RAM: {hw.get('ram_gb')} GB",
              f"- OS: {hw.get('os')}",
              f"- Python {hw.get('python')}, PyTorch {hw.get('torch')}, torchvision "
              f"{hw.get('torchvision')}",
              f"- PyTorch CPU threads used for timing: {hw.get('torch_threads')}",
              f"- Quantized backend: {hw.get('quant_engine')}",
              f"- GPU used for training: {hw.get('gpu') or 'none (CPU only)'}", "",
              "Suggested sentence: \"All timings were taken with PyTorch "
              f"{hw.get('torch')} on an {hw.get('cpu')} CPU using "
              f"{hw.get('torch_threads')} threads, with no GPU or other accelerator.\"", ""]
    if stats_rows:
        tot = stats_rows[-1]
        L += ["## Dataset (Section 3)", "",
              f"- Total images: {tot['total']} (train {tot['train']}, validation "
              f"{tot['val']}, test {tot['test']})", ""]
        L += ["| Class | Train | Val | Test | Total |", "|---|---|---|---|---|"]
        for r in stats_rows:
            L.append(f"| {r['class']} | {r['train']} | {r['val']} | {r['test']} | {r['total']} |")
        L.append("")
    if cfg:
        L += [f"- Training seeds: {cfg.get('seeds')}; split seed: {cfg.get('split_seed')}", ""]

    L += ["## Results per model", ""]
    hdr = ["Metric"] + [DISPLAY_NAMES.get(n, n) for n in agg]
    L += ["| " + " | ".join(hdr) + " |", "|" + "---|" * len(hdr)]
    spec = [("Test accuracy (%)", "acc", 2), ("Macro-F1", "f1", 4),
            ("Accuracy after INT8 (%)", "acc_int8", 2), ("Macro-F1 after INT8", "f1_int8", 4),
            ("Parameters (M)", "params_m", 2), ("Params in nn.Linear (M)", "linear_params_m", 3),
            ("Size fp32 (MB)", "size_fp32", 2), ("Size INT8 (MB)", "size_int8", 2),
            ("Size change (%)", "d_size_pct", 1), ("GMACs", "gmacs", 4),
            ("Mean latency fp32 (ms)", "lat_mean", 2), ("Median latency fp32 (ms)", "lat_median", 2),
            ("p95 latency fp32 (ms)", "lat_p95", 2), ("Throughput (img/s)", "thr", 1),
            ("Mean latency INT8 (ms)", "lat8_mean", 2), ("Latency change (%)", "d_lat_pct", 1),
            ("Round-to-round timing variation (%)", "noise_cv", 1),
            ("Peak RAM fp32 (MB)", "mem_fp32", 0), ("Peak RAM INT8 (MB)", "mem_int8", 0),
            ("Best epoch", "best_epoch", 0), ("Training time (min)", "train_minutes", 1)]
    for label, key, nd in spec:
        cells = [_fmt(agg[n][key][0], nd, agg[n][key][1], agg[n][key][2]) for n in agg]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += ["", "Notes:",
          "- 'Round-to-round timing variation' is the spread of the mean latency across the "
          "alternating timing rounds. Latency differences smaller than about twice this "
          "value should be described as within measurement noise.",
          "- Peak RAM is the peak resident memory of a fresh Python process that loads "
          "PyTorch and the model and runs inference; it includes PyTorch itself.",
          "- Per-class precision/recall/F1 are in tables/per_class.csv and the confusion "
          "matrices in figures/confusion_matrices.png.", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- main
def make_report(out_dir, log=print):
    out_dir = Path(out_dir)
    metrics = load_metrics(out_dir)
    if not metrics:
        log("No metric files found; nothing to report.")
        return
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    stats_rows = []
    stats_csv = out_dir / "tables" / "dataset_stats.csv"
    if stats_csv.exists():
        with open(stats_csv, encoding="utf-8") as f:
            stats_rows = list(csv.DictReader(f))
    hw_path, cfg_path = out_dir / "hardware.json", out_dir / "config.json"
    hw = json.loads(hw_path.read_text(encoding="utf-8")) if hw_path.exists() else None
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else None

    agg = aggregate(metrics)
    write_summary_csv(agg, out_dir / "tables" / "summary.csv")
    write_per_class_csv(metrics, out_dir / "tables" / "per_class.csv")
    (out_dir / "tables" / "paper_tables.tex").write_text(
        latex_tables(agg, metrics, stats_rows), encoding="utf-8")
    fig_results(agg, out_dir / "figures" / "fig_results")
    fig_confusion(metrics, out_dir / "figures" / "confusion_matrices.png")
    fig_per_class_f1(metrics, out_dir / "figures" / "per_class_f1.png")
    fig_training_curves(out_dir, out_dir / "figures" / "training_curves.png")
    (out_dir / "paper_numbers.md").write_text(
        numbers_markdown(agg, metrics, stats_rows, hw, cfg), encoding="utf-8")
    log(f"Report written: {out_dir / 'paper_numbers.md'}, {out_dir / 'tables'}, "
        f"{out_dir / 'figures'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Rebuild tables and figures from saved metrics.")
    ap.add_argument("--out", default="outputs")
    make_report(ap.parse_args().out)
