"""Test-set prediction and classification metrics."""


def predict(model, loader, device, max_batches=None):
    import torch

    model.eval()
    ys, ps = [], []
    with torch.inference_mode():
        for b, (x, y) in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            out = model(x.to(device))
            ps.append(out.argmax(1).cpu())
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def classification_metrics(y_true, y_pred, classes):
    """Accuracy, macro-F1 and per-class precision/recall/F1 plus confusion matrix."""
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                                 precision_recall_fscore_support)

    labels = list(range(len(classes)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 zero_division=0)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                   zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted",
                                      zero_division=0)),
        "per_class": {
            cls: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                  "support": int(s[i])}
            for i, cls in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
