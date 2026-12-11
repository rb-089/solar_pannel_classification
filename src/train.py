"""Fine-tuning loop: AdamW, cosine annealing, early stopping on validation accuracy."""
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn


def run_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for b, (x, y) in enumerate(loader):
            if max_batches is not None and b >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / max(n, 1), correct / max(n, 1)


def train_model(model, loaders, device, cfg, ckpt_path, log):
    ckpt_path = Path(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_acc, best_epoch, wait, history = -1.0, 0, 0, []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer,
                                    cfg.max_batches)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device, None,
                                    cfg.max_batches)
        scheduler.step()
        secs = time.time() - t0
        history.append({"epoch": epoch, "lr": lr, "train_loss": tr_loss, "train_acc": tr_acc,
                        "val_loss": va_loss, "val_acc": va_acc, "seconds": secs})
        log(f"  epoch {epoch:2d}/{cfg.epochs}  train loss {tr_loss:.4f} acc {tr_acc:.4f}  "
            f"val loss {va_loss:.4f} acc {va_acc:.4f}  ({secs:.0f}s)")
        if va_acc > best_acc:
            best_acc, best_epoch, wait = va_acc, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            wait += 1
            if wait >= cfg.patience:
                log(f"  early stopping: no validation improvement for {cfg.patience} epochs")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return history, best_acc, best_epoch


def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
