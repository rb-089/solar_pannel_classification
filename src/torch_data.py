"""PyTorch dataset, transforms and data loaders."""
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class PanelDataset(Dataset):
    def __init__(self, root, rows, class_to_idx, transform):
        self.root = Path(root)
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        rel, label = self.rows[i]
        with Image.open(self.root / rel) as im:
            img = im.convert("RGB")
        return self.transform(img), self.class_to_idx[label]


def build_transforms(img_size=224, resize=256):
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    train_tf = transforms.Compose([
        transforms.Resize((resize, resize)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15),
        transforms.ToTensor(),
        norm,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        norm,
    ])
    return train_tf, eval_tf


def _seed_worker(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def build_loaders(root, splits, classes, batch_size, workers, seed, img_size=224, resize=256):
    class_to_idx = {c: i for i, c in enumerate(classes)}
    train_tf, eval_tf = build_transforms(img_size, resize)
    g = torch.Generator()
    g.manual_seed(seed)
    common = dict(num_workers=workers, worker_init_fn=_seed_worker,
                  pin_memory=torch.cuda.is_available())
    return {
        "train": DataLoader(PanelDataset(root, splits["train"], class_to_idx, train_tf),
                            batch_size=batch_size, shuffle=True, generator=g, **common),
        "val": DataLoader(PanelDataset(root, splits["val"], class_to_idx, eval_tf),
                          batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(PanelDataset(root, splits["test"], class_to_idx, eval_tf),
                           batch_size=batch_size, shuffle=False, **common),
    }
