"""Read the original Tiny ImageNet layout, using labeled validation images for evaluation."""

import os
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset
from torchvision.datasets.folder import default_loader


class TinyImageNetDataset(Dataset):
    def __init__(self, root, split="train", transform=None):
        self.split = split
        self.transform = transform
        root = Path(root)
        ids = (root / "wnids.txt").read_text().splitlines()
        labels = {nid.strip(): i for i, nid in enumerate(ids)}

        paths, targets = [], []
        if split == "test":
            with (root / "val" / "val_annotations.txt").open() as annotations:
                for line in annotations:
                    filename, nid, *_ = line.split()
                    paths.append(str(root / "val" / "images" / filename))
                    targets.append(labels[nid])
        else:
            # The original split indexes samples in directory and annotation order.
            for nid in os.listdir(root / "train"):
                folder = root / "train" / nid
                with (folder / f"{nid}_boxes.txt").open() as annotations:
                    for line in annotations:
                        filename = line.split()[0]
                        paths.append(str(folder / "images" / filename))
                        targets.append(labels[nid])

        self.data = np.array(paths)
        self.targets = np.array(targets)
        self.classes = set(self.targets)
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image = default_loader(self.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, self.targets[index]
