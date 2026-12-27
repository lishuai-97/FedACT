"""Client partitions used by the three vision experiments."""

import os
from collections import Counter
from typing import List, Tuple

import numpy as np
from torchvision import datasets, transforms

from .tiny_imagenet import TinyImageNetDataset


def get_tag(dataset, data_dir):
    transform_train = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ]
    )

    if dataset == "CIFAR10":
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=transform_train)
    elif dataset == "CIFAR100":
        train_dataset = datasets.cifar.CIFAR100(
            data_dir, train=True, download=True, transform=transform_train
        )
    elif dataset == "imagenet":
        transform_train = transforms.Compose(
            [
                transforms.RandomRotation(10),  # Random rotation augmentation.
                transforms.RandomCrop(64, padding=4),
                transforms.RandomResizedCrop((224, 224)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize([0.4802, 0.4481, 0.3975], [0.2770, 0.2691, 0.2821]),
            ]
        )
        train_dataset = TinyImageNetDataset(
            root=os.path.join(data_dir, "tiny-imagenet-200"), split="train", transform=transform_train
        )

    else:
        raise ValueError(f"Unknown vision dataset: {dataset}")

    # Retain the original traversal and transforms, including their RNG consumption.
    labels = [train_dataset[i][1] for i in range(len(train_dataset))]
    return labels, np.argsort(np.array(labels))


def data_from_dirichlet(
    dataset: str, dirichlet_alpha: float, num_classes: int, num_clients: int, samples_per_client: int,
    *, data_dir: str, seed: int = 42,
) -> Tuple[List[List[int]], List[float]]:
    """Return each client's indices and the standard deviation of its class counts."""
    # Draw partition indices from a dedicated NumPy generator.
    rng = np.random.default_rng(seed)

    # Build one index pool per class.
    id2targets, sorted_indices = get_tag(dataset, data_dir)
    class_indices = [[] for _ in range(num_classes)]
    for idx in sorted_indices:  # O(N)
        class_indices[id2targets[idx]].append(idx)
    for lst in class_indices:  # Initial shuffle.
        rng.shuffle(lst)
    ptr = np.zeros(num_classes, dtype=int)  # Per-class cursor.

    # Sample the client-by-class Dirichlet probability matrix.
    dirichlet_mat = rng.dirichlet([dirichlet_alpha] * num_classes, size=num_clients)

    # Sample each client's examples.
    data_idx: List[List[int]] = []
    for j in range(num_clients):
        cls_samples = rng.choice(num_classes, size=samples_per_client, p=dirichlet_mat[j])
        client_indices = []
        for cls in cls_samples:
            p = ptr[cls]
            if p >= len(class_indices[cls]):  # Reshuffle an exhausted class pool.
                rng.shuffle(class_indices[cls])
                ptr[cls] = 0
                p = 0
            client_indices.append(class_indices[cls][p])
            ptr[cls] += 1
        data_idx.append(client_indices)

    # Compute the standard deviation of each client's label counts.
    std_list = []
    for indices in data_idx:
        labels = [id2targets[i] for i in indices]
        counts = np.bincount(labels, minlength=num_classes)
        std_list.append(counts.std(ddof=0))

    # Print label histograms for at most the first five clients.
    for idx, samples in enumerate(data_idx[: min(5, num_clients)]):
        print(f"Client {idx} label histogram →", Counter([id2targets[i] for i in samples]))
    print("mean label std:", np.mean(std_list))
    return data_idx, std_list
