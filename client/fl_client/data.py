import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import numpy as np
from typing import Tuple, List


def load_mnist(data_dir: str = "./data"):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )

    return train_dataset, test_dataset


def create_partitions(dataset: Dataset,
                      n_clients: int,
                      partition_type: str = "iid",
                      alpha: float = 0.5) -> List[Subset]:
    n_samples = len(dataset)
    indices = np.arange(n_samples)

    if partition_type == "iid":
        np.random.shuffle(indices)
        partitions = np.array_split(indices, n_clients)
    else:
        labels = np.array([dataset[i][1] for i in range(n_samples)])
        n_classes = len(np.unique(labels))

        class_indices = [indices[labels == c] for c in range(n_classes)]
        for ci in class_indices:
            np.random.shuffle(ci)

        proportions = np.random.dirichlet([alpha] * n_clients, n_classes)

        partitions = [[] for _ in range(n_clients)]
        for c in range(n_classes):
            n_class_samples = len(class_indices[c])
            for i in range(n_clients):
                n_samples_client = int(proportions[c, i] * n_class_samples)
                start = int(proportions[c, :i].sum() * n_class_samples)
                partitions[i].extend(class_indices[c][start:start + n_samples_client])

        partitions = [np.array(p) for p in partitions]

    return [Subset(dataset, p) for p in partitions]


def create_client_dataloader(dataset: Dataset,
                             client_idx: int,
                             n_clients: int,
                             batch_size: int = 32,
                             partition_type: str = "iid") -> Tuple[DataLoader, int]:
    partitions = create_partitions(dataset, n_clients, partition_type)
    client_dataset = partitions[client_idx]

    dataloader = DataLoader(client_dataset, batch_size=batch_size, shuffle=True)
    return dataloader, len(client_dataset)


def create_test_dataloader(dataset: Dataset, batch_size: int = 128) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


class CustomDataset(Dataset):
    def __init__(self, data: np.ndarray, targets: np.ndarray, transform=None):
        self.data = data
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]
        target = self.targets[idx]

        if self.transform:
            sample = self.transform(sample)

        return sample, target
