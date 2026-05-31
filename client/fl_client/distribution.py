import torch
import numpy as np
from torch.utils.data import Dataset, Subset
from typing import Tuple, List, Dict
import logging

logger = logging.getLogger(__name__)


class DataDistributionAnalyzer:
    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def analyze_dataset(self, dataset: Dataset) -> Dict:
        labels = []
        features_sum = None
        features_sq_sum = None
        n_samples = 0

        for i in range(len(dataset)):
            data, target = dataset[i]
            labels.append(target)

            data_np = data.numpy()
            if features_sum is None:
                features_sum = np.zeros_like(data_np)
                features_sq_sum = np.zeros_like(data_np)

            features_sum += data_np
            features_sq_sum += data_np ** 2
            n_samples += 1

        labels = np.array(labels)
        label_counts = np.bincount(labels, minlength=self.num_classes)
        label_distribution = label_counts / n_samples

        feature_mean = features_sum / n_samples
        feature_var = (features_sq_sum / n_samples) - (feature_mean ** 2)
        feature_std = np.sqrt(np.maximum(feature_var, 0))

        non_iid_score = self._calculate_non_iid_score(label_distribution)

        return {
            "label_distribution": label_distribution.tolist(),
            "feature_mean": feature_mean.flatten().tolist(),
            "feature_std": feature_std.flatten().tolist(),
            "non_iid_score": float(non_iid_score),
            "num_classes": self.num_classes,
            "num_samples": n_samples
        }

    def analyze_partition(self, dataset: Dataset, indices: List[int]) -> Dict:
        subset = Subset(dataset, indices)
        return self.analyze_dataset(subset)

    def _calculate_non_iid_score(self, label_distribution: np.ndarray) -> float:
        uniform_dist = np.ones_like(label_distribution) / len(label_distribution)

        kl_div = np.sum(np.where(label_distribution > 0,
                                 label_distribution * np.log(label_distribution / uniform_dist),
                                 0))

        entropy = -np.sum(np.where(label_distribution > 0,
                                   label_distribution * np.log(label_distribution),
                                   0))

        max_entropy = np.log(len(label_distribution))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0

        non_iid_score = 1.0 - normalized_entropy

        return float(non_iid_score)

    def extract_features(self, model, dataloader, device) -> np.ndarray:
        model.eval()
        features = []

        with torch.no_grad():
            for data, _ in dataloader:
                data = data.to(device)

                if hasattr(model, 'features'):
                    feat = model.features(data)
                else:
                    feat = model.conv1(data)
                    feat = torch.nn.functional.relu(feat)
                    feat = torch.nn.functional.max_pool2d(feat, 2)
                    feat = model.conv2(feat)
                    feat = torch.nn.functional.relu(feat)
                    feat = torch.nn.functional.max_pool2d(feat, 2)

                feat = feat.view(feat.size(0), -1)
                features.append(feat.cpu().numpy())

        return np.vstack(features)
