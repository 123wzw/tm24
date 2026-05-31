import numpy as np
import torch
import logging
from typing import Dict, List, Tuple, Optional

logger = logging.getLogger(__name__)


class GradientClipper:
    def __init__(self,
                 max_norm: float = 1.0,
                 norm_type: float = 2.0,
                 error_if_nonfinite: bool = False):
        self.max_norm = max_norm
        self.norm_type = norm_type
        self.error_if_nonfinite = error_if_nonfinite

    def clip_gradients(self,
                       gradients: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], float]:
        total_norm = self._compute_total_norm(gradients)

        if self.error_if_nonfinite and not torch.isfinite(total_norm):
            raise RuntimeError(f"Gradient norm is non-finite: {total_norm}")

        clip_coef = self.max_norm / (total_norm + 1e-6)
        clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

        clipped_gradients = {}
        for name, grad in gradients.items():
            clipped_gradients[name] = grad * clip_coef_clamped

        return clipped_gradients, total_norm.item()

    def _compute_total_norm(self, gradients: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.norm_type == float('inf'):
            norms = [grad.detach().abs().max() for grad in gradients.values()]
            total_norm = norms[0] if len(norms) == 1 else torch.max(torch.stack(norms))
        else:
            total_norm = torch.norm(
                torch.stack([
                    torch.norm(grad.detach(), self.norm_type)
                    for grad in gradients.values()
                ]),
                self.norm_type
            )
        return total_norm


class OutlierDetector:
    def __init__(self,
                 zscore_threshold: float = 3.0,
                 iqr_factor: float = 1.5,
                 use_mad: bool = True):
        self.zscore_threshold = zscore_threshold
        self.iqr_factor = iqr_factor
        self.use_mad = use_mad

    def detect_outliers(self, norms: List[float]) -> List[int]:
        if len(norms) < 3:
            return []

        norms_np = np.array(norms)

        if self.use_mad:
            median = np.median(norms_np)
            mad = np.median(np.abs(norms_np - median))
            if mad < 1e-10:
                mad = 1e-10
            modified_zscores = 0.6745 * (norms_np - median) / mad
            outliers = np.where(np.abs(modified_zscores) > self.zscore_threshold)[0]
        else:
            mean = np.mean(norms_np)
            std = np.std(norms_np)
            if std < 1e-10:
                std = 1e-10
            zscores = (norms_np - mean) / std
            outliers = np.where(np.abs(zscores) > self.zscore_threshold)[0]

        return list(outliers)

    def iqr_outliers(self, norms: List[float]) -> List[int]:
        if len(norms) < 4:
            return []

        norms_np = np.array(norms)
        q1 = np.percentile(norms_np, 25)
        q3 = np.percentile(norms_np, 75)
        iqr = q3 - q1

        lower_bound = q1 - self.iqr_factor * iqr
        upper_bound = q3 + self.iqr_factor * iqr

        outliers = np.where((norms_np < lower_bound) | (norms_np > upper_bound))[0]
        return list(outliers)


class FedAvgAggregator:
    def __init__(self,
                 enable_clipping: bool = True,
                 max_grad_norm: float = 1.0,
                 enable_outlier_detection: bool = True,
                 zscore_threshold: float = 3.0):
        self.enable_clipping = enable_clipping
        self.max_grad_norm = max_grad_norm
        self.enable_outlier_detection = enable_outlier_detection

        self.clipper = GradientClipper(max_norm=max_grad_norm)
        self.outlier_detector = OutlierDetector(zscore_threshold=zscore_threshold)

        self.malicious_clients = set()
        self.client_suspicion_scores: Dict[str, float] = {}

    def aggregate(self,
                  client_updates: List[Dict[str, torch.Tensor]],
                  sample_counts: List[int],
                  client_ids: Optional[List[str]] = None) -> Tuple[Dict[str, torch.Tensor], Dict]:
        if not client_updates:
            raise ValueError("No client updates provided")

        if len(client_updates) != len(sample_counts):
            raise ValueError("Number of updates must match number of sample counts")

        client_norms = []
        clipped_updates = []

        for i, update in enumerate(client_updates):
            if self.enable_clipping:
                clipped_update, norm = self.clipper.clip_gradients(update)
                clipped_updates.append(clipped_update)
                client_norms.append(norm)
            else:
                clipped_updates.append(update)
                client_norms.append(self._compute_update_norm(update))

        stats = {
            "norms": client_norms,
            "mean_norm": np.mean(client_norms),
            "std_norm": np.std(client_norms),
            "max_norm": np.max(client_norms),
            "min_norm": np.min(client_norms),
            "outlier_indices": [],
            "removed_clients": []
        }

        valid_indices = list(range(len(client_updates)))

        if self.enable_outlier_detection and len(client_updates) >= 3:
            outliers = self.outlier_detector.detect_outliers(client_norms)
            iqr_outliers = self.outlier_detector.iqr_outliers(client_norms)
            all_outliers = list(set(outliers) | set(iqr_outliers))

            stats["outlier_indices"] = all_outliers

            if all_outliers and len(client_updates) - len(all_outliers) >= 2:
                logger.warning(f"Detected {len(all_outliers)} outlier clients: {all_outliers}")
                logger.warning(f"Gradient norms: {[f'{n:.4f}' for n in client_norms]}")

                if client_ids:
                    for idx in all_outliers:
                        client_id = client_ids[idx]
                        self.client_suspicion_scores[client_id] = self.client_suspicion_scores.get(client_id, 0) + 1
                        if self.client_suspicion_scores[client_id] >= 3:
                            self.malicious_clients.add(client_id)
                            logger.warning(f"Client {client_id} marked as potentially malicious")

                valid_indices = [i for i in valid_indices if i not in all_outliers]
                stats["removed_clients"] = all_outliers

        valid_updates = [clipped_updates[i] for i in valid_indices]
        valid_samples = [sample_counts[i] for i in valid_indices]

        if not valid_updates:
            logger.warning("No valid clients remaining after outlier removal, using all clients")
            valid_updates = clipped_updates
            valid_samples = sample_counts

        total_samples = sum(valid_samples)
        weights = [count / total_samples for count in valid_samples]

        aggregated_model = {}

        for param_name in valid_updates[0].keys():
            weighted_sum = None

            for i, update in enumerate(valid_updates):
                param = update[param_name]
                weight = weights[i]

                if weighted_sum is None:
                    weighted_sum = param.clone() * weight
                else:
                    weighted_sum += param * weight

            aggregated_model[param_name] = weighted_sum

        stats["clients_used"] = len(valid_indices)
        stats["clients_total"] = len(client_updates)

        logger.info(f"Aggregation complete: used {stats['clients_used']}/{stats['clients_total']} clients")
        logger.info(f"Gradient norm stats: mean={stats['mean_norm']:.4f}, std={stats['std_norm']:.4f}")

        return aggregated_model, stats

    def _compute_update_norm(self, update: Dict[str, torch.Tensor]) -> float:
        total_norm_sq = 0.0
        for param in update.values():
            total_norm_sq += torch.sum(param ** 2).item()
        return np.sqrt(total_norm_sq)

    def compute_model_difference(self,
                                 global_model: Dict[str, torch.Tensor],
                                 client_model: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        diff = {}
        for param_name in global_model.keys():
            diff[param_name] = client_model[param_name] - global_model[param_name]
        return diff

    def apply_update(self,
                     global_model: Dict[str, torch.Tensor],
                     update: Dict[str, torch.Tensor],
                     learning_rate: float = 1.0) -> Dict[str, torch.Tensor]:
        new_model = {}
        for param_name in global_model.keys():
            new_model[param_name] = global_model[param_name] + learning_rate * update[param_name]
        return new_model

    def is_client_malicious(self, client_id: str) -> bool:
        return client_id in self.malicious_clients

    def get_suspicion_score(self, client_id: str) -> float:
        return self.client_suspicion_scores.get(client_id, 0.0)
