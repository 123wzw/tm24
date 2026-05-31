import torch
import numpy as np
from typing import Dict


class GaussianMechanism:
    def __init__(self, noise_multiplier: float = 1.0, max_grad_norm: float = 1.0):
        self.noise_multiplier = noise_multiplier
        self.max_grad_norm = max_grad_norm

    def add_noise(self, model: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        noisy_model = {}

        for param_name, param in model.items():
            noise = torch.normal(
                mean=0.0,
                std=self.noise_multiplier * self.max_grad_norm,
                size=param.shape,
                device=param.device,
                dtype=param.dtype
            )
            noisy_model[param_name] = param + noise

        return noisy_model

    def clip_gradients(self,
                       gradients: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        total_norm = self._compute_total_norm(gradients)

        if total_norm > self.max_grad_norm:
            scale = self.max_grad_norm / (total_norm + 1e-6)
            clipped_gradients = {}
            for name, grad in gradients.items():
                clipped_gradients[name] = grad * scale
            return clipped_gradients

        return gradients

    def _compute_total_norm(self, gradients: Dict[str, torch.Tensor]) -> float:
        total_norm_squared = 0.0

        for grad in gradients.values():
            if grad is not None:
                param_norm_sq = torch.sum(grad ** 2)
                total_norm_squared += param_norm_sq.item()

        return np.sqrt(total_norm_squared)

    def get_privacy_spent(self,
                          n_clients: int,
                          n_rounds: int,
                          delta: float = 1e-5) -> float:
        epsilon = self.noise_multiplier * np.sqrt(2 * n_rounds * np.log(1 / delta))
        return epsilon
