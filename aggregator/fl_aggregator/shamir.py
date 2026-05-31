import random
import torch
import numpy as np
from typing import List, Tuple, Dict
from math import gcd


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True


def find_prime_for_range(max_value: int) -> int:
    n = max_value + 1
    while not is_prime(n):
        n += 1
    return n


class ShamirSecretSharing:
    def __init__(self, prime: int = None):
        self.prime = prime or (2 ** 61 - 1)

    def split(self,
              secret: int,
              n_shares: int,
              threshold: int) -> List[Tuple[int, int]]:
        if threshold > n_shares:
            raise ValueError("Threshold cannot be greater than number of shares")

        coefficients = [random.randint(0, self.prime - 1) for _ in range(threshold - 1)]
        coefficients = [secret] + coefficients

        shares = []
        for x in range(1, n_shares + 1):
            y = self._evaluate_polynomial(coefficients, x)
            shares.append((x, y))

        return shares

    def _evaluate_polynomial(self, coefficients: List[int], x: int) -> int:
        y = 0
        power = 1
        for coeff in coefficients:
            y = (y + coeff * power) % self.prime
            power = (power * x) % self.prime
        return y

    def reconstruct(self, shares: List[Tuple[int, int]]) -> int:
        secret = 0

        for i, (x_i, y_i) in enumerate(shares):
            numerator = 1
            denominator = 1

            for j, (x_j, _) in enumerate(shares):
                if i != j:
                    numerator = (numerator * (-x_j)) % self.prime
                    denominator = (denominator * (x_i - x_j)) % self.prime

            lagrange = (y_i * numerator * self._mod_inverse(denominator)) % self.prime
            secret = (secret + lagrange) % self.prime

        return secret

    def _mod_inverse(self, a: int) -> int:
        return pow(a, self.prime - 2, self.prime)


class SecureAggregator:
    def __init__(self, n_shares: int, threshold: int):
        self.n_shares = n_shares
        self.threshold = threshold
        self.sss = ShamirSecretSharing()

    def generate_shares(self,
                        model: Dict[str, torch.Tensor]) -> List[Dict[str, torch.Tensor]]:
        shares_list = [{} for _ in range(self.n_shares)]

        for param_name, param in model.items():
            param_int = self._tensor_to_int(param)
            shares = self.sss.split(param_int, self.n_shares, self.threshold)

            for i, (x, y) in enumerate(shares):
                shares_list[i][f"{param_name}_x"] = torch.tensor(x, dtype=torch.long)
                shares_list[i][f"{param_name}_y"] = torch.tensor(y, dtype=torch.long)

        return shares_list

    def aggregate_shares(self,
                         all_shares: List[List[Dict[str, torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        aggregated = {}

        sample_shares = all_shares[0][0]
        param_names = set()
        for key in sample_shares.keys():
            if key.endswith("_x"):
                param_names.add(key[:-2])

        for param_name in param_names:
            collected_shares = []

            for client_shares in all_shares:
                for share in client_shares[:self.threshold]:
                    x = share[f"{param_name}_x"].item()
                    y = share[f"{param_name}_y"].item()
                    collected_shares.append((x, y))

            reconstructed = self.sss.reconstruct(collected_shares[:self.threshold])
            aggregated[param_name] = self._int_to_tensor(reconstructed)

        return aggregated

    def _tensor_to_int(self, tensor: torch.Tensor) -> int:
        flattened = tensor.flatten()
        normalized = ((flattened + 1) * (2 ** 31 - 1)).to(torch.int64)
        return int(normalized.sum().item() % (2 ** 61 - 1))

    def _int_to_tensor(self, value: int, shape: Tuple[int, ...] = (1,)) -> torch.Tensor:
        normalized = (value / (2 ** 31 - 1)) - 1
        return torch.tensor(normalized, dtype=torch.float32).expand(shape)
