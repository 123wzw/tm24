import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)


class FedProxTrainer:
    def __init__(self,
                 model: nn.Module,
                 device: torch.device = None,
                 learning_rate: float = 0.01,
                 momentum: float = 0.5,
                 proximal_mu: float = 0.01):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=momentum)
        self.learning_rate = learning_rate
        self.proximal_mu = proximal_mu
        self.global_params = None

    def set_global_params(self, global_params: Dict[str, torch.Tensor]):
        self.global_params = {k: v.clone().to(self.device) for k, v in global_params.items()}

    def set_proximal_mu(self, mu: float):
        self.proximal_mu = mu

    def train(self,
              train_loader: DataLoader,
              n_epochs: int = 1,
              verbose: bool = True) -> Tuple[Dict[str, torch.Tensor], float, int]:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for epoch in range(n_epochs):
            epoch_loss = 0.0
            epoch_prox_loss = 0.0
            n_batches = 0

            if verbose:
                pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{n_epochs} (μ={self.proximal_mu:.4f})")
            else:
                pbar = train_loader

            for data, target in pbar:
                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)

                prox_loss = 0.0
                if self.global_params is not None and self.proximal_mu > 0:
                    prox_term = 0.0
                    for name, param in self.model.named_parameters():
                        if name in self.global_params:
                            prox_term += torch.sum((param - self.global_params[name]) ** 2)
                    prox_loss = (self.proximal_mu / 2.0) * prox_term
                    loss += prox_loss

                loss.backward()
                self.optimizer.step()

                epoch_loss += loss.item()
                epoch_prox_loss += prox_loss.item() if isinstance(prox_loss, torch.Tensor) else prox_loss
                n_batches += 1
                total_samples += len(data)

                if verbose:
                    avg_loss = epoch_loss / n_batches
                    avg_prox = epoch_prox_loss / n_batches
                    pbar.set_postfix({
                        "total_loss": f"{avg_loss:.4f}",
                        "prox_loss": f"{avg_prox:.4f}"
                    })

            avg_loss = epoch_loss / n_batches if n_batches > 0 else 0
            total_loss += avg_loss

            if verbose:
                logger.info(f"Epoch {epoch + 1} - Average Loss: {avg_loss:.4f}")

        avg_total_loss = total_loss / n_epochs if n_epochs > 0 else 0

        return self.get_model_params(), avg_total_loss, total_samples

    def evaluate(self, test_loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        test_loss = 0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                test_loss += self.criterion(output, target).item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += len(data)

        test_loss /= len(test_loader)
        accuracy = 100.0 * correct / total

        logger.info(f"Test set: Average loss: {test_loss:.4f}, Accuracy: {correct}/{total} ({accuracy:.2f}%)")

        return test_loss, accuracy

    def set_learning_rate(self, lr: float):
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        self.learning_rate = lr

    def get_model_params(self) -> Dict[str, torch.Tensor]:
        return {name: param.clone() for name, param in self.model.state_dict().items()}

    def set_model_params(self, params: Dict[str, torch.Tensor]):
        self.model.load_state_dict(params)
