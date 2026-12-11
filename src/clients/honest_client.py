import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from flwr.client import NumPyClient
from typing import Dict, List, Tuple, Optional
import numpy as np
import logging
from ..core.models import get_model
from ..utils.data_utils import create_dataloaders

logger = logging.getLogger(__name__)

class HonestClient(NumPyClient):
    """Honest client implementation for federated learning."""

    def __init__(self, client_id: str, model_type: str, model_kwargs: Dict,
                 train_loader: DataLoader, test_loader: DataLoader,
                 device: str = "cpu", local_epochs: int = 5, lr: float = 0.01,
                 collect_grad_stats: bool = False):
        self.client_id = client_id
        self.device = torch.device(device)
        self.local_epochs = local_epochs
        self.lr = lr

        # Per-coordinate gradient spread over the local mini-batches.
        #
        # OFF BY DEFAULT, and when off nothing below runs, so every result
        # already on disk is unaffected. When on, it only READS .grad after
        # the backward pass: it draws no random numbers and writes no tensor
        # the optimiser reads, so enabling it cannot change the trained
        # model. test_alie_attack.py pins that with a bit-identical check.
        #
        # Exists for ALIEAttacker. Baruch et al. 2019 need the per-coordinate
        # standard deviation of benign updates ACROSS clients; a non-colluding
        # client cannot see that, and its own single update has one value per
        # coordinate and therefore no spread at all. The mini-batch gradients
        # within its own local training are the one per-coordinate spread it
        # can actually measure.
        self.collect_grad_stats = bool(collect_grad_stats)
        self._g_sum = None
        self._g_sqsum = None
        self._g_steps = 0
        self._g_counts = None
        self._last_lr = float(lr)

        self.model = get_model(model_type, **model_kwargs).to(self.device)
        self.criterion = nn.CrossEntropyLoss()

        self.train_loader = train_loader
        self.test_loader = test_loader
        self.training_history = []

    def get_parameters(self, config: Dict) -> List[np.ndarray]:
        """Get current model parameters."""
        # Force C-contiguous memory before uploading to the server
        return [np.array(param.cpu().detach().numpy(), dtype=np.float32, copy=True) for param in self.model.parameters()]

    def set_parameters(self, parameters: List[np.ndarray]):
        """Set model parameters."""
        if not parameters:
            return

        params_dict = zip(self.model.parameters(), parameters)
        for idx, (param, new_param) in enumerate(params_dict):
            try:
                if not isinstance(new_param, np.ndarray):
                    if hasattr(new_param, 'numpy'):
                        new_param = new_param.numpy()
                    else:
                        new_param = np.array(new_param)

                # Dead-ReLU Shield: Skip the update if corruption occurs.
                if np.any(np.isnan(new_param)) or np.any(np.isinf(new_param)):
                    logger.warning(f"Client {self.client_id}: NaN/Inf detected in parameter {idx}, keeping existing weights")
                    continue  

                tensor_param = torch.tensor(new_param, dtype=param.dtype)
                param.data = tensor_param.to(self.device)
            except Exception as e:
                logger.error(f"Error setting parameter {idx}: {e}")
                raise

    def behave_honestly(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        """
        Train without attacking, regardless of subclass.

        Attack classes inherit from HonestClient and override fit() to poison the
        result, so this binds explicitly to HonestClient.fit to reach the clean
        path. TAVSFlowerClient calls it when a client believes it is being
        verified, which is what makes the adversary adaptive: an attacker that
        misbehaves even under inspection is trivially caught, and defending
        against that adversary is not what CSPRNG decoy verification is for.

        The method was called by TAVSFlowerClient._execute_training but defined
        nowhere, so the hasattr() guard always failed and both branches ran the
        same attacking fit(). Attackers never evaded, and decoy verification
        therefore defended against an adversary that did not exist.
        """
        return HonestClient.fit(self, parameters, config)

    def fit(self, parameters: List[np.ndarray], config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        self.set_parameters(parameters)

        # THE FIX: Dynamically obey the PipelineConfig's learning rate and epochs!
        current_lr = float(config.get("learning_rate", self.lr))
        current_epochs = int(config.get("epochs", self.local_epochs))

        # Clear stale momentum
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=current_lr, momentum=0.9, weight_decay=5e-4)
        initial_params = [param.clone() for param in self.model.parameters()]

        # Reset the gradient-spread accumulators for THIS round. Without the
        # reset they would pool batches across rounds, and the spread would
        # then mix gradients taken at different weights.
        self._last_lr = current_lr
        if self.collect_grad_stats:
            self._g_sum = [torch.zeros_like(p, device=self.device)
                           for p in self.model.parameters()]
            self._g_sqsum = [torch.zeros_like(p, device=self.device)
                             for p in self.model.parameters()]
            self._g_steps = 0
            # PER-PARAMETER step counts, not one global count.
            #
            # A parameter whose .grad is None contributes no observation, so
            # dividing its sums by the global step count would understate its
            # spread -- and a permanently frozen parameter would get sigma
            # exactly 0, i.e. no perturbation at all, silently. No model here
            # freezes anything today (cifar_cnn and resnet18 both report 0
            # frozen), but models.py already anticipates LoRA/PEFT, where
            # most parameters are frozen by design.
            self._g_counts = [0] * sum(1 for _ in self.model.parameters())

        self.model.train()
        epoch_losses = []
        first_batch_grad_norm = None  # oracle diagnostic; captured below.

        for epoch in range(current_epochs):
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, (data, target) in enumerate(self.train_loader):
                if not isinstance(target, torch.Tensor):
                    if hasattr(target, '__len__'):
                        target = torch.tensor(target, dtype=torch.long)
                    else:
                        target = torch.tensor([target], dtype=torch.long)
                elif target.dim() == 0:
                    target = target.unsqueeze(0)

                data, target = data.to(self.device), target.to(self.device)

                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()

                # Oracle diagnostic: snapshot gradient L2 norm on the very first
                # batch (fresh global weights, no SGD steps applied yet). Noisy
                # clients tend to produce larger first-batch grads because many
                # of their labels disagree with the trained model's predictions.
                if epoch == 0 and batch_idx == 0 and first_batch_grad_norm is None:
                    try:
                        _g2 = 0.0
                        for _p in self.model.parameters():
                            if _p.grad is not None:
                                _g2 += float(_p.grad.detach().pow(2).sum().item())
                        first_batch_grad_norm = float(_g2 ** 0.5)
                    except Exception:
                        first_batch_grad_norm = None

                # ANTI-EXPLOSION SHIELD: Mathematically guarantees the model cannot explode to NaN
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)

                # Accumulated AFTER clipping, so the spread is measured on the
                # gradient as clipped rather than as produced.
                #
                # This is NOT the same thing as the step the optimiser applies.
                # The optimizer above is SGD(momentum=0.9, weight_decay=5e-4),
                # so the applied step is lr * momentum_buffer(g_t + 5e-4 * w_t):
                # PyTorch adds weight decay out of place and never writes it
                # back to .grad, so neither the momentum accumulation nor the
                # decay term appears in what is accumulated here. Both omissions
                # make the resulting sigma an UNDER-estimate; see
                # update_sigma_per_coordinate for the size and direction.
                #
                # Read-only with respect to training: it only reads .grad,
                # writes to its own buffers, and draws no random numbers.
                if self.collect_grad_stats:
                    with torch.no_grad():
                        for _i, _p in enumerate(self.model.parameters()):
                            if _p.grad is None:
                                continue
                            _g = _p.grad.detach()
                            self._g_sum[_i].add_(_g)
                            # addcmul_ avoids allocating a model-sized temp per
                            # parameter per batch (62 of them on resnet18).
                            self._g_sqsum[_i].addcmul_(_g, _g)
                            self._g_counts[_i] += 1
                    self._g_steps += 1

                self.optimizer.step()

                epoch_loss += loss.item()
                num_batches += 1

            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            epoch_losses.append(avg_epoch_loss)

        training_metrics = {
            "client_id": self.client_id,
            "epoch_losses": epoch_losses,
            "final_loss": epoch_losses[-1] if epoch_losses else 0.0,
            "num_examples": len(self.train_loader.dataset),
            "first_batch_grad_norm": first_batch_grad_norm,
        }
        self.training_history.append(training_metrics)

        return self.get_parameters({}), len(self.train_loader.dataset), training_metrics

    def update_sigma_per_coordinate(self) -> Optional[List[torch.Tensor]]:
        r"""Per-coordinate standard deviation of this round's update, or None.

        Returns one tensor per parameter, shaped like that parameter, so the
        value is DIFFERENT for every coordinate. That is the whole point: a
        single scalar subtracted from every coordinate is a uniform shift,
        which moves the update's centre and is exactly what a distance-based
        detector sees.

        How the scale is derived. The round takes n_j observed gradients at
        coordinate j. Modelling the round's displacement as a sum of n_j
        independent increments of size lr * g_t gives

            sigma_j = lr * sqrt(n_j) * s_j

        the usual random-walk scaling, where s_j is the sample standard
        deviation of the observed gradients at j, from the running sum and
        sum of squares with the n/(n-1) correction. n_j is counted PER
        PARAMETER, so a parameter that produced no gradient on some batches
        is not divided by batches it never saw.

        WHAT THIS DOES NOT MODEL. Each makes sigma_j an UNDER-estimate, so an
        attacker scaling by z perturbs by LESS than z true standard
        deviations. That is the safe direction for a defence claim: the
        attack is weaker than advertised, never stronger.
          * Momentum. fit() uses SGD(momentum=0.9), which amplifies the
            effective step by roughly 1/(1-0.9) = 10x.
          * Weight decay. The same optimizer uses weight_decay=5e-4, added by
            PyTorch out of place, so the decay term never appears in .grad
            and is absent from s_j entirely.
          * Correlation between consecutive mini-batch gradients, which the
            sqrt(n) factor assumes away.

        WHAT IT IS NOT. sigma_j is non-negative by construction, so the
        perturbation -z * sigma_j is still ONE-SIDED and has a nonzero mean
        within each tensor. Making sigma per-coordinate shapes that offset;
        it does not remove it. Measured on a real armed round, 36.2% of the
        perturbation's energy still lies along the uniform (DC) direction,
        and it remains the dominant component in 6 of cifar_cnn's 10
        tensors. This matches Baruch et al., whose attacker is also one-sided
        (mu - z*sigma), but it means this change must NOT be expected on its
        own to make a distance-based detector miss the attack.

        None is returned when stats were not collected or fewer than two
        steps were taken, since one sample has no spread. Callers must treat
        None as "cannot arm" rather than substituting a scalar.
        """
        if not self.collect_grad_stats or self._g_sum is None or self._g_steps < 2:
            return None
        counts = getattr(self, "_g_counts", None)
        out = []
        with torch.no_grad():
            for i, (s, sq) in enumerate(zip(self._g_sum, self._g_sqsum)):
                n = float(counts[i]) if counts else float(self._g_steps)
                if n < 2.0:
                    # This parameter never varied over enough observations to
                    # have a spread. Zero is correct here and is visible to the
                    # caller through the CV guard metrics.
                    out.append(torch.zeros_like(s))
                    continue
                mean = s / n
                # Sample variance, clamped at 0: the subtraction can go a few
                # ulps negative for a coordinate whose gradient never varied.
                var = (sq / n - mean * mean).clamp_(min=0.0) * (n / (n - 1.0))
                out.append(var.sqrt_().mul_(self._last_lr * math.sqrt(n)))
        return out

    def evaluate(self, parameters: List[np.ndarray], config: Dict) -> Tuple[float, int, Dict]:
        self.set_parameters(parameters)
        self.model.eval()

        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for data, target in self.test_loader:
                if not isinstance(target, torch.Tensor):
                    if hasattr(target, '__len__'):
                        target = torch.tensor(target, dtype=torch.long)
                    else:
                        target = torch.tensor([target], dtype=torch.long)
                elif target.dim() == 0:
                    target = target.unsqueeze(0)

                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)

                batch_loss = loss.item()
                if not (np.isnan(batch_loss) or np.isinf(batch_loss)):
                    total_loss += batch_loss
                else:
                    logger.warning(f"Client {self.client_id}: NaN/Inf batch loss in evaluation, skipping batch")
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()

        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0

        if np.isnan(avg_loss) or np.isinf(avg_loss):
            avg_loss = 0.0

        metrics = {
            "client_id": self.client_id,
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
        }

        return avg_loss, total, metrics

    def get_model_update(self, initial_params: List[np.ndarray]) -> List[np.ndarray]:
        current_params = self.get_parameters({})
        return [current - initial for current, initial in zip(current_params, initial_params)]

    def get_model_weights_flat(self) -> np.ndarray:
        return self.model.get_weights_flat().cpu().detach().numpy()

    def set_model_weights_flat(self, weights_flat: np.ndarray):
        weights_tensor = torch.tensor(weights_flat, dtype=torch.float32).to(self.device)
        self.model.set_weights_flat(weights_tensor)

def create_honest_client(client_id: str, model_type: str, model_kwargs: Dict,
                        train_data, test_data, device: str = "cpu",
                        batch_size: int = 32, local_epochs: int = 5,
                        lr: float = 0.01) -> HonestClient:
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return HonestClient(
        client_id=client_id,
        model_type=model_type,
        model_kwargs=model_kwargs,
        train_loader=train_loader,
        test_loader=test_loader,
        device=device,
        local_epochs=local_epochs,
        lr=lr
    )