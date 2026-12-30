#!/usr/bin/env python3
"""
TAVS Flower Client Integration

This module provides a Flower-compatible client wrapper that integrates with
the TAVS-ESP system while maintaining compatibility with existing honest
and attacker client implementations.

Core Integration:
- Wraps existing HonestClient and attacker implementations
- Handles Flower serialization and communication protocols
- Processes TAVS assignment messages (verified vs promoted)
- Maintains attack coordination capabilities for research validation

Key Innovation: Seamless integration between TAVS trust-adaptive system
and existing FL client implementations without breaking compatibility.
"""

import logging
from typing import Dict, List, Tuple, Optional, Union, Any
import random

import numpy as np
import torch
from dataclasses import dataclass

# Flower imports
import flwr as fl
from flwr.client import NumPyClient
from flwr.common import NDArrays, Scalar

# TAVS-ESP imports
from .honest_client import HonestClient
from ..attacks.null_space_attack import NullSpaceAttacker
from ..attacks.layerwise_attacks import LayerwiseBackdoorAttacker, DistributedPoisonAttacker
from ..attacks.projection_independent import PROJECTION_INDEPENDENT_ATTACKS

logger = logging.getLogger(__name__)


@dataclass
class TAVSClientConfig:
    """Configuration for TAVS Flower client."""
    client_id: str
    client_type: str  # "honest", "null_space", "layerwise", "distributed",
                      # or a projection-independent attack: "sign_flip",
                      # "scaling", "gaussian", "alie"
    model_type: str = "cifar_cnn"
    model_kwargs: Dict[str, Any] = None
    device: str = "cpu"

    # Attack-specific parameters
    attack_intensity: float = 1.0
    target_fraction: float = 0.001  # For layerwise attacks
    # Adaptive adversary: attack only when the client believes it is unobserved.
    # This is the threat model CSPRNG decoy verification is designed against; a
    # non-adaptive attacker that poisons even under inspection is caught by any
    # verification and makes decoys pointless. Set False for a naive adversary.
    adaptive_evasion: bool = True

    # Attack-activity schedule: WHEN this attacker poisons (see
    # src/attacks/attack_schedule.py). The default "always" is the repo's
    # historical behaviour -- active every round -- so every existing run
    # and every stored result reproduces unchanged. The other schedules are
    # ADAPT's (arXiv 2612.34076v1, pp. 22-23).
    #
    # An attacker the schedule leaves inactive calls behave_honestly(),
    # i.e. it trains honestly that round. It does not sit the round out.
    attack_schedule: str = "always"
    # Run length the schedule is defined against. Unused by "always".
    attack_schedule_total_rounds: int = 0
    # This attacker's position in the pool, and the pool's size. The active
    # set is the prefix [0, count), so these two plus the round number are
    # all a client needs -- no server message, no shared state, no RNG.
    attacker_index: int = 0
    attacker_pool_size: int = 0
    # Population size the schedule's fractions are taken of.
    schedule_num_clients: int = 0

    # Training parameters
    epochs: int = 5
    batch_size: int = 32
    learning_rate: float = 0.01


class TAVSFlowerClient(NumPyClient):
    """
    TAVS-compatible Flower client wrapper.

    This client acts as a bridge between the Flower federated learning framework
    and our existing client implementations (honest clients and attackers).

    Key Features:
    - Delegates training to underlying client implementation
    - Processes TAVS assignment messages from server
    - Maintains attack coordination for Byzantine clients
    - Handles parameter serialization for Flower communication
    """

    def __init__(self,
                 config: TAVSClientConfig,
                 train_loader = None,
                 test_loader = None,
                 partition_id: int = None,
                 run_seed: int = None,
                 val_loader = None):
        """
        Initialize TAVS Flower client.

        Args:
            config: Client configuration including type and parameters
            train_loader: Training data loader
            test_loader: Test data loader (optional)
            partition_id: The client's partition index (0..num_clients-1) as
                assigned by Flower's node_config. Reported via get_properties
                so the strategy can build a stable cid <-> partition-id map
                for cross-arm cohort alignment.
            val_loader: Local held-out validation DataLoader. When present,
                fit() evaluates the INCOMING global model on it before local
                training and reports the fraction of correct predictions
                ('small_loss_fraction') in the fit metrics. The strategy uses
                this as a drop-in replacement for BVD's behavior_score when
                config.trust_signal == 'small_loss_fraction'. None disables
                the signal; the server-side override simply falls back to
                BVD's score for that client.
        """
        super().__init__()

        self.config = config
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.val_loader = val_loader
        self.partition_id = partition_id
        # The run's seed, needed to make local training reproducible. See
        # _seed_local_training below for why this is not optional.
        self.run_seed = run_seed

        # Initialize underlying client based on type
        self.underlying_client = self._create_underlying_client()

        # TAVS state tracking
        self.current_assignment = "verified"  # "verified" or "promoted"
        self.trust_score = 0.5  # Current trust score from server
        self.tier = 1  # Current tier assignment
        self.round_number = 0
        self.is_decoy = False  # Server-side only; never revealed to the client
        self.adaptive_evasion = getattr(config, "adaptive_evasion", True)

        # Performance tracking
        self.training_history = []
        self.assignment_history = []

        logger.info(f"TAVS Flower Client initialized: {config.client_id} ({config.client_type})")

    def get_properties(self, config: Dict[str, Scalar]) -> Dict[str, Scalar]:
        """Report the client's partition-id so the strategy can build a
        stable cid <-> partition-id map. The strategy uses this to sample
        cohorts in partition-id space, which is identical across arms with
        the same seed (cid is a per-simulation random 64-bit int and cannot
        be used for cross-arm alignment). See TavsEspStrategy._ensure_partition_map.

        Returns -1 when the client was constructed without partition_id --
        old-style tests / direct instantiations. Strategy code treats a
        missing partition-id as a bootstrap failure and raises loudly, so
        real pipelines cannot silently regress to divergent cohorts.
        """
        pid = self.partition_id if self.partition_id is not None else -1
        return {"partition-id": int(pid)}

    def get_parameters(self, config: Dict[str, Scalar]) -> NDArrays:
        """Get model parameters as NumPy arrays."""
        try:
            # Delegate to underlying client
            if hasattr(self.underlying_client, 'get_parameters'):
                params = self.underlying_client.get_parameters(config)
            else:
                # Fallback: get parameters from model
                params = self.underlying_client.model.get_weights_flat()

            # Convert to list of NumPy arrays for Flower
            if isinstance(params, torch.Tensor):
                # Handle single flattened tensor
                param_arrays = [params.detach().cpu().numpy()]
            elif isinstance(params, list):
                # Handle list of tensors
                param_arrays = []
                for param in params:
                    if isinstance(param, torch.Tensor):
                        param_arrays.append(param.detach().cpu().numpy())
                    elif isinstance(param, np.ndarray):
                        param_arrays.append(param)
                    else:
                        param_arrays.append(np.array(param))
            else:
                # Handle numpy array
                param_arrays = [np.array(params)]

            logger.debug(f"Client {self.config.client_id}: Retrieved {len(param_arrays)} parameter arrays")
            return param_arrays

        except Exception as e:
            logger.error(f"Client {self.config.client_id}: Error getting parameters: {e}")
            # Return dummy parameters to prevent crash
            return [np.array([0.0])]

    def set_parameters(self, parameters: NDArrays) -> None:
        """Set model parameters from NumPy arrays."""
        try:
            # Convert NumPy arrays back to appropriate format for underlying client
            if hasattr(self.underlying_client, 'set_parameters'):
                # HonestClient expects list of numpy arrays
                self.underlying_client.set_parameters(parameters)
            else:
                # Fallback: set parameters directly on model
                if len(parameters) == 1:
                    param_tensor = torch.tensor(parameters[0], dtype=torch.float32)
                    self.underlying_client.model.set_weights_flat(param_tensor)
                else:
                    # Concatenate multiple arrays if needed
                    all_params = np.concatenate([p.flatten() for p in parameters])
                    param_tensor = torch.tensor(all_params, dtype=torch.float32)
                    self.underlying_client.model.set_weights_flat(param_tensor)

            logger.debug(f"Client {self.config.client_id}: Set {len(parameters)} parameter arrays")

        except Exception as e:
            logger.error(f"Client {self.config.client_id}: Error setting parameters: {e}")

    def _seed_local_training(self, server_round: int) -> None:
        """Make this client's local training reproducible.

        WHY THIS EXISTS. `torch.manual_seed` is called once, in the DRIVER
        (end_to_end_pipeline.setup_data_and_model). Under the Ray
        simulation backend clients run in SEPARATE WORKER PROCESSES, which
        never inherit it, and CIFARCNN applies nn.Dropout(0.25) in train
        mode. So every client drew a fresh dropout mask on every run, and
        two runs of the same seed diverged at round 1.

        Measured before this fix, same seed, same config, same commit,
        same PYTHONHASHSEED: detector AUC 0.6051 against 0.6590, a gap of
        0.0539 -- 3.8x the effect the campaign was trying to measure, and
        as large as the entire spread across ten different seeds.

        The stream is keyed by (run seed, partition, round) so it is a
        deterministic function of the experiment, and DIFFERENT for each
        client and each round: seeding every client identically would make
        their dropout masks and any other draws identical, which is a
        different experiment, not a reproducible one.

        The three components are BIT-PACKED into the 31 bits torch allows,
        not mixed with primes. An earlier version used
        `seed*1000003 + partition*10007 + round`, which collides as soon as
        a component overruns its implied field: 100 partitions reach
        100*10007 = 1000700 > 1000003, so (seed=2, partition=0, round=697)
        and (seed=1, partition=100, round=0) share a stream. Packing makes
        the injective range explicit instead of accidental.

        Fields: seed 11 bits, partition 10, round 10. So distinct within
        2048 run seeds, 1024 partitions and 1024 rounds. The campaign uses
        10 seeds, 50 clients and 500 rounds, all inside that. Outside it
        the values wrap, which is why the caps are asserted below.
        """
        if self.run_seed is None:
            # Unseeded clients are NOT reproducible: each worker process
            # starts from its own entropy, which is the defect this method
            # exists to fix. Say so, the way the driver says it for
            # PYTHONHASHSEED, instead of failing silently.
            logger.warning(
                "Client %s: run_seed is None, so local training draws "
                "(dropout masks, any sampling) are NOT reproducible. Pass "
                "run_seed to create_tavs_flower_client to pin them.",
                getattr(getattr(self, "config", None), "client_id", "?"))
            return
        pid = self.partition_id if self.partition_id is not None else 0
        if not (0 <= int(pid) < 1024 and 0 <= int(server_round) < 1024
                and 0 <= int(self.run_seed) < 2048):
            raise ValueError(
                f"seeding key out of its injective range: run_seed="
                f"{self.run_seed} (<2048), partition={pid} (<1024), "
                f"round={server_round} (<1024). Widen the fields rather "
                f"than letting two situations share a stream.")
        s = ((int(self.run_seed) << 20)
             | (int(pid) << 10)
             | int(server_round)) & 0x7FFFFFFF
        torch.manual_seed(s)
        np.random.seed(s % (2 ** 32))
        random.seed(s)

    def fit(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        Train the model and return updated parameters.

        This method processes TAVS assignments and delegates training to the
        underlying client implementation.
        """
        try:
            # Reproducibility: seed BEFORE any training draw. See
            # _seed_local_training.
            self._seed_local_training(int(config.get("server_round", 0) or 0))
            # DEBUG: Log incoming parameters from Flower
            logger.debug(f"Client {self.config.client_id}: FLOWER INPUT - "
                        f"parameters type: {type(parameters)}, length: {len(parameters) if hasattr(parameters, '__len__') else 'N/A'}")
            if hasattr(parameters, '__len__') and len(parameters) > 0:
                for i, param in enumerate(parameters):
                    logger.debug(f"  Param {i}: type={type(param)}, shape={getattr(param, 'shape', 'N/A')}, dtype={getattr(param, 'dtype', 'N/A')}")

            # Update TAVS state from server config
            self._process_tavs_config(config)

            # Set initial parameters
            self.set_parameters(parameters)

            # BEFORE any local training, measure how well the INCOMING global
            # model fits this client's own held-out val labels. See
            # TAVSFlowerClient.__init__ docstring on val_loader. We compute
            # this now (pre-training) because Co-teaching's small-loss insight
            # is about the model's current fit to the LABELS, not the model's
            # fit after it has been trained on them -- the latter would let
            # noisy clients fit their wrong labels by memorisation and erase
            # the signal.
            small_loss_fraction = self._small_loss_fraction_on_val()

            # Pre-training oracle diagnostics. Must happen BEFORE training so
            # noisy clients haven't memorised their wrong labels yet. See
            # reviewer note on signal collapse.
            #
            # Two gates fire this pass:
            #   * _log_oracle_signals  -- diagnostic logging (opt-in flag).
            #   * _trust_signal == "pretrain_loss_var" -- the signal the
            #     server will aggregate on. Even if the operator did not
            #     enable logging, we still MUST compute the variance so the
            #     fit metrics carry it to aggregate_fit's override branch.
            oracle_pretrain = None
            needs_pretrain = (
                getattr(self, "_log_oracle_signals", False)
                or getattr(self, "_trust_signal", "bvd") in (
                    "pretrain_loss_var", "per_class_loss_var")
            )
            if needs_pretrain:
                num_classes = (self.config.model_kwargs or {}).get("num_classes", 10)
                dump_rounds = getattr(self, "_log_per_sample_losses_at_rounds", set()) or set()
                dump_now = (int(self.round_number) in dump_rounds
                            and getattr(self, "_log_oracle_signals", False))
                oracle_pretrain = self._oracle_signals_on_train(
                    num_classes=num_classes, dump_per_sample=dump_now)

            # Execute training based on client type and assignment
            num_examples = self._execute_training(config)

            # Get updated parameters
            updated_parameters = self.get_parameters(config)

            # Prepare metrics for server
            metrics = self._prepare_fit_metrics(num_examples)
            if small_loss_fraction is not None:
                metrics["small_loss_fraction"] = float(small_loss_fraction)

            # Lightweight path: if trust_signal is pretrain_loss_var but
            # oracle logging is OFF, still ship the scalar the server needs
            # so aggregate_fit's override branch has data to consume. No
            # extra compute: oracle_pretrain was already produced above
            # under the `needs_pretrain` gate.
            _ts = getattr(self, "_trust_signal", "bvd")
            if (not getattr(self, "_log_oracle_signals", False)
                    and _ts in ("pretrain_loss_var", "per_class_loss_var")
                    and oracle_pretrain is not None):
                if _ts == "pretrain_loss_var":
                    v = oracle_pretrain.get("pretrain_loss_var")
                    if v is not None:
                        try:
                            metrics["pretrain_loss_var"] = float(v)
                        except (TypeError, ValueError):
                            pass
                else:
                    # Per-class vector: JSON-encode it. Flower's proto accepts
                    # only bool/bytes/float/int/str, and a raw list raises at
                    # serde time AFTER fit() returns -- the client-side
                    # try/except never sees it, Flower reports a failure, and
                    # the whole fit result is dropped.
                    pcv = oracle_pretrain.get("per_class_pretrain_var")
                    if pcv is not None:
                        import json as _json
                        try:
                            metrics["per_class_pretrain_var"] = _json.dumps(list(pcv))
                        except (TypeError, ValueError):
                            pass

            if getattr(self, "_log_oracle_signals", False):
                # Update-norm from incoming vs outgoing params (not grad-norm;
                # the two diverge over 5 local epochs with momentum, so this
                # is a trajectory-length proxy, not a per-step gradient size).
                try:
                    import numpy as _np
                    diff_sq = 0.0
                    for p_in, p_out in zip(parameters, updated_parameters):
                        d = _np.asarray(p_out).ravel() - _np.asarray(p_in).ravel()
                        diff_sq += float((d * d).sum())
                    metrics["update_norm"] = float(diff_sq ** 0.5)
                except Exception:
                    pass
                # Memorization gap from honest_client's epoch_losses, if present.
                try:
                    uh = getattr(self.underlying_client, "training_history", None)
                    if uh:
                        last = uh[-1]
                        el = last.get("epoch_losses") or []
                        if len(el) >= 1:
                            metrics["loss_epoch_first"] = float(el[0])
                            metrics["loss_epoch_last"] = float(el[-1])
                            metrics["memorization_gap"] = float(el[0] - el[-1])
                        if "first_batch_grad_norm" in last:
                            metrics["first_batch_grad_norm"] = float(last["first_batch_grad_norm"])
                except Exception:
                    pass
                if oracle_pretrain is not None:
                    # Flower's protobuf serde for fit metrics accepts only
                    # Scalar (bool/bytes/float/int/str) -- a list raises
                    # ValueError at serde time, AFTER fit() returns, which
                    # Flower reports as a client-side failure. The whole
                    # fit result is then dropped and the model never
                    # updates. Encode list-valued fields as JSON strings;
                    # aggregate_fit decodes them before writing to
                    # oracle_signal_history.
                    import json as _json
                    for k, v in oracle_pretrain.items():
                        if isinstance(v, (list, tuple)):
                            metrics[k] = _json.dumps(list(v))
                        else:
                            metrics[k] = v

            logger.info(f"Client {self.config.client_id}: Training complete "
                       f"(round {self.round_number}, {self.current_assignment}, "
                       f"trust={self.trust_score:.3f})")

            return updated_parameters, num_examples, metrics

        except Exception as e:
            logger.error(f"Client {self.config.client_id}: Training failed: {e}")
            # Return original parameters to prevent crash
            return parameters, 0, {"error": str(e)}

    def evaluate(self, parameters: NDArrays, config: Dict[str, Scalar]) -> Tuple[float, int, Dict[str, Scalar]]:
        """
        Evaluate the model and return metrics.

        Optional method for client-side evaluation.
        """
        try:
            if self.test_loader is None:
                return 0.0, 0, {"accuracy": 0.0}

            # Set parameters for evaluation
            self.set_parameters(parameters)

            # Delegate evaluation to underlying client
            if hasattr(self.underlying_client, 'evaluate'):
                loss, num_examples, eval_metrics = self.underlying_client.evaluate(parameters, config)
                accuracy = eval_metrics.get('accuracy', 0.0)
            else:
                # Simple evaluation fallback
                loss = 0.0
                accuracy = 0.0
                num_examples = len(self.test_loader.dataset) if hasattr(self.test_loader, 'dataset') else 100

            metrics = {
                "accuracy": accuracy,
                "client_id": self.config.client_id,
                "client_type": self.config.client_type
            }

            logger.debug(f"Client {self.config.client_id}: Evaluation - "
                        f"loss={loss:.4f}, accuracy={accuracy:.3f}")

            return float(loss), int(num_examples), metrics

        except Exception as e:
            logger.error(f"Client {self.config.client_id}: Evaluation failed: {e}")
            return 0.0, 0, {"error": str(e)}

    def _create_underlying_client(self):
        """Create the underlying client implementation based on configuration."""
        model_kwargs = self.config.model_kwargs or {"num_classes": 10}

        if self.config.client_type == "honest":
            # For honest clients, create directly using HonestClient constructor
            from .honest_client import HonestClient
            return HonestClient(
                client_id=self.config.client_id,
                model_type=self.config.model_type,
                model_kwargs=model_kwargs,
                train_loader=self.train_loader,
                test_loader=self.test_loader,
                device=self.config.device
            )

        elif self.config.client_type == "null_space":
            return NullSpaceAttacker(
                client_id=self.config.client_id,
                model_type=self.config.model_type,
                model_kwargs=model_kwargs,
                train_loader=self.train_loader,
                test_loader=self.test_loader,
                attack_intensity=self.config.attack_intensity,
                device=self.config.device
            )

        elif self.config.client_type == "layerwise":
            # Use target layers based on target_fraction
            target_layers = ["fc1"] if self.config.target_fraction > 0 else []
            return LayerwiseBackdoorAttacker(
                client_id=self.config.client_id,
                model_type=self.config.model_type,
                model_kwargs=model_kwargs,
                train_loader=self.train_loader,
                test_loader=self.test_loader,
                target_layers=target_layers,
                attack_intensity=self.config.attack_intensity,
                device=self.config.device
            )

        elif self.config.client_type in PROJECTION_INDEPENDENT_ATTACKS:
            # Projection-independent attacks: need nothing from the server
            # and work against any aggregator. See
            # src/attacks/projection_independent.py for what
            # attack_intensity means for each one -- it is eta, lambda, frac
            # or z depending on the attack, not a single "strength" knob.
            return PROJECTION_INDEPENDENT_ATTACKS[self.config.client_type](
                client_id=self.config.client_id,
                model_type=self.config.model_type,
                model_kwargs=model_kwargs,
                train_loader=self.train_loader,
                test_loader=self.test_loader,
                attack_intensity=self.config.attack_intensity,
                device=self.config.device,
                local_epochs=self.config.epochs,
                lr=self.config.learning_rate,
                # Without this the attacker's private generator is keyed
                # on seed=0 for every run, so (for the attacks that draw
                # noise -- `gaussian` is the only one, via
                # projection_independent.py:253) all ten run seeds share
                # one noise realisation and the seed-to-seed spread is
                # understated. `alie` and `sign_flip` draw nothing, so the
                # campaign arm is unaffected either way.
                seed=int(self.run_seed or 0),
            )

        elif self.config.client_type == "distributed":
            return DistributedPoisonAttacker(
                client_id=self.config.client_id,
                model_type=self.config.model_type,
                model_kwargs=model_kwargs,
                train_loader=self.train_loader,
                test_loader=self.test_loader,
                poison_intensity=self.config.attack_intensity,
                device=self.config.device
            )

        else:
            raise ValueError(f"Unknown client type: {self.config.client_type}")

    def _schedule_says_active(self) -> bool:
        """Is this attacker poisoning in the CURRENT round?

        Pure arithmetic on this client's own index and the round number --
        O(1), no allocation, no RNG draw, no server round-trip -- so the
        schedule costs nothing at any cohort size and two runs with the same
        seed activate exactly the same clients in exactly the same rounds.

        Returns True for the default "always" schedule without touching the
        schedule module at all, so the historical path is byte-identical.
        """
        schedule = str(getattr(self.config, "attack_schedule", "always")
                       or "always")
        if schedule == "always":
            return True

        from ..attacks.attack_schedule import is_attacker_active

        # round_number is 1-based (server_round). Before the first fit it is
        # whatever __init__ set; guard so a 0 never reaches the schedule.
        r = max(1, int(getattr(self, "round_number", 1) or 1))
        return is_attacker_active(
            attacker_index=int(getattr(self.config, "attacker_index", 0)),
            schedule=schedule,
            round_number=r,
            total_rounds=int(getattr(self.config,
                                     "attack_schedule_total_rounds", 0)),
            num_clients=int(getattr(self.config, "schedule_num_clients", 0)),
            pool_size=int(getattr(self.config, "attacker_pool_size", 0)),
        )

    def _process_tavs_config(self, config: Dict[str, Scalar]):
        """Process TAVS-specific configuration from server."""
        if "round" in config:
            self.round_number = int(config["round"])
        if "server_round" in config:
            self.round_number = int(config["server_round"])

        # Server strategy puts verified vs promoted in FitIns; must echo for aggregate_fit
        if "is_verified" in config:
            v = config["is_verified"]
            if isinstance(v, str):
                self._last_is_verified = v.lower() in ("true", "1", "yes")
            else:
                self._last_is_verified = bool(v)
        else:
            self._last_is_verified = True

        if "tavs_assignment" in config:
            self.current_assignment = str(config["tavs_assignment"])

        if "trust_score" in config:
            self.trust_score = float(config["trust_score"])

        if "tier" in config:
            self.tier = int(config["tier"])

        if "is_decoy" in config:
            self.is_decoy = bool(config["is_decoy"])

        if "log_oracle_signals" in config:
            v = config["log_oracle_signals"]
            if isinstance(v, str):
                self._log_oracle_signals = v.lower() in ("true", "1", "yes")
            else:
                self._log_oracle_signals = bool(v)
        else:
            self._log_oracle_signals = getattr(self, "_log_oracle_signals", False)

        if "log_per_sample_losses_at_rounds" in config:
            raw = config["log_per_sample_losses_at_rounds"]
            parsed = set()
            if isinstance(raw, str) and raw:
                for tok in raw.split(","):
                    tok = tok.strip()
                    if not tok:
                        continue
                    try:
                        parsed.add(int(tok))
                    except ValueError:
                        pass
            elif isinstance(raw, int) and raw > 0:
                parsed = {int(raw)}
            self._log_per_sample_losses_at_rounds = parsed
        else:
            self._log_per_sample_losses_at_rounds = getattr(
                self, "_log_per_sample_losses_at_rounds", set())

        # Which signal the server will consume as trust-EMA input. The client
        # needs this because "pretrain_loss_var" requires one extra no-grad
        # forward pass on fresh global weights -- the SAME pass that
        # _oracle_signals_on_train already does. Rather than running two
        # passes, make the oracle path also fire when the server declared
        # this signal, independent of the diagnostic log_oracle_signals flag.
        if "trust_signal" in config:
            self._trust_signal = str(config["trust_signal"])
        else:
            self._trust_signal = getattr(self, "_trust_signal", "bvd")

        # Store assignment history
        self.assignment_history.append({
            "round": self.round_number,
            "assignment": self.current_assignment,
            "trust_score": self.trust_score,
            "tier": self.tier,
            "is_decoy": self.is_decoy
        })

        logger.debug(f"Client {self.config.client_id}: TAVS assignment - "
                    f"{self.current_assignment} (tier {self.tier}, trust={self.trust_score:.3f})")

    def _execute_training(self, config: Dict[str, Scalar]) -> int:
        """Execute training based on client type and TAVS assignment."""
        # Convert config to format expected by underlying client
        training_config = {
            "round": self.round_number,
            "epochs": self.config.epochs,
            "batch_size": self.config.batch_size,
            "learning_rate": self.config.learning_rate
        }

        # Get initial parameters in numpy format
        initial_params = self.get_parameters(config)

        # DEBUG: Log parameters being passed to underlying client
        logger.debug(f"Client {self.config.client_id}: UNDERLYING CLIENT INPUT - "
                    f"initial_params type: {type(initial_params)}, length: {len(initial_params) if hasattr(initial_params, '__len__') else 'N/A'}")
        if hasattr(initial_params, '__len__') and len(initial_params) > 0:
            for i, param in enumerate(initial_params):
                logger.debug(f"  Underlying param {i}: type={type(param)}, shape={getattr(param, 'shape', 'N/A')}, dtype={getattr(param, 'dtype', 'N/A')}")

        # Execute training through underlying client
        if self.config.client_type == "honest":
            # Honest clients train normally regardless of assignment
            trained_params, num_examples, metrics = self.underlying_client.fit(
                initial_params, training_config
            )

        elif not self._schedule_says_active():
            # The attack-activity schedule leaves this attacker INACTIVE this
            # round, so it trains honestly -- the same path an adaptive
            # adversary takes under inspection. Checked BEFORE the evasion
            # branch: an inactive attacker is honest whatever the server told
            # it, so the two reasons for behaving honestly stay separable in
            # the metrics (inactive_this_round vs evaded_this_round).
            trained_params, num_examples, metrics = self.underlying_client.behave_honestly(
                initial_params, training_config
            )
            metrics = dict(metrics)
            metrics["inactive_this_round"] = True
            metrics["attack_schedule"] = str(self.config.attack_schedule)
            metrics.setdefault("evaded_this_round", False)

        elif self.adaptive_evasion and self.current_assignment == "verified":
            # Adaptive adversary: behaves honestly whenever it BELIEVES it is
            # under inspection. `current_assignment` is what the server told this
            # client, which for a decoy is deliberately "promoted" even though
            # the server verifies it -- that asymmetry is what lets a decoy catch
            # an evading attacker.
            #
            # Note this reads current_assignment only, not is_decoy: a client
            # that could see its own decoy flag would evade every hidden check,
            # which is precisely the leak the mechanism is designed to avoid.
            trained_params, num_examples, metrics = self.underlying_client.behave_honestly(
                initial_params, training_config
            )
            metrics = dict(metrics)
            metrics["evaded_this_round"] = True

        else:
            # Believes it is unobserved (or evasion disabled): full attack.
            trained_params, num_examples, metrics = self.underlying_client.fit(
                initial_params, training_config
            )
            metrics = dict(metrics)
            metrics.setdefault("evaded_this_round", False)
            # Only emit the schedule flags when a schedule is actually in
            # force. On the default "always" the keys stay ABSENT, so an
            # always-on run's forwarded metrics -- and therefore its stored
            # results file -- are byte-identical to every run already on
            # disk. Under a real schedule, "active" must be stated
            # explicitly: an absent key would read as "no schedule" rather
            # than "active this round".
            if str(getattr(self.config, "attack_schedule", "always")
                   or "always") != "always":
                metrics.setdefault("inactive_this_round", False)
                metrics.setdefault("attack_schedule",
                                   str(self.config.attack_schedule))

        # Update our parameters
        self.set_parameters(trained_params)

        # Keep the underlying client's own metrics reachable by
        # _prepare_fit_metrics.
        #
        # _prepare_fit_metrics builds a FRESH dict, so everything the
        # attacker reported here -- attack_executed, attack_unarmed_reason,
        # poison_norm -- was recorded in training_history and then dropped
        # before the reply left the client. That is why
        # results/atk_a10_twagg contains no trace of the fact that none of
        # its 10 attackers was ever armed: the client knew, said so, and the
        # server never heard it.
        self._last_underlying_metrics = dict(metrics)

        # Store training history
        self.training_history.append({
            "round": self.round_number,
            "assignment": self.current_assignment,
            "num_examples": num_examples,
            "metrics": metrics
        })

        return num_examples

    def _oracle_signals_on_train(self, num_classes: int = 10,
                                 dump_per_sample: bool = False):
        """Pre-training diagnostic signals for the oracle noise-detection
        experiment. Runs ONE eval pass over this client's train_loader with
        the fresh global weights (no backward, no grad). Measures what the
        INCOMING global model sees in each sample's label — before any local
        step can memorise noise.

        Returns a dict with:
          per_class_pretrain_loss: list[num_classes]  (NaN if class absent)
          per_class_pretrain_var:  list[num_classes]  (NaN if class has <2
                                   samples -- a one-sample class has no
                                   meaningful spread)
          per_class_pretrain_count: list[num_classes]
          pretrain_loss_mean: float
          pretrain_loss_var: float   (variance across samples)
        Or None if train_loader is unavailable / empty.

        Why per-class variance exists alongside the pooled one: measured on
        our own runs, the pooled variance INVERTS under a Dirichlet(0.3)
        partition (AUROC 0.436, worse than chance) because a clean client
        holding rare/hard classes produces a wide loss spread that mimics a
        noisy client. FedNoRo (IJCAI 2023, Sec. 1) diagnoses that failure and
        fixes it by decomposing the indicator per class, since intra-class
        samples stay closer to IID even when inter-class ones do not. Their
        statistic is the per-class MEAN; this logs the per-class VARIANCE so
        their decomposition can be tested with our statistic -- a combination
        neither FedNoRo nor FedCorr evaluates. Diagnostic only; nothing
        schedules on it.
        """
        if self.train_loader is None:
            return None
        model = getattr(self.underlying_client, "model", None)
        if model is None:
            return None
        import torch as _torch
        try:
            device = next(model.parameters()).device
        except StopIteration:
            return None
        model.eval()
        loss_fn = _torch.nn.CrossEntropyLoss(reduction="none")
        per_class_sum = [0.0] * num_classes
        # Sum of squared losses per class, for the per-class variance via
        # E[x^2] - E[x]^2. Cross-entropy losses here sit in roughly [0, 20],
        # so the cancellation this form is normally criticised for stays far
        # inside float64 precision; collecting per-class lists instead would
        # scale with dataset size for no accuracy gain at this magnitude.
        per_class_sq_sum = [0.0] * num_classes
        per_class_cnt = [0] * num_classes
        all_losses = []
        with _torch.no_grad():
            for batch in self.train_loader:
                if not (isinstance(batch, (list, tuple)) and len(batch) == 2):
                    continue
                x, y = batch
                try:
                    x = x.to(device)
                    y = y.to(device, dtype=_torch.long)
                    out = model(x)
                    per_sample = loss_fn(out, y)
                except Exception:
                    return None
                for i in range(y.shape[0]):
                    c = int(y[i].item())
                    if 0 <= c < num_classes:
                        lv = float(per_sample[i].item())
                        per_class_sum[c] += lv
                        per_class_sq_sum[c] += lv * lv
                        per_class_cnt[c] += 1
                all_losses.extend(float(v) for v in per_sample.detach().cpu().tolist())
        if not all_losses:
            return None
        per_class_loss = []
        per_class_var = []
        for c in range(num_classes):
            cnt = per_class_cnt[c]
            if cnt > 0:
                mu = per_class_sum[c] / cnt
                per_class_loss.append(mu)
            else:
                mu = None
                per_class_loss.append(float("nan"))
            if cnt > 1:
                # Population variance, matching the pooled pretrain_loss_var
                # below (divides by n, not n-1). Clamp at 0: float round-off
                # can make E[x^2]-E[x]^2 very slightly negative when a class's
                # losses are near-identical.
                v = (per_class_sq_sum[c] / cnt) - (mu * mu)
                per_class_var.append(v if v > 0.0 else 0.0)
            else:
                # A class with 0 or 1 samples has no spread to measure. NaN
                # rather than 0.0 so downstream code can tell "no data" from
                # "genuinely zero variance" -- scoring them as 0.0 would make
                # a client holding one sample of a class look maximally clean
                # in that class.
                per_class_var.append(float("nan"))
        n = len(all_losses)
        mean = sum(all_losses) / n
        var = sum((v - mean) ** 2 for v in all_losses) / n if n > 1 else 0.0
        result = {
            "per_class_pretrain_loss": per_class_loss,
            "per_class_pretrain_var": per_class_var,
            "per_class_pretrain_count": per_class_cnt,
            "pretrain_loss_mean": float(mean),
            "pretrain_loss_var": float(var),
        }
        if dump_per_sample:
            # One-off: full per-sample loss list for the mechanism
            # visualisation. Caller is responsible for gating this to a
            # single round (bounded total payload).
            result["per_sample_pretrain_loss"] = [float(v) for v in all_losses]
        return result

    def _small_loss_fraction_on_val(self):
        """Return the fraction of val samples whose label the current model
        predicts correctly on top-1.

        What we actually compute: top-1 accuracy of the just-set model
        against the client's own (possibly-noisy) val labels, over the
        local held-out val loader.

        How we frame it: as a cheap proxy for the "small-loss fraction"
        intuition in Co-teaching (Han et al. 2018). Co-teaching's own
        small-loss selection operates per-sample inside a batch; what we
        send to the server is an aggregate SCALAR per client. The equivalence
        between "accuracy" and "fraction with cross-entropy below some tau"
        only holds once the model is above random chance -- in round 1 it
        does not. The signal becomes useful once the global model has
        learned the easy classes. Reviewer: closer precedent is
        FedCorr-style client-reliability signals. We retain the
        `small_loss_fraction` key to match the config-flag name, but it
        is top-1 accuracy on val, not a loss-threshold fraction.

        Returns None when:
          - no val_loader attached (server-side override falls back to BVD)
          - the underlying client exposes no .model handle (future variants)
          - the val loader produces no (x, y) pairs
        Device handling: moves (x, y) to the model's device before each
        forward so GPU/MPS runs do not silently throw inside the forward
        and get swallowed by the broad except.
        """
        if self.val_loader is None:
            return None
        # Underlying client (honest / attacker variants) exposes its model
        # directly on .model. Give up silently if a future variant lacks
        # that handle so the pipeline keeps running with BVD fallback.
        model = getattr(self.underlying_client, "model", None)
        if model is None:
            return None
        model.eval()
        try:
            device = next(model.parameters()).device
        except StopIteration:
            # Model with no parameters -- degenerate case; fall back silently.
            return None
        correct = 0
        total = 0
        import torch as _torch
        with _torch.no_grad():
            for batch in self.val_loader:
                if isinstance(batch, (list, tuple)) and len(batch) == 2:
                    x, y = batch
                else:
                    continue
                try:
                    x = x.to(device)
                    y = y.to(device)
                    out = model(x)
                except Exception:
                    return None
                pred = out.argmax(dim=1)
                correct += int((pred == y).sum().item())
                total += int(y.shape[0])
        if total == 0:
            return None
        return correct / total

    def _prepare_fit_metrics(self, num_examples: int) -> Dict[str, Scalar]:
        """Prepare metrics to send back to server."""
        metrics = {
            "client_id": self.config.client_id,
            "client_type": self.config.client_type,
            "tavs_assignment": self.current_assignment,
            "trust_score": self.trust_score,
            "tier": self.tier,
            "round": self.round_number,
            "num_examples": num_examples,
            "is_verified": getattr(self, "_last_is_verified", True),
        }

        # Add attack-specific metrics if applicable
        if self.config.client_type != "honest":
            metrics["attack_intensity"] = self.config.attack_intensity

            if self.config.client_type == "layerwise":
                metrics["target_fraction"] = self.config.target_fraction

        # Forward the attack provenance the underlying attacker reported.
        # Whitelisted and coerced, because Flower's protobuf serde for fit
        # metrics accepts only bool/bytes/float/int/str -- an unexpected
        # type here fails the whole round rather than this one field.
        _under = getattr(self, "_last_underlying_metrics", None) or {}
        for _k, _cast in (("attack_executed", bool),
                          ("is_attacker", bool),
                          ("attack_type", str),
                          ("attack_unarmed_reason", str),
                          ("poison_norm", float),
                          # alie's per-coordinate guard metrics. Without these
                          # the "sigma is per-coordinate, not a scalar"
                          # property is checkable only from a unit test, never
                          # from a finished run's own output.
                          ("alie_perturbation_ratio", float),
                          ("alie_pert_cv_mean", float),
                          ("alie_pert_cv_min", float),
                          ("alie_dc_energy_fraction_mean", float),
                          ("evaded_this_round", bool),
                          # Attack-activity schedule. Without these two the
                          # key set on an inactive round never leaves the
                          # client, and the server cannot tell "quiet by
                          # schedule" from "quiet because it thought it was
                          # watched" -- which is the whole point of keeping
                          # the two flags separate.
                          ("inactive_this_round", bool),
                          ("attack_schedule", str)):
            if _k in _under:
                try:
                    metrics[_k] = _cast(_under[_k])
                except (TypeError, ValueError):
                    pass
        # An attacker that reported nothing at all is itself a finding: the
        # tally would read zero attacker client-rounds and look like an
        # honest run. Assert the attacker identity from config, which is
        # always known server-side anyway.
        if self.config.client_type != "honest":
            metrics.setdefault("is_attacker", True)
            metrics.setdefault("attack_executed", False)
            if not metrics.get("attack_executed"):
                # Name the RIGHT reason. An attacker that stood down because
                # it believed it was being watched is the adaptive-evasion
                # mechanism working as designed (adaptive_evasion defaults
                # True, and it stands down whenever current_assignment ==
                # "verified"). Reporting that as
                # "underlying_client_reported_nothing" would send the next
                # reader hunting for a plumbing bug instead.
                # Three distinct reasons, in precedence order. An attacker
                # the SCHEDULE left inactive is quiet by configuration, not
                # by evasion and not by a plumbing fault; reporting it as
                # "underlying_client_reported_nothing" would send the next
                # reader hunting a bug that is not there.
                if metrics.get("inactive_this_round"):
                    _reason = "inactive_by_schedule"
                elif metrics.get("evaded_this_round"):
                    _reason = "evaded_believing_it_was_verified"
                else:
                    _reason = "underlying_client_reported_nothing"
                metrics.setdefault("attack_unarmed_reason", _reason)
            else:
                # An executed attack has no unarmed reason. Leaving a stale
                # one alongside attack_executed=True is a contradiction the
                # analysis would have to guess its way out of.
                metrics.pop("attack_unarmed_reason", None)

        return metrics

    def get_tavs_statistics(self) -> Dict[str, Any]:
        """Get comprehensive TAVS client statistics."""
        return {
            "client_id": self.config.client_id,
            "client_type": self.config.client_type,
            "current_trust_score": self.trust_score,
            "current_tier": self.tier,
            "current_assignment": self.current_assignment,
            "total_rounds": len(self.assignment_history),
            "verification_count": sum(1 for h in self.assignment_history if h["assignment"] == "verified"),
            "promotion_count": sum(1 for h in self.assignment_history if h["assignment"] == "promoted"),
            "decoy_count": sum(1 for h in self.assignment_history if h.get("is_decoy", False)),
            "assignment_history": self.assignment_history[-10:],  # Last 10 rounds
            "training_history": self.training_history[-5:]  # Last 5 rounds
        }


def create_tavs_flower_client(config: TAVSClientConfig,
                             train_loader = None,
                             test_loader = None,
                             partition_id: int = None,
                             val_loader = None,
                             run_seed: int = None) -> TAVSFlowerClient:
    """
    Factory function to create TAVS Flower clients.

    Args:
        config: Client configuration
        train_loader: Training data loader
        test_loader: Test data loader (optional)
        partition_id: Partition index for cross-arm cohort alignment
            (see TAVSFlowerClient.__init__).
        val_loader: Held-out local val loader for small_loss_fraction
            (see TAVSFlowerClient.__init__).

    Returns:
        Configured TAVSFlowerClient instance
    """
    return TAVSFlowerClient(
        config=config,
        train_loader=train_loader,
        test_loader=test_loader,
        partition_id=partition_id,
        val_loader=val_loader,
        run_seed=run_seed,
    )