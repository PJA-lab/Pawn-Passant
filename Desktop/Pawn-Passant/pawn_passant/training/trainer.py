"""Neural network training loop."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.optimizer import Optimizer

from pawn_passant.config.logging import get_logger
from pawn_passant.engine.neural_network import PolicyValueNetwork
from pawn_passant.exceptions import ReplayBufferEmptyError
from pawn_passant.training.replay_buffer import ReplayBuffer
from pawn_passant.utils.device import get_device

logger = get_logger(__name__)


@dataclass
class TrainingMetrics:
    """Metrics from a training run."""

    total_loss: float
    policy_loss: float
    value_loss: float
    learning_rate: float
    batch_count: int
    duration_seconds: float


class Trainer:
    """Train policy-value network on replay buffer samples."""

    def __init__(
        self,
        model: PolicyValueNetwork,
        learning_rate: float = 0.001,
        weight_decay: float = 0.0001,
        gradient_clip_norm: float = 1.0,
        device: torch.device | None = None,
        optimizer: Optimizer | None = None,
    ) -> None:
        self.model = model
        self.device = device or get_device()
        self.model.to(self.device)
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.gradient_clip_norm = gradient_clip_norm
        self.optimizer = optimizer or AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    def train_epoch(
        self,
        replay_buffer: ReplayBuffer,
        batch_size: int,
    ) -> TrainingMetrics:
        """Run one training epoch over the replay buffer."""
        if len(replay_buffer) < batch_size:
            raise ReplayBufferEmptyError(
                f"Buffer size {len(replay_buffer)} < batch size {batch_size}"
            )

        self.model.train()
        start = time.time()

        total_loss_sum = 0.0
        policy_loss_sum = 0.0
        value_loss_sum = 0.0
        batch_count = 0

        num_batches = max(1, len(replay_buffer) // batch_size)

        for _ in range(num_batches):
            experiences = replay_buffer.sample(batch_size)
            board_states, policy_targets, value_targets = replay_buffer.to_batch_tensors(
                experiences
            )

            board_states = board_states.to(self.device)
            policy_targets = policy_targets.to(self.device)
            value_targets = value_targets.to(self.device)

            policy_logits, values = self.model(board_states)

            log_probs = F.log_softmax(policy_logits, dim=-1)
            policy_loss = -(policy_targets * log_probs).sum(dim=-1).mean()
            value_loss = F.mse_loss(values, value_targets)
            total_loss = policy_loss + value_loss

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip_norm)
            self.optimizer.step()

            total_loss_sum += float(total_loss.item())
            policy_loss_sum += float(policy_loss.item())
            value_loss_sum += float(value_loss.item())
            batch_count += 1

        duration = time.time() - start
        lr = self.optimizer.param_groups[0]["lr"]

        metrics = TrainingMetrics(
            total_loss=total_loss_sum / batch_count,
            policy_loss=policy_loss_sum / batch_count,
            value_loss=value_loss_sum / batch_count,
            learning_rate=lr,
            batch_count=batch_count,
            duration_seconds=duration,
        )

        logger.info(
            "Training epoch: loss=%.4f policy=%.4f value=%.4f batches=%d",
            metrics.total_loss,
            metrics.policy_loss,
            metrics.value_loss,
            metrics.batch_count,
        )

        return metrics

    def train_epochs(
        self,
        replay_buffer: ReplayBuffer,
        batch_size: int,
        epochs: int,
    ) -> list[TrainingMetrics]:
        """Run multiple training epochs."""
        return [self.train_epoch(replay_buffer, batch_size) for _ in range(epochs)]
