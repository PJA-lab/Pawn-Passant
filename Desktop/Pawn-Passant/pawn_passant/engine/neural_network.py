"""Policy-and-value neural network architecture."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from pawn_passant.chess.board_encoder import NUM_PLANES
from pawn_passant.chess.move_encoder import ACTION_SPACE_SIZE


@dataclass(frozen=True)
class NetworkConfig:
    """Architecture configuration for the policy-value network."""

    channels: int = 64
    residual_blocks: int = 4
    input_planes: int = NUM_PLANES
    action_space_size: int = ACTION_SPACE_SIZE


class ResidualBlock(nn.Module):
    """Convolutional residual block with batch normalization."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class PolicyValueNetwork(nn.Module):
    """Compact convolutional policy-and-value network."""

    def __init__(self, config: NetworkConfig | None = None) -> None:
        super().__init__()
        self.config = config or NetworkConfig()

        self.input_conv = nn.Sequential(
            nn.Conv2d(
                self.config.input_planes,
                self.config.channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(self.config.channels),
            nn.ReLU(),
        )

        self.residual_blocks = nn.Sequential(
            *[ResidualBlock(self.config.channels) for _ in range(self.config.residual_blocks)]
        )

        self.policy_head = nn.Sequential(
            nn.Conv2d(self.config.channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, self.config.action_space_size),
        )

        self.value_head = nn.Sequential(
            nn.Conv2d(self.config.channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh(),
        )

    def forward(
        self,
        board_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning (policy_logits, value).

        Args:
            board_tensor: Shape (batch, planes, 8, 8) or (planes, 8, 8).

        Returns:
            policy_logits: Shape (batch, action_space_size)
            value: Shape (batch, 1) in range [-1, 1]
        """
        if board_tensor.dim() == 3:
            board_tensor = board_tensor.unsqueeze(0)

        if board_tensor.dim() != 4:
            raise ValueError(f"Expected 3D or 4D input, got shape {board_tensor.shape}")

        batch, planes, height, width = board_tensor.shape
        if planes != self.config.input_planes or height != 8 or width != 8:
            raise ValueError(
                f"Expected shape (batch, {self.config.input_planes}, 8, 8), "
                f"got {board_tensor.shape}"
            )

        features = self.input_conv(board_tensor)
        features = self.residual_blocks(features)

        policy_logits = self.policy_head(features)
        value = self.value_head(features)

        return policy_logits, value

    def predict(
        self,
        board_tensor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference-mode forward pass."""
        self.eval()
        with torch.no_grad():
            return self.forward(board_tensor)
