"""Device selection utilities."""

import torch


def get_device() -> torch.device:
    """Return CUDA device when available, otherwise CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
