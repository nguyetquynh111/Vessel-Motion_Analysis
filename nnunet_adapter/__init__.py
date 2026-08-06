"""Adapter for the official nnU-Net v2 prediction CLI."""

from .inference import ModelConfig, build_predict_command, discover_model

__all__ = ["ModelConfig", "build_predict_command", "discover_model"]
