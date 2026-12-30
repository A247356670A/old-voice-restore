"""Minimal stand-in: UniPASE's PostNet only inherits from this class, so the full ESPnet package is not needed."""
import torch


class AbsSeparator(torch.nn.Module):
    pass
