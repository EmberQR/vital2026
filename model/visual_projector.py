import torch
import torch.nn as nn


class VisualProjector(nn.Module):
    """Residual MLP with LayerNorm: maps LLM hidden states to vision feature space."""

    def __init__(self, hidden_size: int, vision_dim: int, dropout: float = 0.1):
        super().__init__()
        self.input_ln = nn.LayerNorm(hidden_size)
        self.expansion = nn.Linear(hidden_size, hidden_size)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Linear(hidden_size, vision_dim)
        self.final_ln = nn.LayerNorm(vision_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.input_ln(x)
        x = self.expansion(x)
        x = self.act(x)
        x = self.dropout(x)
        x = x + residual
        x = self.projection(x)
        x = self.final_ln(x)
        return x
