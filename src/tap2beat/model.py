"""LSTM encoder-decoder with aligned tap conditioning and eight output classes."""

import torch
from torch import nn


class Tap2Beat(nn.Module):
    """Batch-first tensors: inputs [B,32], logits [B,32,8]. BOS=8 is input-only.

    The decoder also sees the current tap because this task has known alignment.
    The encoder supplies global context; previous drum tokens supply local history.
    """

    def __init__(self, hidden_size: int = 128, embedding_size: int = 32):
        super().__init__()
        self.config = {"hidden_size": hidden_size, "embedding_size": embedding_size}
        self.tap_embedding = nn.Embedding(2, embedding_size)
        self.drum_embedding = nn.Embedding(9, embedding_size)
        self.encoder = nn.LSTM(embedding_size, hidden_size, batch_first=True)
        self.decoder = nn.LSTM(2 * embedding_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 8)

    def forward(self, taps: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Full teacher forcing, vectorized over the whole target sequence."""
        embedded = self.tap_embedding(taps)
        _, state = self.encoder(embedded)
        bos = torch.full_like(targets[:, :1], 8)
        previous = torch.cat([bos, targets[:, :-1]], dim=1)
        inputs = torch.cat([self.drum_embedding(previous), embedded], dim=-1)
        decoded, _ = self.decoder(inputs, state)
        return self.output(decoded)

    @torch.no_grad()
    def generate(self, taps: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
        """Autoregressive generation: zero temperature is greedy, positive samples."""
        if temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        embedded = self.tap_embedding(taps)
        _, state = self.encoder(embedded)
        previous = torch.full((taps.shape[0],), 8, device=taps.device, dtype=torch.long)
        result = []
        for step in range(taps.shape[1]):
            inputs = torch.cat([self.drum_embedding(previous), embedded[:, step]], dim=-1)
            decoded, state = self.decoder(inputs[:, None], state)
            logits = self.output(decoded[:, 0])
            if temperature == 0:
                previous = logits.argmax(-1)
            else:
                previous = torch.multinomial((logits / temperature).softmax(-1), 1)[:, 0]
            result.append(previous)
        return torch.stack(result, dim=1)
