import torch
from torch import nn


class PositionalEmbedding(nn.Module):
    def __init__(self, nbands: int, d_model: int) -> None:
        super().__init__()
        self.d_hidden = d_model // 4
        self.d_time = d_model // 8
        self.d_age = d_model // 8
        self.time_embedding = FourierTimeEmbedding(
            embedding_dim=self.d_time, nbands=nbands
        )
        self.age_embedding = nn.Linear(1, self.d_age)
        self.combination_mlp = nn.Sequential(
            nn.Linear(self.d_time + self.d_age, self.d_hidden),
            nn.GELU(),
            nn.Linear(self.d_hidden, d_model),
        )

    def forward(self, time: torch.Tensor, age_years: torch.Tensor) -> torch.Tensor:
        # time: [batch, seq_len], age: [batch]
        time_embedding = self.time_embedding(time)  # [batch, seq_len, d_time]

        age_normalized = (age_years / 100).unsqueeze(1)
        age_embedding = self.age_embedding(age_normalized)  # [batch, d_age]
        age_embedding = age_embedding.unsqueeze(1).expand(
            -1, time_embedding.shape[1], -1
        )  # [batch, seq_len, hidden]
        return self.combination_mlp(torch.cat([time_embedding, age_embedding], dim=-1))


class FourierTimeEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, nbands: int = 6, max_freq: float = 0.01):
        super().__init__()
        self.register_buffer("freqs", torch.linspace(1.0, max_freq, steps=nbands))
        self.proj = nn.Linear(nbands * 2, embedding_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len]
        x = x.unsqueeze(-1)  # [batch, seq_len, 1]
        angles = 2 * torch.pi * x * self.freqs  # [batch, seq_len, num_bands]
        encoding = torch.cat(
            [angles.sin(), angles.cos()], dim=-1
        )  # [batch, seq_len, 2 * num_bands]
        return self.proj(encoding)
