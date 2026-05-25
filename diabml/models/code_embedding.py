import torch
from torch import nn

from diabml.utils.typing import CodeEmbedStrategy, ValueEmbedStrategy

VALUE_FLAG_CLASSES = 11  # 10 from Oridinal classes (+1 because the classes start at 1)


def get_code_embedder(
    strategy: CodeEmbedStrategy, vocab_size: int, d_model: int, padding_idx: int
) -> nn.Module:
    match strategy:
        case "none":
            return DummyModule()
        case "embed":
            return nn.Embedding(vocab_size, d_model, padding_idx)
        case _:
            raise ValueError()


def get_value_embedder(
    strategy: ValueEmbedStrategy, d_model: int, padding_idx: int
) -> nn.Module:
    match strategy:
        case "none":
            return DummyModule()
        case "flag":
            return nn.Embedding(VALUE_FLAG_CLASSES, d_model, padding_idx)
        case "continuous":
            return FilmEmbedder(d_model)
        case _:
            raise ValueError()


class DummyModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x):
        raise NotImplementedError()


class Embedder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int,
        code_strategy: CodeEmbedStrategy,
        value_strategy: ValueEmbedStrategy,
    ):
        super().__init__()
        self.code_embedder = get_code_embedder(
            code_strategy, vocab_size, d_model, padding_idx
        )
        self.value_embedder = get_value_embedder(value_strategy, d_model, padding_idx)

    def forward(self, codes: torch.Tensor, lab_values: torch.Tensor):
        nan_mask = torch.isnan(lab_values)
        lab_values = torch.nan_to_num(lab_values, nan=0.0)

        if isinstance(self.code_embedder, DummyModule):
            assert isinstance(self.value_embedder, nn.Embedding)
            lab_values = lab_values.to(dtype=torch.int64)
            return self.value_embedder(lab_values)

        embeddings = self.code_embedder(codes)

        if isinstance(self.value_embedder, DummyModule):
            return embeddings
        elif isinstance(self.value_embedder, nn.Embedding):
            lab_values = lab_values.to(dtype=torch.int64)
            val_embeddings = self.value_embedder(lab_values)
        elif isinstance(self.value_embedder, FilmEmbedder):
            val_embeddings = self.value_embedder(embeddings, lab_values)
        else:
            raise RuntimeError()

        val_embeddings[nan_mask] = 0
        return embeddings + val_embeddings


class FilmEmbedder(nn.Module):
    """
    Embeds and applies a version of FiLM (https://doi.org/10.48550/arXiv.1709.07871) as a feature-wise affine transformation conditional on whether a continous value exists or not.
    If continous values are not passed this is just a nn.Embedding layer.
    """

    def __init__(self, d_model: int, alpha: int = 5):
        super().__init__()
        self.alpha = alpha

        self.film = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, d_model * 3)
        )
        self.proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        code_embeddings: torch.Tensor,
        values: torch.Tensor,
    ):
        values = values.unsqueeze(-1)

        # Apply FiLM to condition on the numeric value
        gamma_beta = self.film(code_embeddings)
        gamma_neg, gamma_pos, beta = gamma_beta.chunk(3, dim=-1)

        gate = torch.sigmoid(self.alpha * values)

        gamma = (1 - gate) * gamma_neg + gate * gamma_pos

        modulated = gamma * values + beta
        value_emb = self.proj(modulated)

        return value_emb
