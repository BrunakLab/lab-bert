import os.path as p
from logging import getLogger

import torch
from torch.utils.data import Dataset

from diabml.utils.typing import EmbeddingBatch

EVENTS_FILE = "events.pt"
METADATA_FILE = "indexes.pt"

logger = getLogger(__name__)


class PatientEmbeddingDataset(Dataset):
    def __init__(
        self,
        embeddings: dict[str, torch.Tensor],
        event_data: torch.Tensor,
        metadata: torch.Tensor,
        genetics: torch.Tensor | None = None,
        pooled: bool = False,
        dataset_frac: float = 1,
    ) -> None:
        self.events = event_data
        self.pooled = pooled
        self.embeddings = embeddings
        self.genetics = genetics
        self.metadata = metadata[metadata[:, 0].argsort(), :]

        if self.genetics is not None:
            assert dataset_frac == 1
            # have to subsample the other data to ensure correct sampling
            self.metadata = self.metadata[
                torch.isin(self.metadata[:, 0], self.genetics[:, 0])
            ]
            embedding_mask = torch.isin(self.embeddings["id"], self.genetics[:, 0])
            self.embeddings = {k: v[embedding_mask] for k, v in self.embeddings.items()}
            self.genetics = self.genetics[
                torch.isin(self.genetics[:, 0], self.metadata[:, 0]), :
            ]
            self.genetics_idx_map = self.genetics[:, 0].argsort()
        else:
            self.genetics_idx_map = None

        self.idxs = subset_idxs(self.metadata, dataset_frac)
        self.embedding_idx_map = self.embeddings["id"].argsort()

        # Check that the order and number of observations are correct
        if self.genetics is not None and self.genetics_idx_map is not None:
            assert sum(
                [
                    (
                        self.genetics[self.genetics_idx_map[idx], 0]
                        == self.metadata[idx, 0]
                    ).item()
                    for idx in self.idxs.tolist()
                ]
            ) == len(self.idxs)
        assert sum(
            [
                (
                    self.embeddings["id"][self.embedding_idx_map[idx]]
                    == self.metadata[idx, 0]
                ).item()
                for idx in self.idxs.tolist()
            ]
        ) == len(self.idxs)

    def __getitem__(self, i) -> EmbeddingBatch:
        index = int(self.idxs[i].item())
        pid = int(self.pid(index))
        embedding_key = "pooled" if self.pooled else "encoding"
        codes = self.trajectory(index)
        item: EmbeddingBatch = {
            "pid": pid,
            "labels": self.label(index),
            "code": codes,
            "embedding": self.embeddings[embedding_key][self.embedding_idx_map[index]],
            "attention_mask": codes != 0,
        }
        if self.genetics_idx_map is not None and self.genetics is not None:
            item["genetics"] = self.genetics[self.genetics_idx_map[index], 1:]

        return item

    @classmethod
    def from_cache(
        cls,
        data_dir: str,
        embedding_path: str,
        genetics: torch.Tensor | None = None,
        **kwargs,
    ):
        logger.info(f"Loading dataset from: {data_dir}")
        metadata = torch.load(p.join(data_dir, METADATA_FILE), weights_only=True)
        events = torch.load(p.join(data_dir, EVENTS_FILE), weights_only=True)
        logger.info(f"Loading embeddings from: {embedding_path}")
        embeddings = torch.load(p.join(embedding_path), weights_only=True)
        return cls(embeddings, events, metadata, genetics, **kwargs)

    def pid(self, index: int) -> int:
        return int(self.metadata[index, 0].item())

    def label(self, index: int) -> torch.Tensor:
        return self.metadata[index, 3]

    def embedding_dim(self) -> int:
        return self.embeddings["encoding"].shape[2]

    @property
    def trajectory_length(self) -> int:
        return self.embeddings["encoding"].shape[1]

    def patient_start(self, index: int) -> int:
        return int(self.metadata[index, 1].item())

    def patient_end(self, index: int) -> int:
        return int(self.metadata[index, 2].item() + 1)

    def trajectory(self, index: int) -> torch.Tensor:
        events = self.events[self.patient_start(index) : self.patient_end(index), :]
        token_idxs = events[:, 1]

        if len(token_idxs) > self.trajectory_length:
            token_idxs = token_idxs[-self.trajectory_length :]
        elif len(token_idxs) < self.trajectory_length:
            pad_len = self.trajectory_length - len(token_idxs)
            pad = torch.full(
                (pad_len,),
                0,
            )
            token_idxs = torch.cat([token_idxs, pad], dim=0)

        return token_idxs

    def __len__(self):
        return len(self.idxs)


def subset_idxs(data: torch.Tensor, frac: float):
    data = data.clone()
    N = data.size(0)
    return torch.randperm(N)[: int(frac * N)]
