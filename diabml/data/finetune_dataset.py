import os
import os.path as p
from logging import getLogger

import polars as pl
import torch
from torch.utils.data import Dataset

from diabml.utils.typing import (
    DataInputCols,
    FinetuneMetadataCols,
    TrajectoryBatch,
    TrajectoryInput,
)

EVENTS_FILE = "events.pt"
METADATA_FILE = "indexes.pt"
GENETICS_FILE = "genetics.pt"

logger = getLogger(__name__)


class PatientSingleTrajectoryDataset(Dataset):
    def __init__(
        self,
        event_data: torch.Tensor,
        metadata: torch.Tensor,
        trajectory_length: int,
        dataset_frac: float = 1,
    ) -> None:
        self.event_data = event_data
        self.metadata = subset_dataset(metadata, dataset_frac)
        self.trajectory_length = trajectory_length

    def __getitem__(self, index) -> TrajectoryBatch:
        trajectory = self.trajectory(index)

        item: TrajectoryBatch = {
            "pid": int(self.pid(index)),
            "labels": self.label(index),
            "age_years": trajectory["age_years"],
            "code": trajectory["code"],
            "time_to_end": trajectory["time_to_end"],
            "lab_values": trajectory["lab_values"],
        }

        return item

    @classmethod
    def from_polars(
        cls,
        data: pl.DataFrame,
        labels: pl.DataFrame,
        **kwargs,
    ):
        event_data, metadata = _from_polars(data, labels)
        return PatientSingleTrajectoryDataset(
            event_data=event_data, metadata=metadata, **kwargs
        )

    @classmethod
    def from_cache(cls, dir: str, **kwargs):
        logger.info(f"Loading dataset from: {dir}")
        metadata = torch.load(p.join(dir, METADATA_FILE), weights_only=True)
        event_data = torch.load(p.join(dir, EVENTS_FILE), weights_only=True)
        return cls(event_data, metadata, **kwargs)

    @classmethod
    def from_polars_to_cache(
        cls,
        data: pl.DataFrame,
        labels: pl.DataFrame,
        dir: str,
    ):
        event_data, metadata = _from_polars(data, labels)
        _to_cache(dir, event_data=event_data, metadata=metadata)

    def to_cache(self, dir: str):
        _to_cache(dir, event_data=self.event_data, metadata=self.metadata)

    def pid(self, index: int) -> int:
        return int(self.metadata[index, 0].item())

    def patient_start(self, index: int) -> int:
        return int(self.metadata[index, 1].item())

    def patient_end(self, index: int) -> int:
        return int(self.metadata[index, 2].item() + 1)

    def label(self, index: int) -> torch.Tensor:
        return self.metadata[index, 3]

    def trajectory(self, index: int) -> TrajectoryInput:
        events = self.event_data[self.patient_start(index) : self.patient_end(index), :]

        token_idxs, days_from_birth, lab_values = (
            events[:, 1],
            events[:, 2],
            events[:, 3],
        )

        if len(token_idxs) > self.trajectory_length:
            token_idxs = token_idxs[-self.trajectory_length :]
            days_from_birth = days_from_birth[-self.trajectory_length :]
            lab_values = lab_values[-self.trajectory_length :]

        return {
            "code": token_idxs,
            "time_to_end": days_from_birth[-1] - days_from_birth,
            "age_years": days_from_birth[-1] // 365,
            "lab_values": lab_values,
        }

    def __len__(self):
        return len(self.metadata)


def _from_polars(
    data: pl.DataFrame,
    labels: pl.DataFrame,
) -> tuple[torch.Tensor, torch.Tensor]:
    ROW_INDEX_COL = "row_index"
    START_PATIENT_INDEX = "start_patient_idx"
    END_PATIENT_INDEX = "end_patient_idx"

    data = data.sort(DataInputCols.person_id, DataInputCols.days_from_birth).select(
        DataInputCols.person_id,
        "token_index",
        DataInputCols.days_from_birth,
        DataInputCols.val,
    )
    indexes = (
        data.with_row_index(name=ROW_INDEX_COL)
        .group_by(DataInputCols.person_id)
        .agg(
            pl.col(ROW_INDEX_COL).max().alias(END_PATIENT_INDEX),
            pl.col(ROW_INDEX_COL).min().alias(START_PATIENT_INDEX),
        )
    )

    metadata = (
        labels.join(indexes, on=FinetuneMetadataCols.person_id)
        .select(
            FinetuneMetadataCols.person_id,
            START_PATIENT_INDEX,
            END_PATIENT_INDEX,
            FinetuneMetadataCols.label,
        )
        .sort(FinetuneMetadataCols.person_id)
    )

    return data.to_torch(dtype=pl.Float32), metadata.to_torch(dtype=pl.Int64)


def _to_cache(
    dir: str,
    event_data: torch.Tensor,
    metadata: torch.Tensor,
):
    os.makedirs(dir, exist_ok=True)
    torch.save(metadata, p.join(dir, METADATA_FILE))
    torch.save(event_data, p.join(dir, EVENTS_FILE))


def subset_dataset(data: torch.Tensor, frac: float):
    N = data.size(0)
    idx = torch.randperm(N)[: int(frac * N)]
    subset = data[idx]
    return subset
