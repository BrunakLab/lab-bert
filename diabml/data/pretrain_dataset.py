import os
import os.path as p
import random
from logging import getLogger
from typing import Tuple

import polars as pl
import torch
from torch.utils import data

from diabml.data.finetune_dataset import subset_dataset
from diabml.utils.config import PretrainDataConfig
from diabml.utils.tokenizer import MASK_TOKEN, UNK_TOKEN, Tokenizer
from diabml.utils.typing import (
    DataInputCols,
    PretrainBatch,
    TruncationMode,
)

EVENTS_FILE = "events.pt"
METADATA_FILE = "indexes.pt"

logger = getLogger(__name__)


class PatientHistoryPretrainDataset(data.Dataset):
    def __init__(
        self,
        event_data: torch.Tensor,
        metadata: torch.Tensor,
        tokenizer: Tokenizer,
        trajectory_length: int,
        token_mask_probability: float = 0.15,
        token_unchanged_probability: float = 0.1,
        token_random_probability: float = 0.1,
        truncation_mode: TruncationMode = TruncationMode.start,
        data_fraction: float = 1.0,
    ):
        """Dataset for loading patient histories. Patient events are sampled according to the start_idx and maximum_end_idx given in metadata. These idx should correspond to the first and last event idx in the event_data. The getitem further masks the input depending on the config given suitable for MLM.

        Args:
            event_data: Expects a tensor with 2d tensors. Second dimensions is required to have corresponding to the following columns(pid, age, index) and optionally value if continous features are included.
            trajectory_metadata: Reprents an observation as a 2d tensor. Second dimension should correspond to the following columns (pid, start_idx, minimum_end_idx, maximum_end_idx, patient_end_idx)
            max_trajectory_length: Trajectories longer than max_trajectory_length will be shortened.
        """

        self.event_data = event_data
        self.metadata = metadata
        if data_fraction != 1:
            self.metadata = subset_dataset(self.metadata, data_fraction)
        self.tokenizer = tokenizer
        self.trajectory_length = trajectory_length
        self.token_mask_probability = token_mask_probability
        self.token_random_probability = token_random_probability
        self.token_unchanged_probability = token_unchanged_probability
        self.truncation_mode = truncation_mode

    def __getitem__(self, idx) -> PretrainBatch:
        metadata = self.metadata[idx].tolist()
        pid, patient_start, patient_traj_end, _ = metadata
        trajectory = self._extract_trajectory(pid, patient_start, patient_traj_end)

        return trajectory

    def __len__(self):
        return len(self.metadata)

    def _extract_trajectory(self, pid: int, start: int, end: int) -> PretrainBatch:
        start, end = self._truncate_trajectory_period(start, end)

        data = self.event_data[start : end + 1].clone()
        codes, age_days, lab_values = (
            data[:, 1],
            data[:, 2],
            data[:, 3],
        )
        lab_value_labels = lab_values.clone()
        if self.token_mask_probability > 0:
            codes, labels = self._mask_input(codes)
            lab_values[codes == self.tokenizer.get(MASK_TOKEN)["token_index"]] = (
                torch.nan
            )
            lab_values[codes == self.tokenizer.get(UNK_TOKEN)["token_index"]] = (
                torch.nan
            )
        else:
            labels = torch.full_like(codes.view(-1), -100)
        time_to_end = age_days[-1] - age_days
        trajectory: PretrainBatch = {
            "pid": pid,
            "age_years": age_days[-1] / 365,
            "time_to_end": time_to_end,
            "code": codes,
            "labels": labels,
            "lab_values": lab_values,
            "lab_value_labels": lab_value_labels,
        }
        return trajectory

    def _truncate_trajectory_period(self, start: int, end: int) -> Tuple[int, int]:
        max_slice_size = self.trajectory_length - 1
        if end - start <= max_slice_size:
            return start, end
        elif self.truncation_mode == TruncationMode.start:
            return end - max_slice_size, end
        elif self.truncation_mode == TruncationMode.end:
            return start, start + max_slice_size
        elif self.truncation_mode == TruncationMode.random:
            if random.random() > 0.5:
                return start, start + max_slice_size
            else:
                return end - max_slice_size, end
        else:
            raise ValueError

    def _mask_input(self, codes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        num_tokens = codes.numel()
        flat_codes = codes.view(-1)

        num_mask = int(self.token_mask_probability * num_tokens)
        mask_indices = torch.randperm(num_tokens, device=codes.device)[:num_mask]

        rand_vals = torch.rand(num_mask, device=codes.device)
        p_rand = self.token_random_probability
        p_keep = self.token_unchanged_probability
        p_mask_token = 1.0 - p_rand - p_keep

        mask_token_mask = rand_vals < p_mask_token
        random_token_mask = rand_vals >= p_mask_token + p_keep

        labels = torch.full_like(flat_codes, fill_value=-100)
        labels[mask_indices] = flat_codes[mask_indices].clone()

        if mask_token_mask.any():
            flat_codes[mask_indices[mask_token_mask]] = self.tokenizer.get(MASK_TOKEN)[
                "token_index"
            ]

        if random_token_mask.any():
            low = len(self.tokenizer.additional_vocabulary)
            high = len(self.tokenizer)
            rand_tokens = torch.randint(
                low=low,
                high=high,
                size=(int(random_token_mask.sum().item()),),
                device=codes.device,
                dtype=codes.dtype,
            )
            flat_codes[mask_indices[random_token_mask]] = rand_tokens

        return flat_codes.view_as(codes), labels.view_as(codes)

    @classmethod
    def from_cache(cls, dir: str, tokenizer: Tokenizer, **kwargs):
        logger.info(f"Loading dataset from: {dir}")
        metadata = torch.load(p.join(dir, METADATA_FILE), weights_only=True)
        events = torch.load(p.join(dir, EVENTS_FILE), weights_only=True)
        return cls(events, metadata, tokenizer, **kwargs)

    @classmethod
    def from_polars(
        cls,
        data: pl.DataFrame,
        minimum_events: int,
        months_stride: int,
        **kwargs,
    ):
        events, metadata = convert_to_pytorch(
            data=data,
            minimum_events=minimum_events,
            months_stride=months_stride,
        )
        cls(event_data=events, metadata=metadata, **kwargs)

    @classmethod
    def polars_to_cache(
        cls,
        data: pl.DataFrame,
        dir: str,
        minimum_events: int,
        months_stride: int,
    ):
        events, metadata = convert_to_pytorch(
            data=data,
            minimum_events=minimum_events,
            months_stride=months_stride,
        )
        save_to_dir(dir, event_data=events, metadata=metadata)

    def to_cache(self, dir: str):
        save_to_dir(dir, metadata=self.metadata, event_data=self.event_data)


def save_to_dir(dir: str, metadata, event_data):
    os.makedirs(dir, exist_ok=True)
    torch.save(metadata, p.join(dir, METADATA_FILE))
    torch.save(event_data, p.join(dir, EVENTS_FILE))


def convert_to_pytorch(data: pl.DataFrame, minimum_events: int, months_stride: int):
    GLOBAL_IDX = "global_idx"
    DAYS_TO_FIRST_EVENT = "days_to_first_event"
    TRAJ_ENDPOINT_ID = "traj_endpoint_id"
    TRAJ_ENDPOINT_IDX = "traj_endpoint_idx"
    PATIENT_START_IDX = "patient_start_idx"
    PATIENT_END_IDX = "patient_end_idx"

    data = data.sort(
        pl.col(DataInputCols.person_id),
        pl.col(DataInputCols.days_from_birth),
    ).with_row_index(GLOBAL_IDX)

    patient_idxs = data.group_by(DataInputCols.person_id).agg(
        pl.col(GLOBAL_IDX).max().alias(PATIENT_END_IDX),
        pl.col(GLOBAL_IDX).min().alias(PATIENT_START_IDX),
    )
    traj_endpoint_idxs = data.with_columns(
        pl.col(DataInputCols.days_from_birth)
        .sub(pl.col(DataInputCols.days_from_birth).min().over(DataInputCols.person_id))
        .alias(DAYS_TO_FIRST_EVENT),
    )

    traj_endpoint_idxs = traj_endpoint_idxs.with_columns(
        pl.col(DAYS_TO_FIRST_EVENT)
        .floordiv(months_stride * 30)
        .alias(TRAJ_ENDPOINT_ID),
    )

    traj_endpoint_idxs = traj_endpoint_idxs.group_by(
        DataInputCols.person_id, TRAJ_ENDPOINT_ID
    ).agg(
        pl.col(GLOBAL_IDX).max().alias(TRAJ_ENDPOINT_IDX),
    )

    metadata = (
        patient_idxs.join(traj_endpoint_idxs, on=DataInputCols.person_id)
        .filter(
            pl.col(PATIENT_START_IDX).add(minimum_events).le(pl.col(TRAJ_ENDPOINT_IDX))
        )
        .select(
            DataInputCols.person_id,
            PATIENT_START_IDX,
            TRAJ_ENDPOINT_IDX,
            PATIENT_END_IDX,
        )
        .to_torch(dtype=pl.Int64)
    )
    events = data.select(
        DataInputCols.person_id,
        "token_index",
        DataInputCols.days_from_birth,
        DataInputCols.val,
    ).to_torch(dtype=pl.Float32)
    return events, metadata
