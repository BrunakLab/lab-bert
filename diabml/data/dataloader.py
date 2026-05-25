from functools import partial
from typing import List, Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.types import Number
from torch.utils import data

from diabml.data.finetune_dataset import PatientSingleTrajectoryDataset
from diabml.data.pretrain_dataset import PatientHistoryPretrainDataset
from diabml.utils.typing import PretrainBatch, TrajectoryBatch


def get_finetune_dataloader(
    dataset: PatientSingleTrajectoryDataset,
    padding_value: int,
    trajectory_length: int,
    **kwargs,
) -> data.DataLoader:
    collate_fn = partial(
        collate_finetune_trajectory_batch,
        trajectory_length=trajectory_length,
        padding_value=padding_value,
    )
    return data.DataLoader(
        dataset,
        drop_last=True,
        collate_fn=collate_fn,
        **kwargs,
    )


def get_pretrain_dataloader(
    dataset: PatientHistoryPretrainDataset,
    padding_value: int,
    trajectory_length: int,
    **kwargs,
) -> data.DataLoader:
    collate_fn = partial(
        pretrain_collate,
        trajectory_length=trajectory_length,
        padding_value=padding_value,
    )
    return data.DataLoader(
        dataset,
        drop_last=True,
        collate_fn=collate_fn,
        **kwargs,
    )


def fixed_pad_sequence(
    tensor: "Tensor", padding_length: int, padding_value: Optional[Number]
):
    padding = padding_length - tensor.size(0)
    if padding < 0:
        return tensor[padding:]

    if padding_value == None:
        nans = torch.full((padding,), torch.nan)
        return torch.cat([tensor, nans])
    return F.pad(tensor, (0, padding), value=padding_value)


def pretrain_collate(
    raw_batch: List[PretrainBatch], trajectory_length: int, padding_value: int
) -> PretrainBatch:
    trajectories = collate_pretrain_trajectory_batch(
        [elem for elem in raw_batch],
        trajectory_length=trajectory_length,
        padding_value=padding_value,
    )
    return trajectories


def collate_finetune_trajectory_batch(
    batches: List[TrajectoryBatch], trajectory_length: int, padding_value: int
) -> TrajectoryBatch:
    time_to_end = []
    code = []
    lab_values = []
    labels = []
    pids = []
    age_years = []
    genetics = []
    padding_func = partial(fixed_pad_sequence, padding_length=trajectory_length)
    for batch in batches:
        time_to_end.append(
            padding_func(batch["time_to_end"], padding_value=padding_value)
        )
        code.append(padding_func(batch["code"], padding_value=padding_value))
        lab_values.append(padding_func(batch["lab_values"], padding_value=None))
        labels.append(batch["labels"])
        pids.append(batch["pid"])
        age_years.append(batch["age_years"])

        batch_genetics = batch.get("genetics", None)
        if batch_genetics is not None:
            genetics.append(batch_genetics)

    code = data.default_collate(code)
    attention_mask = code != padding_value

    collated_batch: TrajectoryBatch = {
        "time_to_end": data.default_collate(time_to_end),
        "code": code.to(dtype=torch.int64),
        "lab_values": data.default_collate(lab_values),
        "age_years": data.default_collate(age_years),
        "labels": data.default_collate(labels),
        "pid": pids,
        "attention_mask": attention_mask,
    }

    return collated_batch


def collate_pretrain_trajectory_batch(
    batches: List[PretrainBatch], trajectory_length: int, padding_value: int
) -> PretrainBatch:
    time_to_end = []
    code = []
    lab_values = []
    lab_value_labels = []
    labels = []
    pids = []
    age_years = []
    padding_func = partial(fixed_pad_sequence, padding_length=trajectory_length)
    for batch in batches:
        time_to_end.append(
            padding_func(batch["time_to_end"], padding_value=padding_value)
        )
        code.append(padding_func(batch["code"], padding_value=padding_value))
        labels.append(padding_func(batch["labels"], padding_value=-100))
        pids.append(batch["pid"])
        age_years.append(batch["age_years"])

        lab_values.append(padding_func(batch["lab_values"], padding_value=None))
        lab_value_labels.append(
            padding_func(batch["lab_value_labels"], padding_value=None)
        )

    code = data.default_collate(code)
    attention_mask = code != padding_value

    collated_batch: PretrainBatch = {
        "time_to_end": data.default_collate(time_to_end),
        "code": code.to(dtype=torch.int64),
        "lab_values": data.default_collate(lab_values),
        "lab_value_labels": data.default_collate(lab_value_labels),
        "age_years": data.default_collate(age_years),
        "labels": data.default_collate(labels).to(torch.int64),
        "pid": pids,
        "attention_mask": attention_mask,
    }

    return collated_batch
