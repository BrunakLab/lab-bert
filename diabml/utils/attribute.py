from dataclasses import dataclass

import torch
from captum.attr import LayerIntegratedGradients
from torch.utils.data import DataLoader
from tqdm import tqdm

from diabml.models.registry_model import (
    EhrAttnLRPModelForClassification,
    EhrModelForClassification,
)


@dataclass
class AttributeResult:
    ids: list[int]
    codes: list[list[int]]
    relevances: list[list[float]]

    values: list[int]


#
def attribute_lrp(dataloader: DataLoader, model: EhrAttnLRPModelForClassification):
    device = torch.device("cuda")
    model = model.to(device=device, dtype=torch.bfloat16)
    for param in model.parameters():
        param.requires_grad = False

    pids, codes, relevances, values = [], [], [], []
    for batch in tqdm(dataloader):
        embeddings = model.registry_model.embeddings(
            codes=batch["code"].to(device=device),
            lab_values=batch["lab_values"].to(device=device, dtype=torch.bfloat16),
            timestamps=batch["time_to_end"].to(device=device, dtype=torch.bfloat16),
            ages=batch["age_years"].to(device=device, dtype=torch.bfloat16),
        ).squeeze()

        logits = model(
            batch,
            input_embeddings=embeddings.requires_grad_(True),
            attention_mask=batch["attention_mask"].to(device=device).squeeze(),
        )

        # get gradients with regards to summed loss
        logits.sum().backward()

        relevance = (embeddings * embeddings.grad).float().sum(-1).detach().cpu()

        # Try without relevances
        # relevance = relevance / relevance.abs().max()

        attention_mask = batch["attention_mask"]
        code = batch["code"][attention_mask].flatten().tolist()
        value = batch["lab_values"][attention_mask].flatten().tolist()
        ids_flat = []
        for i, n in zip(batch["pid"], attention_mask.sum(dim=-1).tolist()):
            ids_flat.extend([i] * n)

        relevances.extend(relevance[attention_mask])
        codes.extend(code)
        values.extend(value)
        pids.extend(ids_flat)
    return AttributeResult(ids=pids, codes=codes, relevances=relevances, values=values)


def attribute_integrated_gradients(
    dataloader: DataLoader, model: EhrModelForClassification
):
    device = torch.device("cuda")
    model = model.to(device=device, dtype=torch.bfloat16)
    explainer = LayerIntegratedGradients(
        model, model.registry_model.embeddings.embedder
    )
    attribution_result, codes, values, pids = [], [], [], []
    for batch in tqdm(dataloader):
        attention_mask = batch["attention_mask"]
        attributions = explainer.attribute(
            inputs=(
                batch["code"].to(device=device),
                batch["lab_values"].to(device=device, dtype=torch.bfloat16),
                batch["time_to_end"].to(device=device, dtype=torch.bfloat16),
                batch["age_years"].to(device=device, dtype=torch.bfloat16),
                attention_mask.to(device=device),
            )
        )
        attributions = (
            attributions.sum(dim=-1)[attention_mask].detach().cpu().flatten().tolist()
        )
        code = batch["code"][attention_mask].flatten().tolist()
        value = batch["lab_values"][attention_mask].flatten().tolist()
        ids_flat = []
        for i, n in zip(batch["pid"], attention_mask.sum(dim=-1).tolist()):
            ids_flat.extend([i] * n)

        attribution_result.extend(attributions)
        codes.extend(code)
        values.extend(value)
        pids.extend(ids_flat)
    return AttributeResult(
        ids=pids, codes=codes, relevances=attribution_result, values=values
    )
