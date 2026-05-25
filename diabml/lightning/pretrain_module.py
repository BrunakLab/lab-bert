import math
from collections import defaultdict
from typing import Callable, Optional, Tuple

import lightning as L
import torch
import torch.nn.functional as F
from lightning.pytorch.utilities import grad_norm
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import Tensor

from diabml.models.registry_model import EhrAttnLRPModelForPretrain, EhrModelForPretrain
from diabml.utils.typing import (
    CodeEmbedStrategy,
    Event,
    PretrainBatch,
    PreTrainStepOutput,
    ValueEmbedStrategy,
)


class LitForPretrain(L.LightningModule):
    def __init__(
        self,
        model: EhrModelForPretrain | EhrAttnLRPModelForPretrain,
        learning_rate: float,
        warmup_steps: int = 50000,
        lr_scheduler_steps: int = 1000000,
        class_mapping: Optional[dict[int, Event]] = None,
        value_strategy: ValueEmbedStrategy = "continuous",
        code_strategy: CodeEmbedStrategy = "embed",
    ) -> None:
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self.lr_scheduler_steps = lr_scheduler_steps
        self.val_log_freq = 10
        self.val_step = 0
        self.train_targets = []
        self.train_preds = []
        self.val_targets = []
        self.val_preds = []
        self.class_mapping = class_mapping
        self.value_strategy = value_strategy
        self.code_strategy = code_strategy

    def training_step(self, batch: PretrainBatch, batch_idx: int):
        output = self._step(batch)
        self._log_step(output, prefix="train")

        return self._return_loss(output)

    def _step(self, batch: PretrainBatch) -> PreTrainStepOutput:
        mlm_logits, predicted_values = self._do_forward(batch)
        mlm_logits = mlm_logits.view(-1, mlm_logits.size(-1))
        labels = batch["labels"].view(-1)
        mlm_loss = F.cross_entropy(mlm_logits, labels, ignore_index=-100)

        predicted_values = predicted_values.view(-1, predicted_values.size(-1))
        lab_labels = batch["lab_value_labels"].view(-1)
        mask = labels != -100
        if self.value_strategy == "continuous":
            lab_value_loss = masked_mse_loss(predicted_values[mask], lab_labels[mask])
        else:
            lab_mask = mask & ~torch.isnan(lab_labels)
            lab_value_loss = F.cross_entropy(
                predicted_values[lab_mask], lab_labels[lab_mask].to(dtype=torch.long)
            )

        preds = mlm_logits[mask].argmax(-1).detach().cpu()
        targets = labels[mask].detach().cpu()
        return {
            "mlm_loss": mlm_loss,
            "lab_value_loss": lab_value_loss,
            "targets": targets,
            "preds": preds,
        }

    def _do_forward(self, batch: PretrainBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        output = self.model(
            codes=batch["code"],
            lab_values=batch["lab_values"],
            timestamps=batch["time_to_end"],
            ages=batch["age_years"],
            attention_mask=batch.get("attention_mask"),
        )
        return output["mlm"], output["val"]

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), self.learning_rate)

        config: OptimizerLRScheduler = {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    get_cosine_decay_with_warmup_scheduler(
                        self.warmup_steps, self.lr_scheduler_steps
                    ),
                ),
                "interval": "step",
                "frequency": 1,
            },
        }

        return config

    def _return_loss(self, output):
        if self.code_strategy == "none":
            return output["lab_value_loss"]
        return output["mlm_loss"] + output["lab_value_loss"]

    def validation_step(self, batch, batch_idx):
        output = self._step(batch)
        self._log_step(output, "validation")
        if self.val_step % self.val_log_freq:
            self.val_targets.append(output["targets"])
            self.val_preds.append(output["preds"])
        self.val_step += 1

        return self._return_loss(output)

    def predict_step(self, batch, batch_idx):
        return self.model(batch)

    def _log_step(self, output: PreTrainStepOutput, prefix):
        total_loss = output["mlm_loss"] + output["lab_value_loss"]
        for loss, loss_label in zip(
            [
                output["mlm_loss"],
                output["lab_value_loss"],
                total_loss,
            ],
            ["mlm", "labvalue", "total"],
        ):
            self.log(
                f"{prefix}_loss/{loss_label}",
                loss,
                sync_dist=True,
                prog_bar=loss_label == "total",
            )

        acc = (output["targets"] == output["preds"]).sum().item() / len(
            output["targets"]
        )

        self.log(
            f"{prefix}_acc/acc",
            acc,
            sync_dist=True,
        )

    def on_validation_epoch_end(self) -> None:
        self._log_epoch("validation", self.val_targets, self.val_preds)
        self.val_targets.clear()
        self.val_preds.clear()

    def _log_epoch(
        self, prefix: str, targets_list: list[Tensor], preds_list: list[Tensor]
    ):
        if not self.class_mapping:
            return

        preds = torch.cat(preds_list)
        targets = torch.cat(targets_list)
        correct_collection = defaultdict(int)
        total_target_collection = defaultdict(int)
        total_predicted_collection = defaultdict(int)

        def resolve_chapter_name(cls):
            if not self.class_mapping:
                return None
            event = self.class_mapping[cls.item()]
            return event["chapter"] if event["chapter"] else event["code"]

        for target_class in targets.unique():
            class_mask = targets == target_class
            total = class_mask.sum().item()
            target_chapter_name = resolve_chapter_name(target_class)
            total_target_collection[target_chapter_name] += total
            pred_classes, counts = preds[class_mask].unique(return_counts=True)

            for pred_class, count in zip(pred_classes, counts):
                pred_chapter_name = resolve_chapter_name(pred_class)
                total_predicted_collection[pred_chapter_name] += count.item()
                if pred_chapter_name == target_chapter_name:
                    correct_collection[target_chapter_name] += count.item()

        for name in correct_collection.keys():
            acc = correct_collection[name] / total_target_collection[name]
            self.log(
                f"{prefix}_chapter_acc/accuracy_{name}",
                acc,
                on_epoch=True,
                sync_dist=True,
            )

        for name, val in total_target_collection.items():
            self.log(
                f"{prefix}_chapter_ntarget/ntarget_{name}",
                val,
                on_epoch=True,
                sync_dist=True,
            )

        for name, val in total_predicted_collection.items():
            self.log(
                f"{prefix}_chapter_npredict/npredict{name}",
                val,
                on_epoch=True,
                sync_dist=True,
            )

    def on_before_optimizer_step(self, optimizer):
        mlm_norms = grad_norm(self.model.mlm, norm_type=2)
        self.log_dict(mlm_norms)
        encoder_norms = grad_norm(self.model.registry_model.encoder, norm_type=2)
        self.log_dict(encoder_norms)
        embedder_norms = grad_norm(self.model.registry_model.encoder, norm_type=2)
        self.log_dict(embedder_norms)


def cosine_contrastive_loss(embedding_a, embedding_b, labels, margin=0.5):
    a_norm = F.normalize(embedding_a, dim=1)
    b_norm = F.normalize(embedding_b, dim=1)

    cosine_sim = F.cosine_similarity(a_norm, b_norm, dim=1)
    cosine_dist = (
        1 - cosine_sim
    )  # moves the distance from range: [-1, 1] to range: [0, 2]

    positive_loss = labels * cosine_dist**2
    negative_loss = (1 - labels) * F.relu(margin - cosine_dist) ** 2

    return torch.mean(positive_loss + negative_loss)


def masked_mse_loss(pred, target):
    pred = pred.squeeze()
    mask = torch.isnan(target)  # Set diff for nan to 0
    target[mask] = pred[mask].to(dtype=target.dtype)
    diff = pred - target
    return torch.mean(diff**2)


def get_cosine_decay_with_warmup_scheduler(
    warmup_steps: int, total_steps: int, lr_scale=0.25
) -> Callable[[int], float]:
    def scheduler(step: int) -> float:
        if step < warmup_steps:
            return step / warmup_steps

        progress = min((step - warmup_steps) / (total_steps - warmup_steps), 1.0)
        cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
        return lr_scale + (1 - lr_scale) * cosine_decay

    return scheduler
