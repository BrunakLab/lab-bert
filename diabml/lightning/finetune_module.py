import lightning as L
import torch
import torch.nn.functional as F
import torchmetrics
from lightning.pytorch.utilities.types import OptimizerLRScheduler

from diabml.lightning.pretrain_module import get_cosine_decay_with_warmup_scheduler
from diabml.models.registry_model import (
    DownstreamClassifier,
    EhrAttnLRPModelForClassification,
    EhrModelForClassification,
)
from diabml.utils.typing import TrajectoryBatch


class LitForFinetune(L.LightningModule):
    def __init__(
        self,
        model: EhrModelForClassification | torch.nn.Module,
        learning_rate: float = 1e-5,
        warmup_steps: int = 5000,
    ) -> None:
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self.step = 0
        self.train_targets = []
        self.train_probs = []
        self.val_targets = []
        self.val_probs = []

    def training_step(self, batch: TrajectoryBatch, batch_idx: int):
        output = self._step_with_loss(batch)
        self.log("train/loss", output["loss"])
        self.train_probs.append(F.sigmoid(output["logits"]).detach().cpu())
        self.train_targets.append(batch["labels"].detach().cpu())

        return output["loss"]

    def validation_step(self, batch: TrajectoryBatch, batch_idx: int):
        output = self._step_with_loss(batch)
        self.log("val/loss", output["loss"])
        self.val_probs.append(
            F.sigmoid(output["logits"]).detach().to(dtype=torch.float).cpu()
        )
        self.val_targets.append(batch["labels"].detach().cpu())

        return output["loss"]

    def _step_with_loss(self, batch):
        logits = self._model_step(batch)
        loss = F.binary_cross_entropy_with_logits(
            logits, batch["labels"].to(dtype=torch.float)
        )
        return {"logits": logits, "loss": loss}

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), self.learning_rate)

        config: OptimizerLRScheduler = {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": torch.optim.lr_scheduler.LambdaLR(
                    optimizer,
                    get_cosine_decay_with_warmup_scheduler(self.warmup_steps, 50000, 0),
                ),
                "interval": "step",
                "frequency": 1,
            },
        }

        return config

    def _model_step(self, batch):
        if isinstance(
            self.model, EhrModelForClassification | EhrAttnLRPModelForClassification
        ):
            logits = self.model(
                codes=batch["code"],
                lab_values=batch["lab_values"],
                timestamps=batch["time_to_end"],
                ages=batch["age_years"],
                attention_mask=batch.get("attention_mask"),
            ).squeeze()
        elif isinstance(self.model, DownstreamClassifier):
            logits = self.model(
                trained_embedding=batch["embedding"], codes=batch["code"]
            ).squeeze()
        else:
            raise RuntimeError()
        return logits

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        logits = self._model_step(batch)
        return {
            "pid": torch.tensor(batch["pid"]),
            "target": batch["labels"].detach().cpu(),
            "probs": F.sigmoid(logits).detach().cpu(),
        }

    def log_epoch_metrics(
        self,
        group: str,
        batch_targets: list[torch.Tensor],
        batch_probs: list[torch.Tensor],
    ):
        targets = torch.cat(batch_targets)
        probs = torch.cat(batch_probs)

        for metric, func in zip(
            ["acc", "recall", "precision", "f1", "mcc", "auroc", "recall_0.1precision"],
            [
                torchmetrics.Accuracy(task="binary"),
                torchmetrics.Recall(task="binary"),
                torchmetrics.Precision(task="binary"),
                torchmetrics.F1Score(task="binary"),
                torchmetrics.MatthewsCorrCoef(task="binary"),
                torchmetrics.AUROC(task="binary"),
                lambda y_hat, y: torchmetrics.RecallAtFixedPrecision(
                    task="binary", min_precision=0.1
                )(y_hat, y)[0],
            ],
        ):
            self.log(
                f"{group}/{metric}", func(probs, targets), prog_bar=metric == "auroc"
            )

    def on_validation_epoch_end(self):
        self.log_epoch_metrics("val", self.val_targets, self.val_probs)
        self.val_probs.clear()
        self.val_targets.clear()

    def on_train_epoch_end(self):
        self.log_epoch_metrics("train", self.train_targets, self.train_probs)
        self.train_probs.clear()
        self.train_targets.clear()
