import logging
import math
import os.path as p
import shutil

import lightning as L
from lightning.pytorch.callbacks import Callback
from transformers import PreTrainedModel

from diabml.models.registry_model import DownstreamClassifier


class ConsoleLogCallback(Callback):
    def __init__(self) -> None:
        self.logger = logging.getLogger("ConsoleLog")
        super().__init__()

    def on_train_start(self, trainer: "L.Trainer", pl_module: "L.LightningModule"):
        self.logger.info("Starting Training")

    def on_train_end(self, trainer: "L.Trainer", pl_module: "L.LightningModule"):
        self.logger.info("Training is ending")

    def on_train_epoch_start(
        self, trainer: "L.Trainer", pl_module: "L.LightningModule"
    ) -> None:
        self.logger.info(f"Training epoch {trainer.current_epoch + 1} Started")

    def on_train_epoch_end(
        self, trainer: "L.Trainer", pl_module: "L.LightningModule"
    ) -> None:
        self.logger.info(f"Finishing Training epoch {trainer.current_epoch + 1}")

    def on_validation_epoch_start(
        self, trainer: "L.Trainer", pl_module: "L.LightningModule"
    ) -> None:
        self.logger.info(f"Validation epoch {trainer.current_epoch + 1} Started")

    def on_validation_epoch_end(
        self, trainer: "L.Trainer", pl_module: "L.LightningModule"
    ) -> None:
        self.logger.info(f"Finishing Validation epoch {trainer.current_epoch + 1}")


class HuggingFaceSaveCallback(Callback):
    def __init__(
        self,
        experiment_dir: str,
        checkpoint_subdir: str = "checkpoints",
        steps_between_saves: int | None = None,
        epochs_between_saves: int | None = None,
        save_best_model: bool = False,
        save_post_training: bool = True,
        metric: str | None = None,
        mode: str = "min",
    ) -> None:
        super().__init__()
        self.steps_between_saves = steps_between_saves
        self.epochs_between_saves = epochs_between_saves
        self.experiment_dir = experiment_dir
        self.checkpoint_dir = p.join(experiment_dir, checkpoint_subdir)
        self.save_post_training = save_post_training
        self.save_best_model = save_best_model

        if mode not in ["max", "min"]:
            raise RuntimeError("mode must be max or min")
        self.mode = mode
        self.metric = metric
        self._current_best = math.inf if self.mode == "min" else -math.inf

    def on_train_batch_end(
        self,
        trainer: "L.Trainer",
        pl_module: "L.LightningModule",
        outputs,
        batch,
        batch_idx: int,
    ) -> None:
        if trainer.global_step == 0:
            return

        if (
            self.steps_between_saves is not None
            and trainer.global_step % self.steps_between_saves == 0
        ):
            dir = p.join(self.checkpoint_dir, f"step{trainer.global_step}")

            # NOTE: if accummulation is enabled this avoids saving multiple times
            if p.exists(dir):
                return
            self._check_and_save(dir, pl_module)

    def on_train_epoch_end(
        self, trainer: "L.Trainer", pl_module: "L.LightningModule"
    ) -> None:
        if (
            self.epochs_between_saves is not None
            and trainer.current_epoch % self.epochs_between_saves == 0
        ):
            dir = p.join(self.checkpoint_dir, f"epoch{trainer.current_epoch}")
            self._check_and_save(dir, pl_module)

        if self.save_best_model and self.metric:
            save_next = False
            performance = trainer.logged_metrics[self.metric].item()
            if self.mode == "max":
                save_next = self._current_best < performance
            elif self.mode == "min":
                save_next = self._current_best > performance

            if save_next:
                self._current_best = performance
                dir = p.join(self.checkpoint_dir, f"best")
                shutil.rmtree(dir, ignore_errors=True)
                self._check_and_save(dir, pl_module)

    def on_train_end(
        self, trainer: "L.Trainer", pl_module: "L.LightningModule"
    ) -> None:
        if self.save_post_training:
            dir = p.join(self.checkpoint_dir, "final")
            self._check_and_save(dir, pl_module=pl_module)

    def _check_and_save(self, dir: str, pl_module: "L.LightningModule"):
        if hasattr(pl_module, "model"):
            if isinstance(pl_module.model, PreTrainedModel | DownstreamClassifier):
                pl_module.model.save_pretrained(dir)
