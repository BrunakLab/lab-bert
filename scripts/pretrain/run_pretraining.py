import logging
import os
import os.path as p
import sys
from functools import partial
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelSummary,
    TQDMProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger
from torch import nn

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.data.dataloader import get_pretrain_dataloader
from diabml.data.pretrain_dataset import (
    PatientHistoryPretrainDataset,
)
from diabml.lightning.pretrain_module import LitForPretrain
from diabml.models.registry_model import (
    EhrAttnLRPModelForPretrain,
    EhrConfig,
    EhrModelForPretrain,
)
from diabml.utils.callbacks import HuggingFaceSaveCallback
from diabml.utils.logging import setup_logging
from diabml.utils.parsing import parse_pretrain_args
from diabml.utils.tokenizer import PAD_TOKEN, Tokenizer

logger = logging.Logger(__name__)

torch.set_float32_matmul_precision("medium")


def main():
    config = parse_pretrain_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Model should only run via cuda")

    os.makedirs(config.path.experiment_dir, exist_ok=True)
    setup_logging(config.path.experiment_dir, filename="experiment.log")
    logging.info(f"Starting experiment at {config.path.experiment_dir}")

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        EarlyStopping(monitor="validation_loss/total", patience=config.train.patience),
        HuggingFaceSaveCallback(config.path.experiment_dir, epochs_between_saves=1),
        TQDMProgressBar(refresh_rate=1),
        ModelSummary(max_depth=2),
    ]
    loggers = [TensorBoardLogger(config.path.tensorboard_dir, config.experiment_name)]

    tokenizer = Tokenizer.from_pretrained(p.join(config.path.dataset_dir, "tokenizer"))

    tokenizer.save_pretrained(p.join(config.path.experiment_dir, "tokenizer"))

    train_dataset = PatientHistoryPretrainDataset.from_cache(
        dir=p.join(config.path.dataset_dir, "train"),
        tokenizer=tokenizer,
        trajectory_length=config.data.trajectory_length,
        token_mask_probability=config.data.token_mask_probability,
        token_random_probability=config.data.token_random_probability,
        token_unchanged_probability=config.data.token_random_probability,
    )
    val_dataset = PatientHistoryPretrainDataset.from_cache(
        dir=p.join(config.path.dataset_dir, "validation"),
        tokenizer=tokenizer,
        trajectory_length=config.data.trajectory_length,
        token_mask_probability=config.data.token_mask_probability,
        token_random_probability=config.data.token_random_probability,
        token_unchanged_probability=config.data.token_random_probability,
    )

    padding_idx = tokenizer.get(PAD_TOKEN)["token_index"]

    get_dataloader = partial(
        get_pretrain_dataloader,
        padding_value=padding_idx,
        trajectory_length=config.data.trajectory_length,
        batch_size=config.data.batch_size,
        num_workers=9,
        pin_memory=True,
        persistent_workers=True,
    )
    train_dataloader = get_dataloader(train_dataset, shuffle=True)
    val_dataloader = get_dataloader(val_dataset)

    model_cls = (
        EhrModelForPretrain if not config.model.attn_lrp else EhrAttnLRPModelForPretrain
    )

    if config.path.pretrained_dir:
        logger.info(f"Loading model from pretrained {config.path.pretrained_dir}")
        model = model_cls.from_pretrained(config.path.pretrained_dir)
    else:
        logger.info(f"Creating new model")

        model_config = EhrConfig.from_json_file(config.path.model_config)
        model_config.vocab_size = len(tokenizer)
        model_config.pad_token_id = padding_idx
        model_config.value_strategy = config.model.value_embedder
        model_config.code_strategy = config.model.code_embedder

        model = model_cls._from_config(
            model_config,
        )
        initialize_xavier(model)

    lit_module = LitForPretrain(
        model=model,
        learning_rate=config.train.learning_rate,
        class_mapping=tokenizer.to_indexdict(),
        warmup_steps=config.train.warmup_steps,
        value_strategy=config.model.value_embedder,
        code_strategy=config.model.code_embedder,
    )

    trainer = L.Trainer(
        logger=loggers,
        callbacks=callbacks,
        profiler="simple",
        precision="bf16-mixed",
        max_epochs=config.train.max_epochs,
        max_steps=config.train.max_steps,
        accelerator="gpu",
        gradient_clip_val=0.5,
        gradient_clip_algorithm="norm",
        enable_checkpointing=False,
    )

    logger.info("Starting training")

    trainer.fit(
        model=lit_module,  # pyright: ignore
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )


def initialize_xavier(model):
    """
    Initialize weights of the model using Xavier (Glorot) initialization.
    """
    for _, module in model.named_modules():
        if isinstance(
            module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.Embedding)
        ):
            nn.init.xavier_uniform_(module.weight)


if __name__ == "__main__":
    main()
