import logging
import os
import os.path as p
import sys
from functools import partial
from pathlib import Path

import lightning as L
import polars as pl
import torch
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from torch import nn

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.data.dataloader import get_finetune_dataloader
from diabml.data.finetune_dataset import (
    PatientSingleTrajectoryDataset,
)
from diabml.lightning.finetune_module import LitForFinetune
from diabml.models.registry_model import (
    EhrAttnLRPModelForClassification,
    EhrConfig,
    EhrModelForClassification,
)
from diabml.utils.callbacks import HuggingFaceSaveCallback
from diabml.utils.logging import setup_logging
from diabml.utils.parsing import parse_finetune_args
from diabml.utils.tokenizer import PAD_TOKEN, Tokenizer

logger = logging.Logger(__name__)

torch.set_float32_matmul_precision("medium")


def main():
    config = parse_finetune_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Model should only run via cuda")

    os.makedirs(config.path.experiment_dir, exist_ok=True)
    setup_logging(config.path.experiment_dir, filename="experiment.log")
    logging.info(f"Starting experiment at {config.path.experiment_dir}")

    callbacks = [
        EarlyStopping(monitor="val/loss", patience=config.train.patience),
        HuggingFaceSaveCallback(
            config.path.experiment_dir, save_best_model=True, metric="val/loss"
        ),
    ]
    loggers = [TensorBoardLogger(config.path.tensorboard_dir, config.experiment_name)]

    tokenizer = Tokenizer.from_pretrained(p.join(config.path.dataset_dir, "tokenizer"))

    tokenizer.save_pretrained(p.join(config.path.experiment_dir, "tokenizer"))

    train_dataset = PatientSingleTrajectoryDataset.from_cache(
        dir=p.join(config.path.dataset_dir, "train"),
        trajectory_length=config.data.trajectory_length,
        dataset_frac=config.data.train_data_frac,
    )

    val_dataset = PatientSingleTrajectoryDataset.from_cache(
        dir=p.join(config.path.dataset_dir, "validation"),
        trajectory_length=config.data.trajectory_length,
    )
    test_dataset = PatientSingleTrajectoryDataset.from_cache(
        dir=p.join(config.path.dataset_dir, "test"),
        trajectory_length=config.data.trajectory_length,
    )

    padding_idx = tokenizer.get(PAD_TOKEN)["token_index"]
    get_dataloader = partial(
        get_finetune_dataloader,
        padding_value=padding_idx,
        trajectory_length=config.data.trajectory_length,
        batch_size=config.data.batch_size,
        num_workers=0,
    )

    train_dataloader = get_dataloader(train_dataset, shuffle=True)
    val_dataloader = get_dataloader(val_dataset, shuffle=False)
    test_dataloader = get_dataloader(test_dataset, shuffle=False)

    model_cls = (
        EhrModelForClassification
        if not config.model.attn_lrp
        else EhrAttnLRPModelForClassification
    )

    if config.path.pretrained_dir:
        logger.info(f"Loading model from pretrained {config.path.pretrained_dir}")
        model = model_cls.from_pretrained(config.path.pretrained_dir)
    elif config.path.model_config:
        logger.info(f"Creating new model")

        model_config = EhrConfig.from_json_file(config.path.model_config)
        model_config.vocab_size = len(tokenizer)
        model_config.pad_token_id = padding_idx
        model_config.value_strategy = config.model.value_embedder
        model_config.code_strategy = config.model.code_embedder
        model = model_cls(model_config)
    else:
        raise RuntimeError

    init_classifier_weights(model)
    lit_module = LitForFinetune(
        model=model,
        learning_rate=config.train.learning_rate,
        warmup_steps=config.train.warmup_steps,
    )

    trainer = L.Trainer(
        logger=loggers,
        callbacks=callbacks,
        profiler="simple",
        precision="bf16-mixed",
        max_time={"hours": 20},
        accelerator="gpu",
        enable_progress_bar=True,
        enable_checkpointing=False,
    )

    trainer.fit(
        model=lit_module,
        train_dataloaders=train_dataloader,
        val_dataloaders=val_dataloader,
    )

    best_model = LitForFinetune(
        model=model_cls.from_pretrained(
            p.join(config.path.experiment_dir, "checkpoints", "best")
        )
    )
    predictions = trainer.predict(
        model=best_model,
        dataloaders=[val_dataloader, test_dataloader],
        return_predictions=True,
    )
    if predictions is not None:
        val_predictions = flatten_predictions(predictions[0])
        val_predictions.write_parquet(
            p.join(config.path.experiment_dir, "validation_predictions.parquet")
        )
        test_predictions = flatten_predictions(predictions[1])
        test_predictions.write_parquet(
            p.join(config.path.experiment_dir, "test_predictions.parquet")
        )


def flatten_predictions(pred_list) -> pl.DataFrame:
    ids = torch.cat([p["pid"] for p in pred_list]).numpy()
    probs = (
        torch.cat([p["probs"].squeeze(-1) for p in pred_list]).to(torch.float32).numpy()
    )
    target = torch.cat([p["target"] for p in pred_list]).numpy()
    return pl.DataFrame({"pid": ids, "probs": probs, "target": target})


def init_classifier_weights(model):
    if isinstance(model, EhrModelForClassification | EhrAttnLRPModelForClassification):
        nn.init.xavier_uniform_(model.classifier.weight)
        if model.classifier.bias is not None:
            nn.init.zeros_(model.classifier.bias)
    else:
        raise NotImplementedError()


if __name__ == "__main__":
    main()
