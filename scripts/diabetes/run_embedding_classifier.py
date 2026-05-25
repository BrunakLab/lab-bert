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
from torch.utils.data import DataLoader

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.data.embedding_dataset import PatientEmbeddingDataset
from diabml.lightning.finetune_module import LitForFinetune
from diabml.models.registry_model import (
    DownstreamClassifier,
    DownstreamConfig,
    LinearDownstreamClassifier,
    RecurrentDownstreamClassifier,
)
from diabml.utils.callbacks import HuggingFaceSaveCallback
from diabml.utils.logging import setup_logging
from diabml.utils.parsing import parse_embedding_args
from diabml.utils.tokenizer import Tokenizer

logger = logging.Logger(__name__)

torch.set_float32_matmul_precision("medium")


def main():
    config = parse_embedding_args()
    os.makedirs(config.path.experiment_dir, exist_ok=True)
    setup_logging(config.path.experiment_dir, filename="experiment.log")
    logging.info(f"Starting experiment at {config.path.experiment_dir}")

    if config.data.genetics:
        genetics = pl.read_csv(config.data.genetics)
        genetics = genetics.select(
            "person_id", "HLA_Class_1", "HLA_Class_2", "Non_HLA"
        ).to_torch(dtype=pl.Float32)

        genetics_features = genetics.shape[1] - 1  # person id subtract
    else:
        genetics = None
        genetics_features = 0

    callbacks = [
        EarlyStopping(monitor="val/loss", patience=config.train.patience),
        HuggingFaceSaveCallback(
            config.path.experiment_dir, save_best_model=True, metric="val/loss"
        ),
    ]
    loggers = [TensorBoardLogger(config.path.tensorboard_dir, config.experiment_name)]

    train_dataset = PatientEmbeddingDataset.from_cache(
        data_dir=p.join(config.path.dataset_dir, "train"),
        embedding_path=p.join(config.data.embeddings, "train_embeddings.pt"),
        genetics=genetics,
        dataset_frac=config.data.train_data_frac,
        pooled=config.data.pooled,
    )

    val_dataset = PatientEmbeddingDataset.from_cache(
        data_dir=p.join(config.path.dataset_dir, "validation"),
        embedding_path=p.join(config.data.embeddings, "validation_embeddings.pt"),
        genetics=genetics,
        pooled=config.data.pooled,
    )
    test_dataset = PatientEmbeddingDataset.from_cache(
        data_dir=p.join(config.path.dataset_dir, "test"),
        embedding_path=p.join(config.data.embeddings, "test_embeddings.pt"),
        genetics=genetics,
        pooled=config.data.pooled,
    )

    get_dataloader = partial(
        DataLoader, batch_size=config.data.batch_size, num_workers=0
    )

    train_dataloader = get_dataloader(train_dataset, shuffle=True)
    val_dataloader = get_dataloader(val_dataset, shuffle=False)
    test_dataloader = get_dataloader(test_dataset, shuffle=False)

    cls = resolve_model(config.data.pooled)
    if config.path.pretrained_dir:
        model = cls.from_pretrained(
            config.path.pretrained_dir, genetic_features=genetics_features
        )
    else:
        vocab_size = len(
            Tokenizer.from_pretrained(p.join(config.path.dataset_dir, "tokenizer"))
        )
        model_config = DownstreamConfig(
            embedding_dim=train_dataset.embedding_dim(),
            vocab_size=vocab_size,
            use_embeddings=config.data.use_embeddings,
            code_usage=config.data.code_usage,
            genetic_features=genetics_features,
            dropout=0.3,
        )
        model = cls(model_config)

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
        max_steps=50000,
        accelerator="gpu",
        devices=1,
        enable_progress_bar=True,
        enable_checkpointing=False,
    )

    if config.train.no_train:
        best_model = lit_module

    else:
        trainer.fit(
            model=lit_module,
            train_dataloaders=train_dataloader,
            val_dataloaders=val_dataloader,
        )

        best_model = LitForFinetune(
            model=model.from_pretrained(
                p.join(
                    config.path.experiment_dir,
                    "checkpoints",
                    config.path.checkpoint_dir,
                ),
                genetic_features=genetics_features,
            )
        )
    predictions = trainer.predict(
        model=best_model,
        dataloaders=[train_dataloader, val_dataloader, test_dataloader],
        return_predictions=True,
    )
    if predictions is not None:
        train_predictions = flatten_predictions(predictions[0])
        train_predictions.write_parquet(
            p.join(config.path.experiment_dir, "train_predictions.parquet")
        )

        val_predictions = flatten_predictions(predictions[1])
        val_predictions.write_parquet(
            p.join(config.path.experiment_dir, "validation_predictions.parquet")
        )
        test_predictions = flatten_predictions(predictions[2])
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


def resolve_model(pooled: bool) -> type[DownstreamClassifier]:
    if pooled:
        return LinearDownstreamClassifier
    return RecurrentDownstreamClassifier


if __name__ == "__main__":
    main()
