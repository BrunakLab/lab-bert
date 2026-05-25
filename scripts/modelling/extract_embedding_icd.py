import logging
import os
import os.path as p
import sys
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import lightning as L
import torch

sys.path.append(Path(__file__).parents[2].as_posix())
from extract_embedding import process_extract_predictions

from diabml.data.dataloader import get_finetune_dataloader, get_pretrain_dataloader
from diabml.data.finetune_dataset import PatientSingleTrajectoryDataset
from diabml.data.pretrain_dataset import PatientHistoryPretrainDataset
from diabml.lightning.extract_module import LitForExtract
from diabml.models.registry_model import EhrModelForExtract
from diabml.utils.logging import setup_logging
from diabml.utils.tokenizer import PAD_TOKEN, Tokenizer

logger = logging.Logger(__name__)

torch.set_float32_matmul_precision("medium")


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Model should only run via cuda")

    if not os.path.exists(args.pretrained_dir):
        raise RuntimeError("Needs to point to an already pretrained directory")

    setup_logging(args.pretrained_dir, filename="extract.log")
    logging.info(
        f"Starting extraction of data at {args.pretrained_dir} from {args.dataset_dir}"
    )

    tokenizer = Tokenizer.from_pretrained(
        (Path(args.pretrained_dir).parent.parent / "tokenizer").as_posix()
    )
    padding_idx = tokenizer.get(PAD_TOKEN)["token_index"]

    if args.pretrain_data:
        dataset = PatientHistoryPretrainDataset.from_cache(
            dir=p.join(args.dataset_dir, "validation"),
            trajectory_length=args.trajectory_length,
            tokenizer=tokenizer,
            token_mask_probability=0,
            data_fraction=0.1,
        )
        dataloader = get_pretrain_dataloader(
            dataset,
            padding_value=padding_idx,
            trajectory_length=args.trajectory_length,
            batch_size=args.batch_size,
            num_workers=0,
        )

    else:
        dataset = PatientSingleTrajectoryDataset.from_cache(
            dir=p.join(args.dataset_dir, "test"),
            trajectory_length=args.trajectory_length,
        )
        dataloader = get_finetune_dataloader(
            dataset,
            padding_value=padding_idx,
            trajectory_length=args.trajectory_length,
            batch_size=args.batch_size,
            num_workers=0,
        )

    trainer = L.Trainer(
        profiler="simple",
        precision="bf16-mixed",
        accelerator="gpu",
        enable_progress_bar=True,
    )
    model = LitForExtract(model=EhrModelForExtract.from_pretrained(args.pretrained_dir))
    print(model)
    predictions = trainer.predict(
        model=model,
        dataloaders=[dataloader],
        return_predictions=True,
    )
    if predictions is not None:
        embeddings = process_extract_predictions(predictions)
        torch.save(embeddings, args.output)


def parse_args():
    args = ArgumentParser()
    args.add_argument(
        "--pretrained-dir",
        required=True,
        help="Path to a previous trained model to use for embedding extraction",
    )
    args.add_argument(
        "--output",
        required=True,
        help="Path to output dir to store embeddings",
    )
    args.add_argument(
        "--dataset-dir",
        required=True,
        help="Path to directory with a saved EhrDataset",
    )
    args.add_argument(
        "--trajectory-length",
        required=True,
        type=int,
        help="Number of events per trajectory",
    )
    args.add_argument(
        "--batch-size",
        type=int,
        help="Number of trajectories per batch (default 256)",
        default=256,
    )
    args.add_argument(
        "--pretrain-data",
        action="store_true",
        help="Use the pretrain dataset instead",
    )
    return args.parse_args()


if __name__ == "__main__":
    main()
