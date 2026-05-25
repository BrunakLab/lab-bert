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
from diabml.data.dataloader import get_finetune_dataloader
from diabml.data.finetune_dataset import (
    PatientSingleTrajectoryDataset,
)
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
    os.makedirs(args.output_dir, exist_ok=True)

    setup_logging(args.pretrained_dir, filename="extract.log")
    logging.info(
        f"Starting extraction of data at {args.pretrained_dir} from {args.dataset_dir}"
    )

    tokenizer = Tokenizer.from_pretrained(
        (Path(args.pretrained_dir).parent.parent / "tokenizer").as_posix()
    )

    train_dataset = PatientSingleTrajectoryDataset.from_cache(
        dir=p.join(args.dataset_dir, "train"),
        trajectory_length=args.trajectory_length,
    )

    val_dataset = PatientSingleTrajectoryDataset.from_cache(
        dir=p.join(args.dataset_dir, "validation"),
        trajectory_length=args.trajectory_length,
    )
    test_dataset = PatientSingleTrajectoryDataset.from_cache(
        dir=p.join(args.dataset_dir, "test"),
        trajectory_length=args.trajectory_length,
    )

    padding_idx = tokenizer.get(PAD_TOKEN)["token_index"]
    get_dataloader = partial(
        get_finetune_dataloader,
        padding_value=padding_idx,
        trajectory_length=args.trajectory_length,
        batch_size=args.batch_size,
        num_workers=0,
    )

    train_dataloader = get_dataloader(train_dataset, shuffle=False)
    val_dataloader = get_dataloader(val_dataset, shuffle=False)
    test_dataloader = get_dataloader(test_dataset, shuffle=False)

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
        dataloaders=[train_dataloader, val_dataloader, test_dataloader],
        return_predictions=True,
    )
    if predictions is not None:
        for preds, split in zip(predictions, ["train", "validation", "test"]):
            embeddings = process_extract_predictions(preds)
            torch.save(
                embeddings,
                p.join(args.output_dir, f"{split}_embeddings.pt"),
            )


def process_extract_predictions(pred_list) -> dict[str, torch.Tensor]:
    ids = torch.cat([torch.as_tensor(pred[1]) for pred in pred_list])
    pooled = torch.cat([pred[0]["pooled"] for pred in pred_list])
    encoding = torch.cat([pred[0]["encoding"] for pred in pred_list])
    codes = torch.cat([pred[2] for pred in pred_list])
    lab_values = torch.cat([pred[3] for pred in pred_list])
    return {
        "id": ids,
        "pooled": pooled,
        "encoding": encoding,
        "codes": codes,
        "values": lab_values,
    }


def parse_args():
    args = ArgumentParser()
    args.add_argument(
        "--pretrained-dir",
        required=True,
        help="Path to a previous trained model to use for embedding extraction",
    )
    args.add_argument(
        "--output-dir",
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
    return args.parse_args()


if __name__ == "__main__":
    main()
