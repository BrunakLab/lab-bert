import logging
import os
import os.path as p
import sys
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import polars as pl
import torch

sys.path.append(Path(__file__).parents[2].as_posix())

from diabml.data.dataloader import get_finetune_dataloader
from diabml.data.finetune_dataset import (
    PatientSingleTrajectoryDataset,
)
from diabml.models.registry_model import (
    EhrAttnLRPModelForClassification,
    EhrModelForClassification,
)
from diabml.utils.attribute import attribute_integrated_gradients, attribute_lrp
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

    os.makedirs(Path(args.output).parent, exist_ok=True)

    setup_logging(args.pretrained_dir, filename="extract.log")
    logging.info(
        f"Starting generation of attribution of {args.pretrained_dir} from {args.dataset_dir}"
    )

    tokenizer = Tokenizer.from_pretrained(
        (Path(args.pretrained_dir).parent.parent / "tokenizer").as_posix()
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

    test_dataloader = get_dataloader(test_dataset, shuffle=False)
    if args.ig:
        model = EhrModelForClassification.from_pretrained(args.pretrained_dir)
        attributions = attribute_integrated_gradients(
            dataloader=test_dataloader, model=model
        )

    else:
        model = EhrAttnLRPModelForClassification.from_pretrained(args.pretrained_dir)
        attributions = attribute_lrp(
            dataloader=test_dataloader,
            model=model,
        )

    pl.from_dict(
        {
            "pid": attributions.ids,
            "code_index": attributions.codes,
            "values": attributions.values,
            "attribution": attributions.relevances,
        }
    ).write_parquet(args.output)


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
        help="Path to output file to store attributions",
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
        "--ig",
        action="store_true",
        help="Use Integrated Gradients instead of AttnLRP",
    )
    return args.parse_args()


if __name__ == "__main__":
    main()
