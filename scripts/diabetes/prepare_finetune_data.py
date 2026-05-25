import os.path as p
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.data.finetune_dataset import PatientSingleTrajectoryDataset
from diabml.utils.data import load_finetune_data
from diabml.utils.tokenizer import Tokenizer
from diabml.utils.typing import SplitGroup


def parse_args():
    parser = ArgumentParser()

    parser.add_argument(
        "--output",
        help="Directory to store the output tokenizer and data",
        required=True,
    )
    parser.add_argument(
        "--tokenizer-dir",
        help="Path to a tokenizer to tokenize the dataset. Should have been trained on all specifed datatypes",
        required=True,
    )
    parser.add_argument(
        "--metadata-parquet",
        help="Parquet file describing the patient cohort. i.e. birthdates and split group.",
        required=True,
    )
    parser.add_argument(
        "--diagnosis-parquet",
        help="Parquet files to use for finetuning using diagnoses. Will not use this data type if unspecified",
        default=None,
    )
    parser.add_argument(
        "--prescription-parquet",
        help="Parquet files to use for finetuning using prescriptions. Will not use this data type if unspecified",
        default=None,
    )
    parser.add_argument(
        "--lab-parquet",
        help="Parquet files to use for finetuning using laboratory values. Will not use this data type if unspecified",
        default=None,
    )
    parser.add_argument(
        "--extend-trajectory",
        type=int,
        help="Number of days to extend the allowed events after diagnosis date (default remove 14 days prior)",
        default=-14,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer = Tokenizer.from_pretrained(args.tokenizer_dir)
    for split in SplitGroup:
        dir = p.join(args.output, split)
        output = load_finetune_data(
            metadata_path=args.metadata_parquet,
            tokenizer=tokenizer,
            split=split,
            diagnosis_path=args.diagnosis_parquet,
            prescription_path=args.prescription_parquet,
            lab_path=args.lab_parquet,
            extend_trajectory=args.extend_trajectory,
        )
        if output:
            data, labels = output
        else:
            print(split, "dataset not created")
            continue
        PatientSingleTrajectoryDataset.from_polars_to_cache(
            data=data, labels=labels, dir=dir
        )
        tokenizer.save_pretrained(p.join(args.output, "tokenizer"))


if __name__ == "__main__":
    main()
