import os
import sys
from argparse import ArgumentParser
from pathlib import Path

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.data.pretrain_dataset import PatientHistoryPretrainDataset
from diabml.utils.data import load_pretrain_data
from diabml.utils.tokenizer import TokenizerConfig, train_tokenizer
from diabml.utils.typing import SplitGroup


def parse_args():
    parser = ArgumentParser()

    parser.add_argument(
        "--output",
        help="Directory to store the output tokenizer and data",
        required=True,
    )
    parser.add_argument(
        "--metadata-parquet",
        help="Parquet file describing the patient cohort. i.e. birthdates and split group.",
        required=True,
    )
    parser.add_argument(
        "--diagnosis-parquet",
        help="Parquet files to use for pretraining using diagnoses. Will not use this data type if unspecified",
        default=None,
    )
    parser.add_argument(
        "--prescription-parquet",
        help="Parquet files to use for pretraining using prescriptions. Will not use this data type if unspecified",
        default=None,
    )
    parser.add_argument(
        "--lab-parquet",
        help="Parquet files to use for pretraining using laboratory values. Will not use this data type if unspecified",
        default=None,
    )
    parser.add_argument(
        "--diagnosis-min-events",
        type=int,
        help="Minimum Number of events for each diagnosis token",
        default=10000,
    )
    parser.add_argument(
        "--prescription-min-events",
        type=int,
        help="Minimum Number of events for each prescription token",
        default=10000,
    )
    parser.add_argument(
        "--lab-min-events",
        type=int,
        help="Minimum Number of events for each lab token",
        default=10000,
    )
    parser.add_argument(
        "--diagnosis-token-level",
        type=int,
        help="Which level of token should be used for diagnosis",
        default=3,
    )
    parser.add_argument(
        "--prescription-token-level",
        type=int,
        help="Which level of token should be used for prescription",
        default=4,
    )

    parser.add_argument(
        "--minimum-events",
        type=int,
        help="Minimum Number of events required in a trajectory",
        default=15,
    )
    parser.add_argument(
        "--months-stride",
        type=int,
        help="Minimum Number of months between trajectories",
        default=12,
    )
    parser.add_argument("--combine-lab-token", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    tokenizer_config = TokenizerConfig(
        diagnosis_min_events=args.diagnosis_min_events,
        diagnosis_token_level=args.diagnosis_token_level,
        prescription_min_events=args.prescription_min_events,
        prescription_token_level=args.prescription_token_level,
        lab_min_events=args.lab_min_events,
        combine_lab_token=args.combine_lab_token,
    )
    print("Training Tokenizer")
    tokenizer = train_tokenizer(
        diagnosis_parquet=args.diagnosis_parquet,
        prescription_parquet=args.prescription_parquet,
        lab_parquet=args.lab_parquet,
        tokenizer_config=tokenizer_config,
    )

    print("Load Training Data")
    train_data = load_pretrain_data(
        args.metadata_parquet,
        tokenizer=tokenizer,
        split=SplitGroup.TRAIN,
        diagnosis_path=args.diagnosis_parquet,
        prescription_path=args.prescription_parquet,
        lab_path=args.lab_parquet,
    )
    print("Process Training Data")
    PatientHistoryPretrainDataset.polars_to_cache(
        data=train_data,
        dir=os.path.join(args.output, "train"),
        minimum_events=args.minimum_events,
        months_stride=args.months_stride,
    )
    print("Load Validation Data")
    val_data = load_pretrain_data(
        args.metadata_parquet,
        tokenizer=tokenizer,
        split=SplitGroup.VALIDATION,
        diagnosis_path=args.diagnosis_parquet,
        prescription_path=args.prescription_parquet,
        lab_path=args.lab_parquet,
    )
    print("Process Validation Data")
    PatientHistoryPretrainDataset.polars_to_cache(
        data=val_data,
        dir=os.path.join(args.output, "validation"),
        minimum_events=args.minimum_events,
        months_stride=args.months_stride,
    )
    print("Saving Tokenizer")
    tokenizer.save_pretrained(os.path.join(args.output, "tokenizer"))


if __name__ == "__main__":
    main()
