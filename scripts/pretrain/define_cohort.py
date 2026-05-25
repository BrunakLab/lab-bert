import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils.typing import MetadataCols, SplitGroup


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("cpr", help="Path to CPR parquet")
    parser.add_argument("--output", required=True, help="Path to output parquet")
    parser.add_argument("--seed", type=int, help="Seed for reprodibility", default=42)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        help="Fraction of individuals for validation",
        default=0.05,
    )
    parser.add_argument(
        "--exclusion-file",
        help=f"Path to parquet file for exclusion of pids. Must have col {MetadataCols.person_id}",
    )
    return parser.parse_args()


def main():
    PROB_COL = "prob"
    args = parse_args()
    pl.set_random_seed(args.seed)
    metadata = pl.scan_parquet(args.cpr).select(MetadataCols.person_id)
    if args.exclusion_file:
        exclusion_pids = pl.read_parquet(args.exclusion_file).get_column(
            MetadataCols.person_id
        )
        metadata = metadata.filter(
            pl.col(MetadataCols.person_id).is_in(exclusion_pids).not_()
        )

    metadata.with_columns(
        pl.int_range(1000)
        .sample(pl.len(), with_replacement=True)
        .truediv(1000)
        .alias(PROB_COL)
    ).with_columns(
        pl.when(pl.col(PROB_COL).le(pl.lit(args.validation_fraction)))
        .then(pl.lit(SplitGroup.VALIDATION))
        .otherwise(pl.lit(SplitGroup.TRAIN))
        .alias(MetadataCols.split_group)
    ).drop(PROB_COL).collect().write_parquet(args.output)


if __name__ == "__main__":
    main()
