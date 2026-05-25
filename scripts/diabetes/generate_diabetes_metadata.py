import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).parents[2]))
from diabml.utils.typing import (
    DiaCols,
    FinetuneMetadataCols,
    SplitGroup,
)

PROB_COL = "prob"


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("diabetes_parquet", help="Path to diabetes parquet")
    parser.add_argument(
        "--validation-fraction",
        type=float,
        help="Fraction of data to allocate for validation",
        default=0.1,
    )
    parser.add_argument(
        "--test-fraction",
        type=float,
        help="Fraction of data to allocate for validation",
        default=0.2,
    )
    parser.add_argument(
        "--prospective-test-year",
        type=int,
        help="Year to set as prospective validation start",
        default=None,
    )
    parser.add_argument(
        "--age",
        type=int,
        help="Minimum age for inclusion",
        default=18,
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=str,
        help="Path to directory to use for output. generates metadata_cpeptide_golds.parquet, metadata_ehr_golds.parquet and pretrain_exclusion.parquet. Last file can be used to exclude val and test set from pretraining",
        required=True,
    )
    parser.add_argument(
        "--seed", type=int, help="Random seed for assigning split", default=42
    )
    return parser.parse_args()


def main():
    args = parse_args()
    DIR = Path(args.output_dir)

    diabetes_registry = pl.read_parquet(args.diabetes_parquet)

    metadata = (
        diabetes_registry.filter(
            pl.col(DiaCols.diabetes_age_days).ge(args.age * 365)
            & pl.col(DiaCols.diabetes_date)
            .dt.year()
            .lt(2023)  # To ensure enough follow up time
        )
        .sort(pl.col(DiaCols.person_id))
        .with_columns(
            pl.int_range(1000)
            .sample(pl.len(), with_replacement=True, seed=args.seed)
            .truediv(1000)
            .alias(PROB_COL)
        )
    )
    if not args.prospective_test_year:
        metadata = metadata.with_columns(
            pl.when(pl.col(PROB_COL).le(pl.lit(args.validation_fraction)))
            .then(pl.lit(SplitGroup.VALIDATION))
            .when(
                pl.col(PROB_COL).le(
                    pl.lit(args.validation_fraction + args.test_fraction)
                )
            )
            .then(pl.lit(SplitGroup.TEST))
            .otherwise(pl.lit(SplitGroup.TRAIN))
            .alias(FinetuneMetadataCols.split_group)
        )
    else:
        metadata = metadata.with_columns(
            pl.when(
                pl.col(DiaCols.diabetes_date).dt.year().ge(args.prospective_test_year)
            )
            .then(pl.lit(SplitGroup.TEST))
            .when(pl.col(PROB_COL).le(pl.lit(args.validation_fraction)))
            .then(pl.lit(SplitGroup.VALIDATION))
            .otherwise(pl.lit(SplitGroup.TRAIN))
            .alias(FinetuneMetadataCols.split_group)
        )

    metadata = metadata.drop(PROB_COL)

    metadata_lab_golds = metadata.filter(
        pl.col(DiaCols.diabetes_type_cpeptide).is_not_null()
    ).with_columns(
        pl.when(pl.col(DiaCols.diabetes_type_cpeptide).eq("T1D"))
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias(FinetuneMetadataCols.label)
    )

    metadata_ehr_golds = metadata.with_columns(
        pl.when(pl.col(DiaCols.diabetes_type_icd_v2_ins36m).str.slice(0, 3).eq("T1D"))
        .then(pl.lit(1))
        .otherwise(pl.lit(0))
        .alias(FinetuneMetadataCols.label)
    )
    print(DIR)

    for data, path in zip(
        [metadata_lab_golds, metadata_ehr_golds],
        [DIR / "metadata_cpeptide_golds.parquet", DIR / "metadata_ehr_golds.parquet"],
    ):
        data.select(
            pl.col(FinetuneMetadataCols.person_id),
            pl.col(DiaCols.diabetes_age_days).alias(
                FinetuneMetadataCols.diagnosis_age_days
            ),
            pl.col(DiaCols.diabetes_date).alias(FinetuneMetadataCols.diagnosis_date),
            pl.col(FinetuneMetadataCols.label),
            pl.col(FinetuneMetadataCols.split_group),
        ).write_parquet(path)

    metadata.filter(
        pl.col(FinetuneMetadataCols.split_group).ne(SplitGroup.TRAIN)
    ).select(pl.col(FinetuneMetadataCols.person_id)).write_parquet(
        DIR / "pretrain_exclusion.parquet"
    )


if __name__ == "__main__":
    main()
