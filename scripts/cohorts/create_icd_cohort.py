import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils.typing import (
    CprCols,
    FinetuneMetadataCols,
    LprCols,
    MetadataCols,
    SplitGroup,
)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "icd_codes",
        help="Path to a txt with one ICD code per line. Patients will be sampled by their date of first occurence.",
    )
    parser.add_argument("--diag-adms", required=True)
    parser.add_argument("--pretrain-metadata", required=True)
    parser.add_argument("--cpr", required=True)
    parser.add_argument(
        "-n", type=int, default=500, help="Number of patients to sample"
    )
    parser.add_argument(
        "--age",
        type=int,
        help="Minimum age for inclusion",
        default=18,
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        help="Outputfile for the resulting metadata file",
        required=True,
    )
    parser.add_argument(
        "--seed", type=int, help="Random seed for choosing patients", default=42
    )
    parser.add_argument(
        "--exclude-icd", action="store_true", help="Exclude codes instead of include"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    icd_codes = open(args.icd_codes, "r").read().strip().splitlines()
    pretrain_validation_pids = (
        pl.read_parquet(args.pretrain_metadata)
        .filter(pl.col(MetadataCols.split_group).eq(SplitGroup.VALIDATION))
        .get_column(MetadataCols.person_id)
    )

    if not args.exclude_icd:
        first_diagnosis = (
            pl.scan_parquet(args.diag_adms)
            .with_columns(pl.col(LprCols.diag_code).str.slice(0, 4))
            .filter(pl.col(LprCols.diag_code).is_in(icd_codes))
            .group_by(LprCols.person_id)
            .agg(pl.col(LprCols.contact_start_date).min())
            .filter(
                pl.col(LprCols.person_id).is_in(pretrain_validation_pids)
                & pl.col(LprCols.contact_start_date).dt.year().ge(2014)
            )
            .collect()
        )
    else:
        diag_adms = pl.scan_parquet(args.diag_adms)
        exclude_pids = (
            diag_adms.filter(pl.col(LprCols.diag_code).is_in(icd_codes))
            .select(pl.col(LprCols.person_id).unique())
            .collect()
            .get_column(LprCols.person_id)
        )
        # Select random date for controls

        first_diagnosis = (
            diag_adms.filter(pl.col(LprCols.person_id).is_in(exclude_pids).not_())
            .collect()
            .filter(pl.col(LprCols.contact_start_date).dt.year().ge(2014))
            .sample(fraction=1, shuffle=True)
            .group_by(LprCols.person_id)
            .head(n=1)
            .select(LprCols.person_id, LprCols.contact_start_date)
        )

    metadata = (
        pl.read_parquet(args.cpr)
        .join(first_diagnosis, on=CprCols.person_id)
        .select(
            FinetuneMetadataCols.person_id,
            pl.lit(1).alias(FinetuneMetadataCols.label),
            pl.lit(SplitGroup.TEST).alias(FinetuneMetadataCols.split_group),
            pl.col(LprCols.contact_start_date).alias(
                FinetuneMetadataCols.diagnosis_date
            ),
            pl.col(LprCols.contact_start_date)
            .sub(CprCols.birthdate)
            .dt.total_days()
            .alias(FinetuneMetadataCols.diagnosis_age_days),
        )
        .filter(
            pl.col(FinetuneMetadataCols.diagnosis_age_days).truediv(365) > args.age,
            pl.col(FinetuneMetadataCols.diagnosis_date).dt.year().ge(2014),
        )
    )
    metadata = metadata.sample(min(args.n, len(metadata)), seed=args.seed)

    metadata.write_parquet(args.output)


if __name__ == "__main__":
    main()
