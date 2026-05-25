import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from polars import col

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import CprCols, OralCohortCols


def parse_args():
    parser = ArgumentParser()

    parser.add_argument(
        "--cpr",
        type=str,
        required=True,
        help="Path to CPR parquet file.",
    )
    parser.add_argument(
        "--genetic-cohort",
        type=str,
        required=True,
        help="Path to genetic mapping tsv file.",
    )
    parser.add_argument(
        "--genetic-exclusion",
        type=str,
        required=True,
        help="Path to genetic exclusion list.",
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output tsv path for mapping file into genetic data.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    genetic_cohort = pl.read_csv(args.genetic_cohort, separator="\t")
    genetic_exclusion = pl.read_csv(args.genetic_exclusion, separator=" ").get_column(
        "FID"
    )
    cpr = pl.read_parquet(args.cpr).select(CprCols.person_id, CprCols.person_hash)
    genetic_cohort = (
        genetic_cohort.filter(col("cpr_enc").is_in(genetic_exclusion).not_())
        .select(
            col("cpr_enc").alias(OralCohortCols.oral_person_id),
            col("bth_pid").alias(CprCols.person_hash),
        )
        .join(cpr, on=CprCols.person_hash)
        .drop(CprCols.person_hash)
    ).write_parquet(args.output)


if __name__ == "__main__":
    main()
