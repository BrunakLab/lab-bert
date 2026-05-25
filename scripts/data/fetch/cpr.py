import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from polars import col

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import CprCols

CPR_COLUMN_MAPPING = {
    "cpr_enc": CprCols.person_hash.value,
    "D_STATUS_HEN_START": CprCols.status_date.value,
    "C_STATUS": CprCols.status.value,
    "D_FODDATO": CprCols.birthdate.value,
    "C_KON": CprCols.sex.value,
}


def parse_args():
    parser = ArgumentParser("CPR fetcher")
    parser.add_argument("--cpr", required=True, action="store", help="Path to cpr file")
    parser.add_argument(
        "--output", required=True, action="store", help="Path to output cpr file"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    cpr = (
        pl.scan_csv(args.cpr, separator=";")
        .rename(CPR_COLUMN_MAPPING)
        .select(col(CPR_COLUMN_MAPPING.values()))
        .with_columns(col("^.*date$").str.to_date(strict=False))
    )
    print(
        "Number of patients before filtering:",
        cpr.select(CprCols.person_hash).count().collect(),
    )
    cpr.select(CprCols.person_hash).unique().with_row_index(CprCols.person_id).join(
        cpr.filter(
            pl.col("status").is_in([90, 1, 80]) & pl.col("birthdate").is_not_null()
        ),
        on=CprCols.person_hash,
    ).collect().write_parquet(args.output)


if __name__ == "__main__":
    main()
