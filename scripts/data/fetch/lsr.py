import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from polars import col

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import CprCols, LsrCols

EPIKUR_COLUMN_MAPPING = {
    "cpr_enc": CprCols.person_hash.value,
    "eksd": LsrCols.date.value,
    "vnr": LsrCols.item_code.value,
}

INFO_COLUMN_MAPPING = {
    "ATC": LsrCols.atc_code.value,
    "VNR": LsrCols.item_code.value,
}


def parse_args():
    parser = ArgumentParser("LSR fetcher")
    parser.add_argument(
        "--epikur", required=True, action="store", help="Path to epikur file"
    )
    parser.add_argument(
        "--information",
        required=True,
        action="store",
        help='Path to "laegemiddeloplysningen" file',
    )
    parser.add_argument("--cpr", help="Path to the CPR parquet file")
    parser.add_argument(
        "--output", required=True, action="store", help="Path to output diag adms file"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    epikur = (
        pl.scan_csv(args.epikur, separator=";")
        .rename(EPIKUR_COLUMN_MAPPING)
        .select(col(EPIKUR_COLUMN_MAPPING.values()))
        .with_columns(col(LsrCols.date).str.to_date())
    )
    information = (
        pl.scan_csv(args.information, separator=";", null_values=["."])
        .rename(INFO_COLUMN_MAPPING)
        .select(col(INFO_COLUMN_MAPPING.values()))
        .filter(
            col(LsrCols.atc_code).ne(" ")
            & col(LsrCols.atc_code)
            .str.len_chars()
            .eq(7)  # Full ATC code is 7 chars A10AB01
        )
    )
    atc_registry = epikur.join(other=information, on=LsrCols.item_code).drop(
        LsrCols.item_code
    )
    atc_registry.join(
        pl.scan_parquet(args.cpr).select(
            CprCols.person_hash, CprCols.person_id
        ),
        on=CprCols.person_hash,
    ).drop(CprCols.person_hash).sink_parquet(args.output)


if __name__ == "__main__":
    main()
