import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from polars import col

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import CprCols, LprCols

DIAG_COLUMN_MAPPING = {
    "v_recnum": LprCols.contact.value,
    "c_diag": LprCols.diag_code.value,
    "c_diagtype": LprCols.diag_type.value,
}

ADM_COLUMN_MAPPING = {
    "cpr_enc": CprCols.person_hash.value,
    "k_recnum": LprCols.contact.value,
    "d_inddto": LprCols.contact_start_date.value,
    "d_uddto": LprCols.contact_end_date.value,
}


def parse_args():
    parser = ArgumentParser("Diag Adm fetcher")
    parser.add_argument(
        "--diag", required=True, action="store", help="Path to diag file"
    )
    parser.add_argument("--adm", required=True, action="store", help="Path to adm file")
    parser.add_argument("--cpr", help="Path to the CPR parquet file")
    parser.add_argument(
        "--output", required=True, action="store", help="Path to output diag adms file"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    diag = (
        pl.scan_csv(args.diag, separator="\t")
        .rename(DIAG_COLUMN_MAPPING)
        .select(col(DIAG_COLUMN_MAPPING.values()))
    )
    adm = (
        pl.scan_csv(args.adm, separator="\t")
        .rename(ADM_COLUMN_MAPPING)
        .select(col(ADM_COLUMN_MAPPING.values()))
        .with_columns(col("^.*_date$").str.to_date(strict=False))
    )
    diag.join(other=adm, on=LprCols.contact).join(
        pl.scan_parquet(args.cpr).select(CprCols.person_hash, CprCols.person_id),
        on=CprCols.person_hash,
    ).drop(CprCols.person_hash).collect().write_parquet(args.output)


if __name__ == "__main__":
    main()
