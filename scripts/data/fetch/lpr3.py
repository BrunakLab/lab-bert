import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import CprCols, LprCols

DIAG_COLUMN_MAPPING = {
    "dw_ek_kontakt": LprCols.contact.value,
    "diagnosekode": LprCols.diag_code.value,
    "diagnosetype": LprCols.diag_type.value,
}
CONTACT_COLUMN_MAPPING = {
    "dw_ek_kontakt": LprCols.contact.value,
    "cpr_enc": CprCols.person_hash.value,
    "dato_start": LprCols.contact_start_date.value,
    "dato_slut": LprCols.contact_end_date.value,
}


def parse_args():
    parser = ArgumentParser("LPR 3 Diag Adm fetcher")
    parser.add_argument(
        "--diag",
        required=True,
        action="store",
        nargs="+",
        help="Path to diag parquet files",
    )
    parser.add_argument(
        "--contact",
        required=True,
        action="store",
        nargs="+",
        help="Path to diag parquet files",
    )
    parser.add_argument("--cpr", help="Path to the CPR parquet file")
    parser.add_argument(
        "--output", required=True, action="store", help="Path to diag parquet files"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    diag = (
        pl.scan_csv(args.diag, separator=";")
        .rename(DIAG_COLUMN_MAPPING)
        .filter(pl.col(LprCols.diag_type).is_in(["A", "B", "C"]))
        .select(*DIAG_COLUMN_MAPPING.values())
    )
    contact = (
        pl.scan_csv(args.contact, separator=";")
        .rename(CONTACT_COLUMN_MAPPING)
        .select(*CONTACT_COLUMN_MAPPING.values())
        .with_columns(pl.col("^.*_date$").str.to_date(strict=False))
    )
    diag_adms = diag.join(contact, on=LprCols.contact)

    diag_adms.join(
        pl.scan_parquet(args.cpr).select(CprCols.person_hash, CprCols.person_id),
        on=CprCols.person_hash,
    ).drop(CprCols.person_hash).collect().write_parquet(args.output)
    print(diag_adms.head().collect())


if __name__ == "__main__":
    main()
