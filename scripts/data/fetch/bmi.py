import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(Path(__file__).parents[3].as_posix())
from diabml.utils.typing import CprCols

RENAME_COLUMNS = {"cpr_enc": CprCols.person_hash.value}


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--bmi", help="Path to bmi tsv", required=True)
    parser.add_argument("--cpr", help="Path to cpr parquet", required=True)
    parser.add_argument("--output", help="Path to output parquet", required=True)

    return parser.parse_args()


def main():
    args = parse_args()
    bmi = pl.scan_csv(args.bmi, separator="\t")
    cpr = pl.scan_parquet(args.cpr)
    bmi = (
        bmi.select(
            *RENAME_COLUMNS.keys(),
            "bmi_value_extracted",
            "bmi_value_calculated",
            pl.col.datotid.alias("date"),
        )
        .rename(RENAME_COLUMNS)
        .with_columns(
            pl.col("date").str.to_date(),
            bmi=pl.coalesce(pl.col.bmi_value_extracted, pl.col.bmi_value_calculated),
        )
        .drop("bmi_value_extracted", "bmi_value_calculated")
        .drop_nulls("bmi")
    )

    bmi.join(
        cpr.select(CprCols.person_hash, CprCols.person_id),
        on=CprCols.person_hash,
    ).drop(CprCols.person_hash).sink_parquet(args.output)


if __name__ == "__main__":
    main()
