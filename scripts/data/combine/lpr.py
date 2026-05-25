import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import LprCols

JOIN_COLS = [
    LprCols.diag_code,
    LprCols.diag_type,
    LprCols.person_id,
    LprCols.contact_start_date,
]


def parse_args():
    parser = ArgumentParser("Combine LPR2 and LPR3")
    parser.add_argument("--lpr2", help="Path to LPR2 parquet")
    parser.add_argument("--lpr3", help="Path to LPR3 parquet")
    parser.add_argument("--output", help="Output Path")
    return parser.parse_args()


def main():
    args = parse_args()
    lpr2 = pl.scan_parquet(args.lpr2).with_columns(data_source=pl.lit("lpr2"))
    lpr3 = pl.scan_parquet(args.lpr3).with_columns(data_source=pl.lit("lpr3"))
    print(
        "Number of events in LPR3 also in LPR2:",
        lpr3.join(
            lpr2,
            on=JOIN_COLS,
            how="semi",
        )
        .select(pl.len())
        .collect(),
    )
    print(
        "Number of events in LPR2 also in LPR3:",
        lpr2.join(
            lpr3,
            on=JOIN_COLS,
            how="semi",
        )
        .select(pl.len())
        .collect(),
    )
    # Remove overlapping events in the transistion period
    lpr2 = lpr2.join(
        lpr3,
        on=JOIN_COLS,
        how="anti",
    )
    pl.concat(
        items=[lpr2, lpr3],
        how="vertical",
    ).collect().write_parquet(args.output)


if __name__ == "__main__":
    main()
