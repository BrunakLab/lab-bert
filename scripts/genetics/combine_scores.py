import argparse
import sys
from pathlib import Path

import polars as pl

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils.typing import OralCohortCols


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge GRS CSV files with oral cohort mapping."
    )
    parser.add_argument(
        "--grs-files",
        nargs="+",
        required=True,
        help="List of genetic risk score CSV files.",
    )
    parser.add_argument(
        "--oral-cohort-mapping",
        required=True,
        help="CSV mapping file with IID -> person_id.",
    )
    parser.add_argument("--output", required=True, help="Output CSV file.")

    return parser.parse_args()


def main():
    args = parse_args()
    df = pl.read_parquet(args.oral_cohort_mapping)

    for path in args.grs_files:
        grs = pl.read_csv(path)

        if "IID" not in grs.columns:
            raise ValueError(f"{path} is missing 'IID' column.")

        df = df.join(grs, left_on=OralCohortCols.oral_person_id, right_on="IID")

    df.select(pl.all().exclude(OralCohortCols.oral_person_id)).write_csv(args.output)
    print(df.columns)


if __name__ == "__main__":
    main()
