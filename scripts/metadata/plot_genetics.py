import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils.typing import DiaCols, OralCohortCols


def parse_args():
    parser = ArgumentParser()

    parser.add_argument(
        "--genetic-mapping",
        type=str,
        required=True,
        help="Path to genetic mapping parquet file.",
    )
    parser.add_argument(
        "--diabetes-registry",
        type=str,
        required=True,
        help="Path to Diabetes Registry parquet file.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    diabetes_registry = pl.read_parquet(args.diabetes_registry)
    genetic_mapping = pl.read_parquet(args.genetic_mapping)

    print("Number of patients with gentics:", len(genetic_mapping))
    diabetes_with_genetics = diabetes_registry.filter(
        pl.col(DiaCols.person_id).is_in(
            genetic_mapping.get_column(OralCohortCols.person_id)
        )
    )
    print("Number of Diabetes patients with genetics:", len(diabetes_with_genetics))
    print("Number of T1D/T2D patients with genetics (according to bendix + 12ins):")
    print(
        diabetes_with_genetics.group_by(
            pl.col(DiaCols.diabetes_type_icd_v2_ins36m)
        ).len()
    )


if __name__ == "__main__":
    main()
