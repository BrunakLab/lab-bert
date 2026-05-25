import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl

sys.path.append(str(Path(__file__).parents[2]))
from diabml.utils.typing import (
    CprCols,
    DataInputCols,
    LabCols,
    LprCols,
    LsrCols,
    MetadataCols,
    SplitGroup,
)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("input", help="Path to parquet file to process")
    parser.add_argument("--cpr", help="Path to CPR parquet file")
    parser.add_argument(
        "--patient-metadata",
        help="Path to a metadata parquet file containing info on patient split. only used for normalization of lab values",
    )
    parser.add_argument(
        "--registry-type",
        help="What register type should be prepared",
        choices=["diagnosis", "prescription", "lab"],
        required=True,
    )
    parser.add_argument("--min-date", type=str, help="Minimum year of entry")
    parser.add_argument("--max-date", type=str, help="Maximum year of entry")
    parser.add_argument(
        "--lab-preprocess-strategy",
        default="continuous",
        help="Preprocessing strategy for lab tests (contiunous or flag)",
    )
    parser.add_argument("--output", required=True, help="Path to the output parquet")

    return parser.parse_args()


def prepare_diagnosis(data: pl.LazyFrame, min_date: str, max_date: str):
    return data.filter(
        pl.col(LprCols.contact_start_date).is_between(
            pl.lit(min_date).str.strptime(pl.Date),
            pl.lit(max_date).str.strptime(pl.Date),
        ),
        pl.col(LprCols.diag_code).str.contains(r"^D[A-TZ]"),  # Removes U, V, X, and Y
    ).select(
        pl.col(LprCols.person_id).alias(DataInputCols.person_id),
        pl.col(LprCols.contact_start_date)
        .sub(pl.col(CprCols.birthdate))
        .dt.total_days()
        .alias(DataInputCols.days_from_birth),
        pl.col(LprCols.diag_code).alias(DataInputCols.code),
    )


def prepare_prescription(data: pl.LazyFrame, min_date: str, max_date: str):
    return data.filter(
        pl.col(LsrCols.date).is_between(
            pl.lit(min_date).str.strptime(pl.Date),
            pl.lit(max_date).str.strptime(pl.Date),
        )
    ).select(
        pl.col(LsrCols.person_id).alias(DataInputCols.person_id),
        pl.col(LsrCols.date)
        .sub(pl.col(CprCols.birthdate))
        .dt.total_days()
        .alias(DataInputCols.days_from_birth),
        pl.col(LsrCols.atc_code).alias(DataInputCols.code),
    )


def prepare_lab(
    data: pl.LazyFrame,
    min_date: str,
    max_date: str,
    metadata: pl.DataFrame,
    preprocess_strategy="continous",
    normalization_dir="data/lab",
):
    data = data.filter(
        pl.col(LabCols.date).is_between(
            pl.lit(min_date).str.strptime(pl.Date),
            pl.lit(max_date).str.strptime(pl.Date),
        )
    ).select(
        pl.col(LabCols.person_id).alias(DataInputCols.person_id),
        pl.col(LabCols.date)
        .sub(pl.col(CprCols.birthdate))
        .dt.total_days()
        .alias(DataInputCols.days_from_birth),
        pl.col(LabCols.result_type),
        pl.concat_str(
            LabCols.system, LabCols.component, LabCols.unit, separator=";"
        ).alias(DataInputCols.code),
        pl.col(LabCols.val).alias(DataInputCols.val),
        pl.col(LabCols.ref_lower),
        pl.col(LabCols.ref_upper),
    )
    if preprocess_strategy == "continuous":
        train_pids = metadata.filter(
            pl.col(MetadataCols.split_group).eq(SplitGroup.TRAIN)
        ).get_column(MetadataCols.person_id)

        # NOTE: Normalization only calculated using training data
        normalization_df = (
            data.filter(
                pl.col(DataInputCols.person_id).is_in(train_pids)
                & pl.col(DataInputCols.val).is_not_null()
            )
            .group_by(DataInputCols.code)
            .agg(
                pl.col(DataInputCols.val).quantile(0.05).alias("low_quantile"),
                pl.col(DataInputCols.val).median().alias("median"),
                pl.col(DataInputCols.val).quantile(0.95).alias("high_quantile"),
            )
        )
        os.makedirs(os.path.dirname(normalization_dir), exist_ok=True)
        normalization_df.collect().write_parquet(
            os.path.join(normalization_dir, "quantiles.parquet")
        )
        lower_impute = (
            data.filter(pl.col(LabCols.ref_lower).is_not_null())
            .group_by(DataInputCols.code)
            .agg(
                pl.col(LabCols.ref_lower).mode().first().alias("lower_impute"),
            )
        )
        upper_impute = (
            data.filter(pl.col(LabCols.ref_upper).is_not_null())
            .group_by(DataInputCols.code)
            .agg(
                pl.col(LabCols.ref_upper).mode().first().alias("upper_impute"),
            )
        )
        reference_values = lower_impute.join(
            upper_impute, on=DataInputCols.code, how="full"
        )
        reference_values.collect().write_parquet(
            os.path.join(normalization_dir, "reference_values.parquet")
        )

        print(
            "Saved the normalization values for the continuous values at:",
            normalization_dir,
        )
        data = data.join(normalization_df, on=DataInputCols.code).with_columns(
            pl.when(pl.col(DataInputCols.val).is_not_null())
            .then(
                pl.when(pl.col(DataInputCols.val) <= pl.col("median"))
                .then(
                    (
                        pl.col(DataInputCols.val).clip(
                            pl.col("low_quantile"), pl.col("median")
                        )
                        - pl.col("median")
                    )
                    / (pl.col("median") - pl.col("low_quantile"))
                )
                .otherwise(
                    (
                        pl.col(DataInputCols.val).clip(
                            pl.col("median"), pl.col("high_quantile")
                        )
                        - pl.col("median")
                    )
                    / (pl.col("high_quantile") - pl.col("median"))
                )
            )
            .otherwise(pl.lit(float("nan")))
            .alias(DataInputCols.val)
        )
    elif preprocess_strategy == "flag":
        lower_impute = (
            data.filter(pl.col(LabCols.ref_lower).is_not_null())
            .group_by(DataInputCols.code)
            .agg(
                pl.col(LabCols.ref_lower).mode().first().alias("lower_impute"),
            )
        )
        upper_impute = (
            data.filter(pl.col(LabCols.ref_upper).is_not_null())
            .group_by(DataInputCols.code)
            .agg(
                pl.col(LabCols.ref_upper).mode().first().alias("upper_impute"),
            )
        )
        reference_values = lower_impute.join(
            upper_impute, on=DataInputCols.code, how="full"
        )
        data = (
            data.join(reference_values, on=DataInputCols.code, how="left")
            .with_columns(
                pl.when(pl.col(LabCols.ref_upper).is_null())
                .then(pl.col("upper_impute"))
                .otherwise(pl.col(LabCols.ref_upper))
                .alias(LabCols.ref_upper),
                pl.when(pl.col(LabCols.ref_lower).is_null())
                .then(pl.col("lower_impute"))
                .otherwise(pl.col(LabCols.ref_lower))
                .alias(LabCols.ref_lower),
            )
            .with_columns(
                pl.when(pl.col(LabCols.result_type).eq("Ordinal"))
                .then(pl.col(LabCols.val).add(5))  # move oridinal values to 4-10
                .when(
                    pl.col(LabCols.ref_lower).is_null()
                    & pl.col(LabCols.ref_upper).is_null()
                )
                .then(pl.lit(2))  # normal
                .when(
                    pl.col(LabCols.ref_lower).is_null()
                    & pl.col(LabCols.val).ge(pl.col(LabCols.ref_upper))
                )
                .then(pl.lit(3))  # over
                .when(
                    pl.col(LabCols.ref_lower).is_null()
                    & pl.col(LabCols.val).lt(pl.col(LabCols.ref_upper))
                )
                .then(pl.lit(2))  # normal
                .when(
                    pl.col(LabCols.ref_upper).is_null()
                    & pl.col(LabCols.val).ge(pl.col(LabCols.ref_lower))
                )
                .then(pl.lit(2))  # normal
                .when(
                    pl.col(LabCols.ref_upper).is_null()
                    & pl.col(LabCols.val).le(pl.col(LabCols.ref_lower))
                )
                .then(pl.lit(1))  # lower
                .when(pl.col(LabCols.val).ge(pl.col(LabCols.ref_upper)))
                .then(pl.lit(3))  # upper
                .when(pl.col(LabCols.val).le(pl.col(LabCols.ref_lower)))
                .then(pl.lit(1))  # lower
                .otherwise(pl.lit(2))  # normal
                .cast(pl.Int16)
                .alias(DataInputCols.val)
            )
        )

    else:
        raise ValueError("Preprocess strategy has to be either flag or continous")

    return data.select([pl.col(col) for col in DataInputCols])


def main():
    args = parse_args()
    data = pl.scan_parquet(args.input)
    metadata = pl.read_parquet(args.patient_metadata)
    data = data.join(pl.scan_parquet(args.cpr), on=CprCols.person_id)
    if args.registry_type == "diagnosis":
        data = prepare_diagnosis(data, args.min_date, args.max_date)
    elif args.registry_type == "prescription":
        data = prepare_prescription(data, args.min_date, args.max_date)
    elif args.registry_type == "lab":
        data = prepare_lab(
            data,
            args.min_date,
            args.max_date,
            metadata,
            preprocess_strategy=args.lab_preprocess_strategy,
        )
        data.collect().write_parquet(args.output)
        return
    else:
        raise TypeError("Not a known register type")
    data.sink_parquet(args.output)


if __name__ == "__main__":
    main()
