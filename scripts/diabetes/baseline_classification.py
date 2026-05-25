import logging
import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils.typing import FinetuneMetadataCols, SplitGroup

logger = logging.Logger(__name__)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("metadata", help="Path to diabetes metadata parquet")
    parser.add_argument("bmi", help="Path to bmi information")
    parser.add_argument("genetics", help="Path to genetics information")
    parser.add_argument(
        "--output-dir",
        required=True,
        help="directory to store genetics_predictions.parquet, bmi_predictions.parquet and age_predictions.parquet",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    for subdir in ["bmi", "age", "genetics", "logistic"]:
        os.makedirs(Path(args.output_dir) / subdir, exist_ok=True)

    metadata = pl.read_parquet(args.metadata)
    bmi = pl.read_parquet(args.bmi)
    genetics = pl.read_csv(args.genetics).with_columns(
        pl.col(FinetuneMetadataCols.person_id).cast(pl.UInt32)
    )

    data = (
        metadata.join(bmi, FinetuneMetadataCols.person_id)
        .select(
            FinetuneMetadataCols.person_id,
            FinetuneMetadataCols.label,
            FinetuneMetadataCols.diagnosis_age_days,
            "bmi",
            "split_group",
            pl.col(FinetuneMetadataCols.diagnosis_date)
            .sub(pl.col.date)
            .dt.total_days()
            .abs()
            .alias("days_from_diagnosis"),
        )
        .filter(pl.col.days_from_diagnosis.le(365 * 10))
    )

    preds = (
        data.group_by(FinetuneMetadataCols.person_id)
        .agg(pl.col.days_from_diagnosis.min().alias("closest_date"))
        .join(data, on=FinetuneMetadataCols.person_id)
        .filter(pl.col.days_from_diagnosis.eq(pl.col.closest_date))
        .group_by(
            pl.col(
                FinetuneMetadataCols.person_id,
                FinetuneMetadataCols.label,
                FinetuneMetadataCols.diagnosis_age_days,
                "split_group",
            )
        )
        .agg(pl.col.bmi.mean())
    )
    preds.filter(pl.col(FinetuneMetadataCols.split_group).eq(SplitGroup.TEST)).select(
        pid=FinetuneMetadataCols.person_id,
        target=FinetuneMetadataCols.label,
        probs=(pl.col("bmi") - pl.col("bmi").min())
        / (pl.col("bmi").max() - pl.col("bmi").min()),
    ).write_parquet(Path(args.output_dir) / "bmi" / "test_predictions.parquet")

    preds.filter(pl.col(FinetuneMetadataCols.split_group).eq(SplitGroup.TEST)).select(
        pid=FinetuneMetadataCols.person_id,
        target=FinetuneMetadataCols.label,
        probs=(pl.col("diagnosis_age_days") - pl.col("diagnosis_age_days").min())
        / (pl.col("diagnosis_age_days").max() - pl.col("diagnosis_age_days").min()),
    ).write_parquet(Path(args.output_dir) / "age" / "test_predictions.parquet")

    train = preds.filter(pl.col(FinetuneMetadataCols.split_group).eq(SplitGroup.TRAIN))
    x_train = train.select("diagnosis_age_days", "bmi").to_numpy()
    y_train = train.get_column(FinetuneMetadataCols.label).to_numpy()

    test = preds.filter(pl.col(FinetuneMetadataCols.split_group).eq(SplitGroup.TEST))
    x_test = test.select("diagnosis_age_days", "bmi").to_numpy()
    scaler = MinMaxScaler()
    model = LogisticRegression()

    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    model = model.fit(x_train, y_train)
    yhat_test = model.predict_proba(x_test)[:, 1]

    pl.concat(
        [
            test.select(pid="person_id", target="label"),
            pl.from_numpy(yhat_test, ["probs"]),
        ],
        how="horizontal",
    ).write_parquet(Path(args.output_dir) / "logistic" / "test_predictions.parquet")

    genetics.join(
        metadata.filter(pl.col(FinetuneMetadataCols.split_group).eq(SplitGroup.TEST)),
        on=FinetuneMetadataCols.person_id,
    ).select(
        pid=FinetuneMetadataCols.person_id,
        target=FinetuneMetadataCols.label,
        probs=(
            pl.col("t1dgrs2-luckett25_total") - pl.col("t1dgrs2-luckett25_total").min()
        )
        / (
            pl.col("t1dgrs2-luckett25_total").max()
            - pl.col("t1dgrs2-luckett25_total").min()
        ),
    ).write_parquet(Path(args.output_dir) / "genetics" / "test_predictions.parquet")


if __name__ == "__main__":
    main()
