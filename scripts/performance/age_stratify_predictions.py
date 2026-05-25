import argparse
from pathlib import Path

import polars as pl


def parse_args():
    parser = argparse.ArgumentParser(description="Split predictions by age bins")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--bins",
        type=int,
        nargs="+",
        default=[0] + [y * 365 for y in range(30, 101, 10)],
        help="Age bin edges in days",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    preds = pl.read_parquet(args.predictions).with_columns(
        pid=pl.col.pid.cast(pl.UInt32)
    )
    meta = pl.read_parquet(args.metadata)

    df = preds.join(meta, left_on="pid", right_on="person_id", how="inner")

    bins = args.bins
    labels = (
        [f"under_{min(bins)}"]
        + [f"{bins[i] // 365}-{bins[i + 1] // 365}" for i in range(len(bins) - 1)]
        + [f"over_{max(bins)}"]
    )

    df = df.with_columns(
        pl.col("diagnosis_age_days")
        .cut(
            bins,
            labels=labels,
        )
        .alias("age_bin")
    )

    for age_bin, group_df in df.group_by("age_bin"):
        if age_bin is None:
            continue

        out_path = args.output_dir / f"test_predictions_age{age_bin[0]}.parquet"
        group_df.write_parquet(out_path)

        print(f"Saved {out_path} ({group_df.height} rows)")


if __name__ == "__main__":
    main()
