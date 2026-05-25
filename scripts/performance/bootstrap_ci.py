from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import polars as pl
from sklearn import metrics
from tqdm import tqdm


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "prediction_file",
        nargs="+",
        help="Test predictions to use. Multiple paths can be used.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for reproducibility",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output csv file",
    )
    parser.add_argument(
        "--baseline-id",
        help="Identifier that can be used to signify baseline models (finds optimal threshold and uses inverse probabiliy)",
        default="baseline",
    )
    parser.add_argument(
        "--common-ids",
        action="store_true",
        help="Only evaluate on the common ids of the files",
    )

    args = parser.parse_args()
    return args


def find_optimal_threshold(
    targets: pl.Series,
    probs: pl.Series,
) -> float:
    thresholds = probs.unique().to_list()
    optimal_threshold = 0.5
    best_performance = 0
    for threshold in thresholds:
        performance = metrics.f1_score(targets, probs >= threshold)
        if performance > best_performance:
            best_performance = performance
            optimal_threshold = threshold

    return optimal_threshold


class PerformanceRecord(TypedDict):
    path: str
    experiment: str
    metric: str
    ci_low: float
    median: float
    ci_high: float


@dataclass
class CiMetrics:
    name: str
    ci_low: float
    median: float
    ci_high: float


class BootstrapMetrics:
    def __init__(self, threshold: float = 0.5) -> None:
        self.rocauc: list[float] = []
        self.acc: list[float] = []
        self.f1: list[float] = []
        self.mcc: list[float] = []
        self.recall: list[float] = []
        self.precision: list[float] = []
        self.threshold = threshold

    def __iter__(self):
        return iter(
            zip(
                ["rocauc", "acc", "f1", "mcc", "recall", "precision"],
                [
                    self.rocauc,
                    self.acc,
                    self.f1,
                    self.mcc,
                    self.recall,
                    self.precision,
                ],
                [
                    metrics.roc_auc_score,
                    lambda y, yhat: metrics.accuracy_score(y, yhat >= self.threshold),
                    lambda y, yhat: metrics.f1_score(y, yhat >= self.threshold),
                    lambda y, yhat: metrics.matthews_corrcoef(
                        y, yhat >= self.threshold
                    ),
                    lambda y, yhat: metrics.recall_score(y, yhat >= self.threshold),
                    lambda y, yhat: metrics.precision_score(y, yhat >= self.threshold),
                ],
            )
        )

    def calc_metrics(self, targets: pl.Series, probs: pl.Series):
        for _, values, func in self:
            values.append(func(targets, probs))  # pyright: ignore

    def get_ci(self, confidence_level: float = 0.05) -> list[CiMetrics]:
        low_quantile = confidence_level / 2
        high_quantile = 1 - (confidence_level / 2)
        cis = []
        for name, values, _ in self:
            values = pl.Series(values)
            cis.append(
                CiMetrics(
                    name=name,
                    ci_low=values.quantile(low_quantile) or 0,
                    median=values.quantile(0.5) or 0,
                    ci_high=values.quantile(high_quantile) or 0,
                )
            )

        return cis


def bootstrap_ci(
    df: pl.DataFrame, trials: int = 2000, initial_seed: int | None = None, threshold=0.5
) -> list[CiMetrics]:
    metrics = BootstrapMetrics(threshold=threshold)
    for _ in tqdm(range(trials)):
        sample = df.sample(with_replacement=True, fraction=1.0, seed=initial_seed)
        metrics.calc_metrics(sample.get_column("target"), sample.get_column("probs"))
        if initial_seed:
            initial_seed += 1
    return metrics.get_ci()


def do_file(
    path: str,
    seed: int | None,
    is_baseline: bool = False,
    invert_baseline: bool = False,
    common_ids: pl.Series | None = None,
) -> list[PerformanceRecord]:
    print("Processing:", path)
    df = pl.read_parquet(path)
    if common_ids is not None:
        df = df.filter(pl.col.pid.is_in(common_ids))
    df.sort(by="pid")
    if is_baseline:
        if invert_baseline:
            df = df.with_columns(probs=pl.lit(1).sub(pl.col.probs))
        threshold = find_optimal_threshold(
            df.get_column("target"), df.get_column("probs")
        )
        print("Found threshold:", threshold)
    else:
        threshold = 0.5

    metrics = bootstrap_ci(df, trials=1000, initial_seed=seed, threshold=threshold)
    return [
        {
            "path": path,
            "experiment": Path(path).parent.name,
            "metric": m.name,
            "ci_low": m.ci_low,
            "median": m.median,
            "ci_high": m.ci_high,
        }
        for m in metrics
    ]


def main():
    args = parse_args()
    records = []
    if args.common_ids:
        ids = pl.read_parquet(args.prediction_file[0]).get_column("pid").unique()
        for file in args.prediction_file:
            ids = ids.filter(
                ids.is_in(
                    pl.read_parquet(args.prediction_file[0]).get_column("pid").unique()
                )
            )

    else:
        ids = None
    for p in args.prediction_file:
        records.extend(
            do_file(
                p,
                args.seed,
                is_baseline=args.baseline_id in p and "logistic" not in p,
                common_ids=ids,
                invert_baseline="genetics" not in p,
            )
        )
    pl.from_records(records).write_csv(args.output)


if __name__ == "__main__":
    main()
