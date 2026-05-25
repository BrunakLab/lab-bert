from argparse import ArgumentParser
from typing import Callable, TypedDict

import polars as pl
from sklearn import metrics
from tqdm import tqdm

MetricFunc = Callable[[pl.Series, pl.Series], float]

TRIALS = 2000


class DeltaPerformance(TypedDict):
    delta: float
    ci_low: float
    ci_high: float
    p_val: float


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        "baseline",
        help="Test predictions to use as baseline. has columns pid, target, probs",
    )
    parser.add_argument(
        "compare",
        help="Test predictions to compare to. has columns pid, target, probs",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for reproducibility",
    )
    parser.add_argument(
        "--metric",
        choices=["rocauc", "f1"],
        default="f1",
        help="Metric to use for comparison",
    )
    parser.add_argument(
        "--inverse-baseline",
        action="store_true",
        help="Inverse the probabilities of the baseline predictions",
    )
    parser.add_argument(
        "--inverse-compare",
        action="store_true",
        help="Inverse the probabilities of the baseline predictions",
    )
    return parser.parse_args()


def _bootstrap(
    df: pl.DataFrame, metric_func: MetricFunc, seed: int | None = None
) -> float:
    sample = df.sample(with_replacement=True, fraction=1.0, seed=seed)
    baseline_val = metric_func(
        sample.get_column("target"), sample.get_column("yhat_baseline")
    )
    compare_val = metric_func(
        sample.get_column("target"), sample.get_column("yhat_compare")
    )
    return compare_val - baseline_val


def do_bootstrap(
    df: pl.DataFrame, metric_func: MetricFunc, seed: int | None = None
) -> DeltaPerformance:
    deltas = []
    for _ in tqdm(range(TRIALS)):
        deltas.append(_bootstrap(df, metric_func, seed))
        if seed:
            seed += 1
    above_pct = sum([d >= 0 for d in deltas]) / len(deltas)
    below_pct = sum([d <= 0 for d in deltas]) / len(deltas)
    p_val = 2 * min(above_pct, below_pct)
    deltas = pl.Series(deltas)
    return {
        "delta": deltas.quantile(0.5) or 0,
        "ci_low": deltas.quantile(0.025) or 0,
        "ci_high": deltas.quantile(0.975) or 0,
        "p_val": p_val,
    }


def main():
    args = parse_args()
    baseline = pl.read_parquet(args.baseline)
    compare = pl.read_parquet(args.compare)

    df = baseline.select("target", pl.col.probs.alias("yhat_baseline"), "pid").join(
        compare.select(
            pl.col.probs.alias("yhat_compare"), pl.col.pid.cast(baseline.schema["pid"])
        ),
        on="pid",
        how="inner",
    )
    if args.inverse_baseline:
        df = df.with_columns(yhat_baseline=pl.lit(1).sub(pl.col.yhat_baseline))
    if args.inverse_compare:
        df = df.with_columns(yhat_compare=pl.lit(1).sub(pl.col.yhat_compare))

    metric_func = get_metric_func(args.metric)
    performance = do_bootstrap(df, metric_func, args.seed)
    print(performance)


def get_metric_func(metric: str, threshold: float = 0.5) -> MetricFunc:
    if metric == "rocauc":
        return lambda y, y_hat: float(metrics.roc_auc_score(y, y_hat))
    if metric == "f1":
        return lambda y, y_hat: metrics.f1_score(y, y_hat.ge(threshold))
    raise RuntimeError()


if __name__ == "__main__":
    main()
