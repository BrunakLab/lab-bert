import os
import sys
from argparse import ArgumentParser
from datetime import date
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import polars as pl
import seaborn as sns

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils import codes
from diabml.utils.typing import DiaCols, LabCols, OralCohortCols

sns.set_style("whitegrid")
FIGURE_DIR = Path(f"results/metadata/diabetes/{date.today().strftime('%Y-%m-%d')}")
GOLDS_FILE = "data/diabetes/metadata_ehr_golds.parquet"
PREDS_FILE = "outputs/embedding/combined_continuous-ehr-continuous-finetune-100-none-no_pool/test_predictions.parquet"
MIN_YEAR = 1996
MIN_AGE = 18
os.makedirs(FIGURE_DIR, exist_ok=True)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("diabetes_registry", help="Path to diabetes metadata parquet")
    parser.add_argument("--lab", help="Path to lab parquet for C-peptide test values")
    parser.add_argument("--bmi", help="Path to BMI parquet")
    parser.add_argument("--t1d-grs", help="Path to t1dGRS score file")
    parser.add_argument("--t2d-grs-suzuki", help="Path to t2dGRS suzuki score file")
    parser.add_argument("--t2d-grs-smith", help="Path to t2dGRS smith score file")
    parser.add_argument("--oral-mapping", help="Path to oral cohort mapping file")

    return parser.parse_args()


def _overlap(
    data: pl.DataFrame,
    x: str,
    y: str,
    output: str,
    xlab: Optional[str] = None,
    ylab: Optional[str] = None,
    title: Optional[str] = None,
):
    confusion_matrix = data.group_by(
        pl.col(x).str.slice(0, 3),
        pl.col(y).str.slice(0, 3),
    ).agg(pl.len().alias("count"))

    print(confusion_matrix)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix.to_pandas().pivot(
            index=x,
            columns=y,
            values="count",
        ),
        annot=True,
        fmt=".0f",
        cmap="Blues",
    )
    if title:
        plt.title(title)
    if xlab:
        plt.xlabel(xlab)
    if ylab:
        plt.ylabel(ylab)
    plt.tight_layout()
    plt.savefig(output)


def iqr(col: str):
    return pl.col(col).quantile(0.75) - pl.col(col).quantile(0.25)


def calculate_table1(group, diabetes_registry, lab, bmi, grs):
    diabetes_registry = diabetes_registry.filter(
        pl.col(DiaCols.diabetes_date).dt.year().ge(MIN_YEAR),
        pl.col(DiaCols.diabetes_age_days).floordiv(365).ge(MIN_AGE),
    )
    print(f"###### Calculating for {group} #######")
    registry_summary_data = diabetes_registry.group_by(group).agg(
        pl.len().alias("n"),
        pl.col(DiaCols.diabetes_age_days).floordiv(365).median().alias("Age - Median"),
        iqr(DiaCols.diabetes_age_days).floordiv(365).alias("Age - IQR"),
        pl.col(DiaCols.diag_insulin_count)
        .median()
        .alias("T1D diagnosis codes - Median"),
        iqr(DiaCols.diag_insulin_count).alias("T1D diagnosis codes - IQR"),
        pl.col(DiaCols.diag_non_insulin_count)
        .median()
        .alias("T2D diagnosis codes - Median"),
        iqr(DiaCols.diag_non_insulin_count).alias("T2D diagnosis codes - IQR"),
        pl.col(DiaCols.prescription_insulin_count)
        .median()
        .alias("Insulin prescriptions - Median"),
        iqr(DiaCols.prescription_insulin_count).alias("Insulin prescriptions - IQR"),
        pl.col(DiaCols.prescription_metformin_count)
        .median()
        .alias("metformin prescriptions - Median"),
        iqr(DiaCols.prescription_metformin_count).alias(
            "metformin prescriptions - IQR"
        ),
        pl.col(DiaCols.prescription_other_antidiabetica_count)
        .median()
        .alias("other antidiabetica prescriptions - Median"),
        iqr(DiaCols.prescription_other_antidiabetica_count).alias(
            "other antidiabetica prescriptions - IQR"
        ),
    )
    aa_data = diabetes_registry.filter(
        pl.col(DiaCols.autoantibody_all_last).is_not_null()
    )
    aa_summary_data = aa_data.group_by(
        group, pl.col(DiaCols.autoantibody_high_count).ge(1)
    ).agg(pl.len())

    bmi_data = (
        diabetes_registry.join(bmi, on=DiaCols.person_id)
        .with_columns(
            pl.col(DiaCols.diabetes_date).sub(LabCols.date).abs().alias("time_to_bmi")
        )
        .sort(by=pl.col("time_to_bmi"))
        .group_by(LabCols.person_id, maintain_order=True)
        .agg(pl.all().first())
    )
    print(
        "Number of patients with BMI data:",
        bmi_data.unique(DiaCols.person_id).group_by(group).len(),
    )

    bmi_summary_data = bmi_data.group_by(group).agg(
        pl.col("bmi").median().alias("BMI - Median"),
        iqr("bmi").alias("BMI - IQR"),
    )

    grs_data = diabetes_registry.join(grs, on=DiaCols.person_id)

    print(
        "Number of patients with GRS data:",
        grs_data.unique(DiaCols.person_id).group_by(group).len(),
    )

    print(
        "GRS SCORES:",
        grs_data.group_by(group).agg(
            pl.col("T1DGRS").median().alias("T1DGRS - median"),
            iqr("T1DGRS").alias("T1DGRS - IQR"),
            pl.col("T2DGRS_SUZUKI").median().alias("T2DGRS - Suzuki - median"),
            iqr("T2DGRS_SUZUKI").alias("T2DGRS - Suzuku - IQR"),
            pl.col("T2DGRS_SMITH").median().alias("T2DGRS - Smith - median"),
            iqr("T2DGRS_SMITH").alias("T2DGRS - Smith - IQR"),
        ),
    )

    cpeptide_data = (
        lab.select(LabCols.person_id, LabCols.analysis_code, LabCols.val, LabCols.date)
        .join(
            diabetes_registry.lazy(),
            on=DiaCols.person_id,
        )
        .filter(pl.col(LabCols.analysis_code).is_in(codes.C_PEPTIDE_TESTS))
        .sort(by=pl.col(LabCols.date), descending=True)
        .group_by(LabCols.person_id, maintain_order=True)
        .agg(pl.all().first())
        .collect()
    )
    cpeptide_summary_data = cpeptide_data.group_by(group).agg(
        pl.col(LabCols.val).median().alias("C-peptide - Median"),
        iqr(LabCols.val).alias("C-peptide - IQR"),
    )
    print(
        "Number of patients with C-peptide data:",
        cpeptide_data.unique(LabCols.person_id).group_by(group).len(),
    )
    with pl.Config(tbl_rows=-1):
        for df in [
            registry_summary_data.transpose(include_header=True),
            aa_summary_data,
            bmi_summary_data,
            cpeptide_summary_data,
        ]:
            print(df)

    if isinstance(group, list):
        return  # plots wont work here

    _, ax = plt.subplots()
    sns.histplot(
        grs_data.to_pandas(),
        x="T1DGRS",
        stat="density",
        common_norm=False,
        hue=group,
        ax=ax,
        kde=True,
    )
    plt.title("T1D-GRS")
    plt.savefig(FIGURE_DIR / f"t1dgrs_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.histplot(
        grs_data.to_pandas(),
        x="T2DGRS_SUZUKI",
        stat="density",
        common_norm=False,
        hue=group,
        ax=ax,
        kde=True,
    )
    plt.title("T2D-GRS")
    plt.savefig(FIGURE_DIR / f"t2dgrs_suzuki_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.histplot(
        grs_data.to_pandas(),
        x="T2DGRS_SMITH",
        stat="density",
        common_norm=False,
        hue=group,
        ax=ax,
        kde=True,
    )
    plt.title("T2D-GRS")
    plt.savefig(FIGURE_DIR / f"t2dgrs_smith_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.kdeplot(
        data=grs_data.to_pandas(),
        x="T1DGRS",
        y="T2DGRS_SUZUKI",
        hue=group,
        fill=True,
        common_norm=False,
        alpha=0.4,
    )
    plt.savefig(FIGURE_DIR / f"t1dgrs_t2dgrs_suzuku_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.kdeplot(
        data=grs_data.to_pandas(),
        x="T1DGRS",
        y="T2DGRS_SMITH",
        hue=group,
        fill=True,
        common_norm=False,
        alpha=0.4,
    )
    plt.savefig(FIGURE_DIR / f"t1dgrs_t2dgrs_smith_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.histplot(cpeptide_data.to_pandas(), x=LabCols.val, hue=group, ax=ax, kde=True)
    plt.title("C-peptide Distribution")
    plt.savefig(FIGURE_DIR / f"c_peptide_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.histplot(bmi_data.to_pandas(), x="bmi", hue=group, ax=ax, kde=True)
    plt.title("BMI Distribution")
    plt.savefig(FIGURE_DIR / f"bmi_distribution_{group}.png")

    diabetes_registry_df = diabetes_registry.with_columns(
        pl.col(DiaCols.diabetes_age_days).floordiv(365)
    ).to_pandas()

    _, ax = plt.subplots()
    sns.histplot(
        diabetes_registry_df,
        x=DiaCols.diabetes_age_days,
        hue=group,
        ax=ax,
        kde=True,
    )
    plt.title("Diabetes Age of Onset Distribution")
    plt.savefig(FIGURE_DIR / f"age_of_onset_distribution_{group}.png")

    _, ax = plt.subplots()
    sns.histplot(
        diabetes_registry.with_columns(
            pl.col(DiaCols.diabetes_date).dt.year().alias("diabetes_year")
        ).to_pandas(),
        x="diabetes_year",
        hue=group,
        ax=ax,
        kde=True,
    )
    plt.title("Diabetes Age of Onset Distribution")
    plt.savefig(FIGURE_DIR / f"year_of_onset_distribution_{group}.png")

    # _, ax = plt.subplots()
    # sns.histplot(
    #     diabetes_registry_df,
    #     x=DiaCols.diag_insulin_count,
    #     hue=group,
    #     ax=ax,
    #     kde=True,
    # )
    # plt.title("T1D Diagnosis Code Distribution")
    # plt.savefig(FIGURE_DIR / f"t1d_diagnosis_code_distribution_{group}.png")
    #
    # _, ax = plt.subplots()
    # sns.histplot(
    #     diabetes_registry_df,
    #     x=DiaCols.diag_non_insulin_count,
    #     hue=group,
    #     ax=ax,
    #     kde=True,
    # )
    # plt.title("T2D Diagnosis Code Distribution")
    # plt.savefig(FIGURE_DIR / f"t2d_diagnosis_code_distribution_{group}.png")
    #
    # _, ax = plt.subplots()
    # sns.histplot(
    #     diabetes_registry_df,
    #     x=DiaCols.prescription_insulin_count,
    #     hue=group,
    #     ax=ax,
    #     kde=True,
    # )
    # plt.title("Insulin Prescription Distribution")
    # plt.savefig(FIGURE_DIR / f"insulin_prescription_distribution_{group}.png")
    #
    # _, ax = plt.subplots()
    # sns.histplot(
    #     diabetes_registry_df,
    #     x=DiaCols.prescription_metformin_count,
    #     hue=group,
    #     ax=ax,
    #     kde=True,
    # )
    # plt.title("Metformin Prescription Distribution")
    # plt.savefig(FIGURE_DIR / f"metformin_prescription_distribution_{group}.png")
    #
    # _, ax = plt.subplots()
    # sns.histplot(
    #     diabetes_registry_df,
    #     x=DiaCols.prescription_other_antidiabetica_count,
    #     hue=group,
    #     ax=ax,
    # )
    # plt.title("Other Antidiabetica Prescription Distribution")
    # plt.savefig(
    #     FIGURE_DIR / f"other_antidiabetica_prescription_distribution_{group}.png"
    # )


def main():
    args = parse_args()
    diabetes_registry = pl.read_parquet(args.diabetes_registry)
    lab = pl.scan_parquet(args.lab)
    bmi = pl.read_parquet(args.bmi)
    grs = (
        pl.read_csv(args.t1d_grs)
        .select(
            pl.col("IID").alias(OralCohortCols.oral_person_id),
            pl.col("t1dgrs2-luckett25_total").alias("T1DGRS"),
        )
        .join(
            pl.read_csv(args.t2d_grs_suzuki).select(
                pl.col("IID").alias(OralCohortCols.oral_person_id),
                pl.col("t2dp-suzuki24-eur_total").alias("T2DGRS_SUZUKI"),
            ),
            on=OralCohortCols.oral_person_id,
        )
        .join(
            pl.read_csv(args.t2d_grs_smith).select(
                pl.col("IID").alias(OralCohortCols.oral_person_id),
                pl.col("t2dp-smith24-eur_total").alias("T2DGRS_SMITH"),
            ),
            on=OralCohortCols.oral_person_id,
        )
        .join(pl.read_parquet(args.oral_mapping), on=OralCohortCols.oral_person_id)
    )

    diabetes_registry = diabetes_registry.with_columns(
        pl.when(
            pl.col(DiaCols.diabetes_type_steno_ins36m).str.starts_with("T1D")
            & pl.col(DiaCols.diabetes_type_icd_ins36m).str.starts_with("T1D")
        )
        .then(pl.lit("Both T1D"))
        .when(
            pl.col(DiaCols.diabetes_type_steno_ins36m).eq("T1D - Insulin before 30")
            & pl.col(DiaCols.diabetes_type_icd_ins36m).str.starts_with("T2D")
        )
        .then(pl.lit("Steno T1D, ICD T2D - Insulin before 30"))
        .when(
            pl.col(DiaCols.diabetes_type_steno_ins36m).str.starts_with("T1D")
            & pl.col(DiaCols.diabetes_type_icd_ins36m).str.starts_with("T2D")
        )
        .then(
            pl.when(
                pl.col(DiaCols.prescription_insulin_last)
                .fill_null(pl.lit(date.min))
                .gt(
                    pl.max_horizontal(
                        pl.col(DiaCols.prescription_metformin_last).fill_null(
                            pl.lit(date.min)
                        ),
                        pl.col(DiaCols.prescription_other_antidiabetica_last).fill_null(
                            pl.lit(date.min)
                        ),
                    ).add(pl.duration(days=365))
                )
            )
            .then(pl.lit("Steno T1D, ICD T2D - predominant insulin"))
            .otherwise(pl.lit("Steno T1D, ICD T2D - OHA and not glucagon"))
        )
        .when(
            pl.col(DiaCols.diabetes_type_steno_ins36m).str.starts_with("T2D")
            & pl.col(DiaCols.diabetes_type_icd_ins36m).str.starts_with("T1D")
        )
        .then(pl.lit("Steno T2D, ICD T1D"))
        .when(
            pl.col(DiaCols.diabetes_type_steno_ins36m).str.starts_with("T2D")
            & pl.col(DiaCols.diabetes_type_icd_ins36m).str.starts_with("T2D")
        )
        .then(pl.lit("Both T2D"))
        .when(pl.col(DiaCols.diabetes_type_steno_ins36m).eq("GDM"))
        .then(pl.lit("GDM"))
        .otherwise(pl.lit(None))
        .alias("type_agreement")
    )
    print("Global C-peptide")
    calculate_table1(DiaCols.diabetes_type_cpeptide, diabetes_registry, lab, bmi, grs)
    print("Global EHR golds")
    calculate_table1(
        DiaCols.diabetes_type_icd_v2_ins36m, diabetes_registry, lab, bmi, grs
    )
    print("Stratified on split")
    metadata = pl.read_parquet(GOLDS_FILE).select("person_id", "split_group")
    stratified = diabetes_registry.join(metadata, on="person_id")
    calculate_table1(
        [DiaCols.diabetes_type_icd_v2_ins36m, "split_group"],
        stratified,
        lab,
        bmi,
        grs,
    )
    preds = pl.read_parquet(PREDS_FILE).select(
        pl.col.pid.alias("person_id").cast(pl.UInt32),
        "target",
        prediction=pl.when(pl.col.probs.ge(0.5)).then(pl.lit(1)).otherwise(pl.lit(0)),
    )
    print("Prediction Stratified test set")
    prediction_stratified = stratified.join(preds, on="person_id")
    calculate_table1(["target", "prediction"], prediction_stratified, lab, bmi, grs)

    print("Overlap between the steno and cpeptide algorithms + insulin 12 months")
    _overlap(
        diabetes_registry,
        DiaCols.diabetes_type_icd_v2_ins36m,
        DiaCols.diabetes_type_cpeptide,
        ylab="ICD Algorithm V2",
        xlab="C-peptide Algorithm",
        output=os.path.join(FIGURE_DIR, "algorithm_cpeptide_overlap.pdf"),
    )


if __name__ == "__main__":
    main()
