import sys
from argparse import ArgumentParser
from datetime import date
from pathlib import Path

import polars as pl
from polars import col

sys.path.append(str(Path(__file__).parents[2]))
from diabml.utils import codes
from diabml.utils.typing import CprCols, DiaCols, LabCols, LprCols, LsrCols


def parse_args():
    parser = ArgumentParser("Diabetes Registry")
    parser.add_argument(
        "--output",
        action="store",
        required=True,
        help="Where should the output parquet file be saved",
    )
    parser.add_argument(
        "--diag-adms", action="store", help="Path to diag adms parquet file"
    )
    parser.add_argument("--lsr", action="store", help="Path to LSR parquet file")
    parser.add_argument("--cpr", action="store", help="Path to CPR parquet file")
    parser.add_argument("--lab", action="store", help="Path to LAB parquet file")
    return parser.parse_args()


def process_diag_adms(diag_adms_path: str) -> pl.LazyFrame:
    """
    Processes a diag adms file and returns the count and first and last date of the following codes as a polars df. Column names prefix in parenthesis.
    We use start of recnum as date. (LPR2)
    All code have _first, _last, and _count suffix
        - person_id
        - DE10,249 (diag_insulin)
        - DE11,250 (diag_non_insulin)
        - DE12,DE13,DE14 (diag_other)
        - DE282,616520,61521 (diag_pcos)
        - DO24,63474,Y6449 (diag_pcos)

    """

    diag_adms = pl.scan_parquet(diag_adms_path)

    diag_insulin = (
        diag_adms.filter(
            col(LprCols.diag_code).str.starts_with("DE10")
            | col(LprCols.diag_code).str.starts_with("249")
        )
        .group_by(col(LprCols.person_id))
        .agg(
            col(LprCols.contact_start_date).min().alias(DiaCols.diag_insulin_first),
            col(LprCols.contact_start_date).max().alias(DiaCols.diag_insulin_last),
            pl.len().alias(DiaCols.diag_insulin_count),
        )
    )
    diag_non_insulin = (
        diag_adms.filter(
            col(LprCols.diag_code).str.starts_with("DE11")
            | col(LprCols.diag_code).str.starts_with("250")
        )
        .group_by(col(LprCols.person_id))
        .agg(
            col(LprCols.contact_start_date).min().alias(DiaCols.diag_non_insulin_first),
            col(LprCols.contact_start_date).max().alias(DiaCols.diag_non_insulin_last),
            pl.len().alias(DiaCols.diag_non_insulin_count),
        )
    )
    diag_other = (
        diag_adms.filter(
            col(LprCols.diag_code).str.starts_with("DE12")
            | col(LprCols.diag_code).str.starts_with("DE13")
            | col(LprCols.diag_code).str.starts_with("DE14")
        )
        .group_by(col(LprCols.person_id))
        .agg(
            col(LprCols.contact_start_date).min().alias(DiaCols.diag_other_first),
            col(LprCols.contact_start_date).max().alias(DiaCols.diag_other_last),
            pl.len().alias(DiaCols.diag_other_count),
        )
    )
    diag_pcos = (
        diag_adms.filter(
            col(LprCols.diag_code).str.starts_with("DE282")
            | col(LprCols.diag_code).str.starts_with("616520")
            | col(LprCols.diag_code).str.starts_with("616521")
        )
        .group_by(col(LprCols.person_id))
        .agg(
            col(LprCols.contact_start_date).min().alias(DiaCols.diag_pcos_first),
            col(LprCols.contact_start_date).max().alias(DiaCols.diag_pcos_last),
            pl.len().alias(DiaCols.diag_pcos_count),
        )
    )
    diag_cystic_fibrosis = (
        diag_adms.filter(
            col(LprCols.diag_code).str.starts_with("DE84")
            | col(LprCols.diag_code).str.starts_with("2730")
        )
        .group_by(col(LprCols.person_id))
        .agg(
            col(LprCols.contact_start_date)
            .min()
            .alias(DiaCols.diag_cystic_fibrosis_first),
            col(LprCols.contact_start_date)
            .max()
            .alias(DiaCols.diag_cystic_fibrosis_last),
            pl.len().alias(DiaCols.diag_cystic_fibrosis_count),
        )
    )
    diag_gdm = (
        diag_adms.filter(
            col(LprCols.diag_code).str.starts_with("DO244")
            | col(LprCols.diag_code).str.starts_with("63474")
            | col(LprCols.diag_code).str.starts_with("Y6449")
        )
        .group_by(col(LprCols.person_id))
        .agg(
            col(LprCols.contact_start_date).min().alias(DiaCols.diag_gdm_first),
            col(LprCols.contact_start_date).max().alias(DiaCols.diag_gdm_last),
            pl.len().alias(DiaCols.diag_gdm_count),
        )
    )
    current = diag_insulin
    for df in [diag_non_insulin, diag_other, diag_gdm, diag_pcos, diag_cystic_fibrosis]:
        current = current.join(
            other=df, on=col(LprCols.person_id), how="full", coalesce=True
        )
    return current


def process_lsr(lsr_path: str, diag_adms_path: str, cpr_path) -> pl.LazyFrame:
    """
    Processes a prescriptions file with atc codes and returns the count and first and last date of the following codes as a polars df. Column names prefix in parenthesis.
    All code have _first, _last and _count suffix
        - person_id
        - A10A (prescription_insulin)
        - A10B (prescription_antidiabetica)
    Diag adms is needed to remove metformin codes that are most likely due to PCOS
    cpr is needed for birthday. Also for codes
    """
    lsr = pl.scan_parquet(lsr_path)
    cpr = pl.scan_parquet(cpr_path).select(CprCols.person_id, CprCols.birthdate)
    pcos_codes = (
        pl.scan_parquet(diag_adms_path)
        .filter(col(LprCols.diag_code).str.starts_with("DE282"))
        .group_by(LprCols.person_id)
        .agg(pl.col(LprCols.contact_start_date).min())
    )

    prescription_insulin = (
        lsr.filter(col(LsrCols.atc_code).str.starts_with("A10A"))
        .group_by(col(LsrCols.person_id))
        .agg(
            col(LsrCols.date).min().alias(DiaCols.prescription_insulin_first),
            col(LsrCols.date).max().alias(DiaCols.prescription_insulin_last),
            pl.len().alias(DiaCols.prescription_insulin_count),
        )
    )
    prescription_metformin = (
        lsr.filter(col(LsrCols.atc_code).eq("A10BA02"))
        .join(
            pcos_codes,
            on=LprCols.person_id,
            how="left",
        )
        .join(
            cpr,
            on=LprCols.person_id,
            how="left",
        )
        .filter(
            col(LprCols.contact_start_date).is_null()  # has not received PCOS diagnosis
            | col(LsrCols.date).is_between(
                col(LprCols.contact_start_date) - pl.duration(days=365),
                col(CprCols.birthdate) + pl.duration(days=365 * 40),
            )
        )
        .drop([CprCols.birthdate, LprCols.contact_start_date])
        .unique()
        .group_by(col(LsrCols.person_id))
        .agg(
            col(LsrCols.date).min().alias(DiaCols.prescription_metformin_first),
            col(LsrCols.date).max().alias(DiaCols.prescription_metformin_last),
            pl.len().alias(DiaCols.prescription_metformin_count),
        )
    )
    prescription_other_antidiabetica = (
        lsr.filter(
            col(LsrCols.atc_code).str.starts_with("A10B")
            & col(LsrCols.atc_code).eq("A10BA02").not_()
            & col(LsrCols.atc_code).str.starts_with("A10BJ").not_()
            & col(LsrCols.atc_code).str.starts_with("A10BK").not_()
        )
        .group_by(col(LsrCols.person_id))
        .agg(
            col(LsrCols.date)
            .min()
            .alias(DiaCols.prescription_other_antidiabetica_first),
            col(LsrCols.date)
            .max()
            .alias(DiaCols.prescription_other_antidiabetica_last),
            pl.len().alias(DiaCols.prescription_other_antidiabetica_count),
        )
    )
    prescription_glucagon = (
        lsr.filter(col(LsrCols.atc_code).str.starts_with("H04AA"))
        .group_by(col(LsrCols.person_id))
        .agg(
            col(LsrCols.date).min().alias(DiaCols.prescription_glucagon_first),
            col(LsrCols.date).max().alias(DiaCols.prescription_glucagon_last),
            pl.len().alias(DiaCols.prescription_glucagon_count),
        )
    )
    summarized_prescriptions = (
        prescription_insulin.join(
            other=prescription_other_antidiabetica,
            on=LsrCols.person_id,
            how="full",
            coalesce=True,
        )
        .join(prescription_metformin, on=LsrCols.person_id, how="full", coalesce=True)
        .join(prescription_glucagon, on=LsrCols.person_id, how="full", coalesce=True)
    )

    return summarized_prescriptions


def process_lab(lab_path: str):
    data = pl.scan_parquet(lab_path)
    c_peptide_data = data.filter(
        pl.col(LabCols.analysis_code).is_in(codes.C_PEPTIDE_TESTS)
    )

    c_peptide_all = c_peptide_data.group_by(LabCols.person_id).agg(
        pl.len().alias(DiaCols.cpeptide_all_count),
        pl.col(LabCols.date).min().alias(DiaCols.cpeptide_all_first),
        pl.col(LabCols.date).max().alias(DiaCols.cpeptide_all_last),
    )
    c_peptide_mid = (
        c_peptide_data.filter(pl.col(LabCols.val).le(600) & pl.col(LabCols.val).gt(200))
        .group_by(LabCols.person_id)
        .agg(
            pl.len().alias(DiaCols.cpeptide_mid_count),
            pl.col(LabCols.date).min().alias(DiaCols.cpeptide_mid_first),
            pl.col(LabCols.date).max().alias(DiaCols.cpeptide_mid_last),
        )
    )
    c_peptide_low = (
        c_peptide_data.filter(pl.col(LabCols.val).le(200))
        .group_by(LabCols.person_id)
        .agg(
            pl.len().alias(DiaCols.cpeptide_low_count),
            pl.col(LabCols.date).min().alias(DiaCols.cpeptide_low_first),
            pl.col(LabCols.date).max().alias(DiaCols.cpeptide_low_last),
        )
    )
    aa_data = pl.scan_parquet(lab_path).filter(
        pl.col(LabCols.analysis_code).is_in(codes.GAD_TESTS)
    )
    aa_all = aa_data.group_by(LabCols.person_id).agg(
        pl.len().alias(DiaCols.autoantibody_all_count),
        pl.col(LabCols.date).min().alias(DiaCols.autoantibody_all_first),
        pl.col(LabCols.date).max().alias(DiaCols.autoantibody_all_last),
    )
    aa_high = (
        aa_data.filter(
            pl.col(LabCols.result_type).eq("Ratio") & pl.col(LabCols.val).ge(5)
            | (pl.col(LabCols.result_type).eq("Ordinal") & pl.col(LabCols.val).eq(1))
        )
        .group_by(LabCols.person_id)
        .agg(
            pl.len().alias(DiaCols.autoantibody_high_count),
            pl.col(LabCols.date).min().alias(DiaCols.autoantibody_high_first),
            pl.col(LabCols.date).max().alias(DiaCols.autoantibody_high_last),
        )
    )
    current = c_peptide_all
    for df in [c_peptide_low, c_peptide_mid, aa_high, aa_all]:
        current = current.join(df, on=LabCols.person_id, how="full", coalesce=True)

    return current


def estimate_diabetes_diagnosis(diabetes_registry: pl.LazyFrame) -> pl.LazyFrame:
    diabetes_registry = diabetes_registry.with_columns(
        pl.when(
            pl.sum_horizontal(
                col(
                    [
                        DiaCols.diag_insulin_count,
                        DiaCols.diag_non_insulin_count,
                        DiaCols.diag_other_count,
                    ]
                )
            ).gt(0)
        )
        .then(pl.lit("ICD"))
        .when(
            col(DiaCols.sex).eq("K")
            & pl.sum_horizontal(
                col("^prescription_.*_count$").exclude(
                    DiaCols.prescription_glucagon_count,
                    DiaCols.prescription_metformin_count,
                )
            ).gt(1)
        )
        .then(pl.lit("Female Drug - no metformin"))
        .when(
            col(DiaCols.sex).eq("M")
            & pl.sum_horizontal(
                col("^prescription_.*_count$").exclude(
                    DiaCols.prescription_glucagon_count
                )
            ).gt(1)
        )
        .then(pl.lit("Male Drug"))
        .when(
            col(DiaCols.sex).eq("K")
            & pl.sum_horizontal(
                col("^prescription_.*_count$").exclude(
                    DiaCols.prescription_glucagon_count
                )
            ).gt(1)
            & pl.min_horizontal(
                col(r"^(diag|prescription)_.*_first$").exclude(
                    DiaCols.diag_pcos_first,
                    DiaCols.prescription_glucagon_first,
                )
            )
            .sub(col(DiaCols.birthdate))
            .dt.total_days()
            .floordiv(365)
            .is_between(15, 40)
            .not_()
        )
        .then(pl.lit("Female Drug"))
        .otherwise(pl.lit(None))
        .alias(DiaCols.diabetes_diagnosis_reason)
    )

    diabetes_registry = (
        diabetes_registry.with_columns(
            pl.when(pl.col(DiaCols.diabetes_diagnosis_reason).is_not_null())
            .then(
                pl.min_horizontal(
                    col(r"^(diag|prescription)_.*_first$").exclude(
                        DiaCols.diag_pcos_first,
                        DiaCols.prescription_glucagon_first,
                    )
                )
            )
            .otherwise(pl.lit(None))
            .alias(DiaCols.diabetes_date)
        )
        .with_columns(
            pl.col(DiaCols.diabetes_date)
            .sub(col(DiaCols.birthdate))
            .dt.total_days()
            .alias(DiaCols.diabetes_age_days),
        )
        .filter(
            col(DiaCols.diabetes_date).is_not_null()
            & col(DiaCols.diag_cystic_fibrosis_count).eq(0)
            & (
                col(DiaCols.diabetes_date).le(
                    col(DiaCols.diag_gdm_first) - pl.duration(days=9 * 31)
                )
                | col(DiaCols.diag_gdm_count).eq(0)
            )
        )
    )
    return diabetes_registry


def determine_diabetes_type_diagnoses_v2(
    diabetes_registry: pl.LazyFrame,
) -> pl.LazyFrame:
    """
    Determines the diabetes type according to the rules of 10.2337/dc12-0964. modified by to take into account that there has been no OHA within X months.
    """
    diabetes_registry = (
        diabetes_registry.with_columns(
            pl.when(
                col(DiaCols.diag_insulin_count).gt(col(DiaCols.diag_non_insulin_count))
                & col(DiaCols.prescription_glucagon_count).ge(1)
            )
            .then(pl.lit("T1D > 0.5 ICD codes + glucagon"))
            .when(
                col(DiaCols.diag_insulin_count).gt(col(DiaCols.diag_non_insulin_count))
                & pl.col(DiaCols.prescription_insulin_last)
                .fill_null(pl.lit(date.min))
                .gt(
                    pl.max_horizontal(
                        pl.col(DiaCols.prescription_metformin_last).fill_null(
                            pl.lit(date.min)
                        ),
                        pl.col(DiaCols.prescription_other_antidiabetica_last).fill_null(
                            pl.lit(date.min)
                        ),
                    ).add(pl.duration(days=365 // 2))
                )
            )
            .then(
                pl.lit(
                    "T1D > 0.5 ICD codes + no OHA within 12 months prior to last insulin"
                )
            )
            .otherwise(pl.lit("T2D"))
            .alias(DiaCols.diabetes_type_icd_v2_reason)
        )
        .with_columns(
            pl.when(
                col(DiaCols.diabetes_date).ge(
                    col(DiaCols.prescription_insulin_first) - pl.duration(days=365 * 3)
                )
            )
            .then(pl.col(DiaCols.diabetes_type_icd_v2_reason))
            .otherwise(pl.lit("T2D - No insulin 36 months"))
            .alias(DiaCols.diabetes_type_icd_v2_ins36m_reason)
        )
        .with_columns(
            pl.col(DiaCols.diabetes_type_icd_v2_reason)
            .str.slice(0, 3)
            .alias(DiaCols.diabetes_type_icd_v2),
            pl.col(DiaCols.diabetes_type_icd_v2_ins36m_reason)
            .str.slice(0, 3)
            .alias(DiaCols.diabetes_type_icd_v2_ins36m),
        )
    )

    return diabetes_registry


def determine_diabetes_type_diagnoses(diabetes_registry: pl.LazyFrame) -> pl.LazyFrame:
    """
    Determines the diabetes type according to the rules of 10.2337/dc12-0964.
    """
    diabetes_registry = (
        diabetes_registry.with_columns(
            pl.when(
                col(DiaCols.diag_insulin_count).gt(col(DiaCols.diag_non_insulin_count))
                & col(DiaCols.prescription_glucagon_count).ge(1)
            )
            .then(pl.lit("T1D > 0.5 ICD codes + glucagon"))
            .when(
                col(DiaCols.diag_insulin_count).gt(col(DiaCols.diag_non_insulin_count))
                & col(DiaCols.prescription_other_antidiabetica_count).eq(0)
            )
            .then(pl.lit("T1D > 0.5 ICD codes + no OHA"))
            .otherwise(pl.lit("T2D"))
            .alias(DiaCols.diabetes_type_icd_reason)
        )
        .with_columns(
            pl.when(
                col(DiaCols.diabetes_date).ge(
                    col(DiaCols.prescription_insulin_first) - pl.duration(days=365 * 3)
                )
            )
            .then(pl.col(DiaCols.diabetes_type_icd_reason))
            .otherwise(pl.lit("T2D - No insulin 36 months"))
            .alias(DiaCols.diabetes_type_icd_ins36m_reason)
        )
        .with_columns(
            pl.col(DiaCols.diabetes_type_icd_reason)
            .str.slice(0, 3)
            .alias(DiaCols.diabetes_type_icd),
            pl.col(DiaCols.diabetes_type_icd_ins36m_reason)
            .str.slice(0, 3)
            .alias(DiaCols.diabetes_type_icd_ins36m),
        )
    )

    return diabetes_registry


def determine_diabetes_type_steno(diabetes_registry: pl.LazyFrame) -> pl.LazyFrame:
    """
    Determines the diabetes type according to the rules of bendix et al.
    """

    diabetes_registry = (
        diabetes_registry.with_columns(
            pl.when(
                col(DiaCols.diabetes_date).ge(
                    col(DiaCols.diag_gdm_first) - pl.duration(days=9 * 31)
                )
            )
            .then(pl.lit("GDM"))
            .when(
                col(DiaCols.diag_insulin_count).gt(col(DiaCols.diag_non_insulin_count))
            )
            .then(pl.lit("T1D > 0.5 ICD codes"))
            .when(
                col(DiaCols.diag_insulin_count).eq(col(DiaCols.diag_non_insulin_count)),
                col(DiaCols.prescription_insulin_first)
                .sub(col(DiaCols.birthdate))
                .dt.total_days()
                .floordiv(365)
                .lt(30),
            )
            .then(pl.lit("T1D - Insulin before 30"))
            .otherwise(pl.lit("T2D - Rest"))
            .alias(DiaCols.diabetes_type_steno_reason)
        )
        .with_columns(
            pl.when(col(DiaCols.diabetes_type_steno_reason).eq("GDM"))
            .then(pl.lit("GDM"))
            .when(
                col(DiaCols.diabetes_date).ge(
                    col(DiaCols.prescription_insulin_first) - pl.duration(days=365 * 3)
                )
            )
            .then(pl.col(DiaCols.diabetes_type_steno_reason))
            .otherwise(pl.lit("T2D - No insulin 36 months"))
            .alias(DiaCols.diabetes_type_steno_ins36m_reason)
        )
        .with_columns(
            pl.col(DiaCols.diabetes_type_steno_reason)
            .str.slice(0, 3)
            .alias(DiaCols.diabetes_type_steno),
            pl.col(DiaCols.diabetes_type_steno_ins36m_reason)
            .str.slice(0, 3)
            .alias(DiaCols.diabetes_type_steno_ins36m),
        )
    )
    return diabetes_registry


def determine_diabetes_type_lab(diabetes_registry: pl.LazyFrame):
    return diabetes_registry.with_columns(
        pl.when(pl.col(DiaCols.cpeptide_low_count).ge(1))
        .then(pl.lit("T1D < 200 pM"))
        .when(pl.col(DiaCols.cpeptide_mid_count).ge(1))
        .then(pl.lit("T2D 200-600 pM"))
        .when(
            pl.col(DiaCols.diabetes_date)
            .add(pl.duration(days=365 * 3))
            .le(pl.col(DiaCols.cpeptide_all_last))
            & pl.col(DiaCols.cpeptide_low_count).eq(0)
        )
        .then(pl.lit("T2D"))
        .otherwise(pl.lit(None))
        .alias(DiaCols.diabetes_type_cpeptide_reason)
    ).with_columns(
        pl.col(DiaCols.diabetes_type_cpeptide_reason)
        .str.slice(0, 3)
        .alias(DiaCols.diabetes_type_cpeptide),
    )


def main():
    args = parse_args()
    diagnoses = process_diag_adms(args.diag_adms)
    prescriptions = process_lsr(args.lsr, args.diag_adms, args.cpr)
    lab = process_lab(args.lab)
    cpr = pl.scan_parquet(args.cpr).select(
        pl.col([CprCols.person_id, CprCols.birthdate, CprCols.sex])
    )
    diabetes_registry = (
        cpr.join(other=diagnoses, on=DiaCols.person_id, how="left", coalesce=True)
        .join(other=prescriptions, on=DiaCols.person_id, how="left", coalesce=True)
        .join(other=lab, on=DiaCols.person_id, how="left", coalesce=True)
        .with_columns(pl.col("^.*_count$").fill_null(0))
    )

    diabetes_registry = estimate_diabetes_diagnosis(diabetes_registry)
    diabetes_registry = determine_diabetes_type_steno(diabetes_registry)
    diabetes_registry = determine_diabetes_type_diagnoses(diabetes_registry)
    diabetes_registry = determine_diabetes_type_diagnoses_v2(diabetes_registry)
    diabetes_registry = determine_diabetes_type_lab(diabetes_registry)

    diabetes_registry.collect().write_parquet(args.output)


if __name__ == "__main__":
    main()
