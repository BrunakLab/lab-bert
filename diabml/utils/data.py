from logging import getLogger
from typing import Optional

import polars as pl

from diabml.utils.tokenizer import UNK_TOKEN, Tokenizer
from diabml.utils.typing import (
    DataInputCols,
    FinetuneMetadataCols,
    MetadataCols,
    Modality,
    SplitGroup,
)

logger = getLogger(__name__)


def load_pretrain_data(
    metadata_path: str,
    tokenizer: Tokenizer,
    split: SplitGroup,
    diagnosis_path: Optional[str] = None,
    prescription_path: Optional[str] = None,
    lab_path: Optional[str] = None,
) -> pl.DataFrame:
    if split == SplitGroup.TEST:
        raise RuntimeError("Splitgroup for pretraining cannot be test")
    data = _tokenize_and_concat_data(
        diagnosis_path=diagnosis_path,
        prescription_path=prescription_path,
        lab_path=lab_path,
        tokenizer=tokenizer,
    )
    logger.info(f"Processed {split} Pretraining Data")

    metadata = pl.read_parquet(metadata_path)
    pids = metadata.filter(pl.col(MetadataCols.split_group).eq(split)).get_column(
        MetadataCols.person_id
    )
    return data.filter(
        pl.col(DataInputCols.person_id).is_in(pids)
        & pl.col(DataInputCols.days_from_birth).ge(0)
    ).collect()


def load_finetune_data(
    metadata_path: str,
    tokenizer: Tokenizer,
    split: SplitGroup,
    diagnosis_path: Optional[str] = None,
    prescription_path: Optional[str] = None,
    lab_path: Optional[str] = None,
    extend_trajectory=0,
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    data = _tokenize_and_concat_data(
        diagnosis_path=diagnosis_path,
        prescription_path=prescription_path,
        lab_path=lab_path,
        tokenizer=tokenizer,
    )
    metadata = pl.read_parquet(metadata_path)
    split_metadata = metadata.filter(
        pl.col(FinetuneMetadataCols.split_group).eq(split)
        & pl.col(FinetuneMetadataCols.diagnosis_date).dt.year().ge(2014)
    )

    if len(split_metadata) == 0:
        return None

    split_data = data.collect().join(
        split_metadata.select(
            FinetuneMetadataCols.person_id, FinetuneMetadataCols.diagnosis_age_days
        ),
        on=DataInputCols.person_id,
    )
    split_data = split_data.filter(
        pl.col(DataInputCols.days_from_birth).lt(
            pl.col(FinetuneMetadataCols.diagnosis_age_days) + extend_trajectory
        )
        & pl.col(DataInputCols.days_from_birth).ge(0)
    ).drop(FinetuneMetadataCols.diagnosis_age_days)

    # if genetics_path:
    #     genetics = (
    #         pl.read_csv(genetics_path)
    #         .with_columns(pl.col(DataInputCols.person_id).cast(pl.UInt32))
    #         .select(pl.all().exclude("^*_total$", "HLA_type"))
    #     )
    #
    #     train_pids = metadata.filter(
    #         pl.col(FinetuneMetadataCols.split_group).eq(SplitGroup.TRAIN)
    #     ).get_column(FinetuneMetadataCols.person_id)
    #
    #     train_genetics = genetics.filter(
    #         pl.col(FinetuneMetadataCols.person_id).is_in(train_pids)
    #     )
    #
    #     split_genetics = genetics.filter(
    #         pl.col(FinetuneMetadataCols.person_id).is_in(
    #             split_metadata.get_column(FinetuneMetadataCols.person_id)
    #         )
    #     )
    #
    #     cols = split_genetics.select(
    #         pl.all().exclude(FinetuneMetadataCols.person_id)
    #     ).columns
    #
    #     for col in cols:
    #         max_: int | None = train_genetics.get_column(col).max()  # pyright: ignore
    #         min_: int | None = train_genetics.get_column(col).min()  # pyright: ignore
    #         if max_ is None or min_ is None:
    #             raise RuntimeError(f"Could not calculate max/min for col {col}")
    #         split_genetics = split_genetics.with_columns(
    #             ((pl.col(col) - min_) / (max_ - min_)).alias(col)
    #         )
    #
    #     genetic_pids = split_genetics.get_column(FinetuneMetadataCols.person_id)
    #     split_data = split_data.filter(
    #         pl.col(DataInputCols.person_id).is_in(genetic_pids)
    #     )
    #     split_metadata = metadata.filter(
    #         pl.col(FinetuneMetadataCols.person_id).is_in(genetic_pids)
    #     )
    #
    # else:
    #     split_genetics = None
    #
    logger.info(f"Processed {split} Finetune Data")
    return (
        split_data,
        split_metadata.select(
            FinetuneMetadataCols.person_id, FinetuneMetadataCols.label
        ),
    )


def _tokenize_and_concat_data(
    tokenizer: Tokenizer,
    diagnosis_path: str | None,
    prescription_path: str | None,
    lab_path: str | None,
) -> pl.LazyFrame:
    data_list: list[pl.LazyFrame] = []
    default = tokenizer.get(UNK_TOKEN)
    if diagnosis_path:
        logger.info("Adding diagnosis data to dataset")
        diagnosis = pl.scan_parquet(diagnosis_path)
        diagnosis = tokenizer.tokenize(
            diagnosis, modality=Modality.DIAGNOSIS, default=default
        )
        diagnosis = diagnosis.select(
            DataInputCols.person_id,
            tokenizer.modality_tokenizers[Modality.DIAGNOSIS].INDEX_COLUMN,
            DataInputCols.days_from_birth,
        )
        diagnosis = diagnosis.with_columns(
            pl.lit(float("nan"), dtype=pl.Float32).alias(DataInputCols.val)
        )
        data_list.append(diagnosis)

    if prescription_path:
        logger.info("Adding prescription data to dataset")
        prescription = pl.scan_parquet(prescription_path)
        prescription = tokenizer.tokenize(
            prescription, modality=Modality.PRESCRIPTION, default=default
        )
        prescription = prescription.select(
            DataInputCols.person_id,
            tokenizer.modality_tokenizers[Modality.PRESCRIPTION].INDEX_COLUMN,
            DataInputCols.days_from_birth,
        )
        prescription = prescription.with_columns(
            pl.lit(float("nan"), dtype=pl.Float32).alias(DataInputCols.val)
        )
        data_list.append(prescription)

    if lab_path:
        logger.info("Adding lab data to dataset")
        lab = pl.scan_parquet(lab_path)
        lab = tokenizer.tokenize(lab, modality=Modality.LAB, default=default)
        data_list.append(
            lab.select(
                DataInputCols.person_id,
                tokenizer.modality_tokenizers[Modality.LAB].INDEX_COLUMN,
                DataInputCols.days_from_birth,
                DataInputCols.val,
            )
        )
    data = pl.concat(data_list)

    return data
