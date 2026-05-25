import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import polars as pl
import torch

sys.path.append(Path(__file__).parents[2].as_posix())
from diabml.utils.codes import get_metadata
from diabml.utils.tokenizer import Tokenizer

EVENT_FILE = "events.pt"
METADATA_FILE = "indexes.pt"
LAB_TO_CAT = "data/mappings/lab_to_category.tsv"
LABTERM = "data/documentation/labterm.parquet"
ICD_COLORS = "data/documentation/icd_colors.tsv"
ATC_COLORS = "data/documentation/atc_colors.tsv"
LAB_COLORS = "data/documentation/lab_colors.tsv"
ATC_DESCRIPTIONS = "data/documentation/atc_descriptions.csv"
DIAG_DESCRIPTIONS = "data/documentation/icd10_disease_descriptions.tsv"
VALIDATION_DIR = "validation"
TRAINING_DIR = "train"
TOKENIZER_DIR = "tokenizer"
AGE_COUNTS = "metadata_age_counts.parquet"
MODALITY_COUNTS = "metadata_modality_counts.parquet"
PATIENT_DATA = "patient_metadata_plotting.parquet"


def parse_args():
    parser = ArgumentParser()

    parser.add_argument(
        "--output",
        help="Output directory for figures and summary stats",
        required=True,
    )
    parser.add_argument(
        "--overwrite", help="Overwrite current cache", action="store_true"
    )
    parser.add_argument(
        "dataset",
        help="Dataset directory that contains ",
    )

    return parser.parse_args()


def generate_counts(dataset_dir: Path, subdir: str):
    if subdir == "combined":
        train_events = torch.load(dataset_dir / TRAINING_DIR / EVENT_FILE)
        train_metadata = torch.load(dataset_dir / TRAINING_DIR / METADATA_FILE)
        val_events = torch.load(dataset_dir / VALIDATION_DIR / EVENT_FILE)
        val_metadata = torch.load(dataset_dir / VALIDATION_DIR / METADATA_FILE)
        events = torch.concat([train_events, val_events])
        patient_data = torch.concat([train_metadata, val_metadata])
    else:
        events = torch.load(dataset_dir / subdir / EVENT_FILE)
        patient_data = torch.load(dataset_dir / subdir / METADATA_FILE)

    patient_data = pl.from_numpy(
        patient_data.numpy(),
        schema=["pid", "event_start", "trajectory_end", "patient_end"],
    )
    events = (
        pl.from_numpy(events.numpy(), schema=["pid", "index", "age_days", "lab_value"])
        .select(pl.col(["pid", "index"]), pl.col("age_days").floordiv(365).alias("age"))
        .cast(pl.Int32)
    )
    metadata = get_metadata(
        icd10_descriptions=DIAG_DESCRIPTIONS,
        atc_descriptions=ATC_DESCRIPTIONS,
        npu_descriptions=LABTERM,
        lab_categories=LAB_TO_CAT,
    )

    tokenizer = Tokenizer.from_pretrained(
        (Path(dataset_dir) / TOKENIZER_DIR).as_posix()
    )
    code_map = convert_indexdict(tokenizer.to_indexdict())

    events = events.join(code_map, on="index")

    # Split and aggregate over groups to avoid memory issues (requires 600 GB)
    aggregated: list[pl.DataFrame] = []
    for chunk in events.iter_slices(events.height // 5):
        aggregated.append(
            chunk.join(metadata, on="code").group_by("modality", "chapter", "age").len()
        )

    events_chapter = (
        pl.concat(aggregated)
        .group_by("modality", "chapter", "age")
        .agg(pl.col("len").sum())
    )

    events_modality = events.group_by(["pid", "modality"]).len().drop("pid")

    return events_chapter, events_modality, patient_data


def main():
    args = parse_args()
    data_dir = Path(args.dataset)
    tokenizer = Tokenizer.from_pretrained((data_dir / TOKENIZER_DIR).as_posix())
    for subdir in [TRAINING_DIR, VALIDATION_DIR, "combined"]:
        os.makedirs(Path(args.output, subdir), exist_ok=True)
        age_counts_path = Path(args.output) / subdir / AGE_COUNTS
        modality_counts_path = Path(args.output) / subdir / MODALITY_COUNTS
        patient_data_path = Path(args.output) / subdir / PATIENT_DATA

        if (
            not age_counts_path.exists()
            or not modality_counts_path.exists()
            or args.overwrite
        ):
            age_counts, modality_counts, patient_data = generate_counts(
                data_dir, subdir
            )
            age_counts.write_parquet(age_counts_path)
            modality_counts.write_parquet(modality_counts_path)
            patient_data.write_parquet(patient_data_path)
        else:
            age_counts = pl.read_parquet(age_counts_path)
            modality_counts = pl.read_parquet(modality_counts_path)
            patient_data = pl.read_parquet(patient_data_path)
        print(f"################# {subdir} ##################")
        # Number of trajectories
        print(f"Number of trajectories:", len(patient_data))
        print(f"Number of patients:", len(patient_data.select("pid").unique()))
        print(
            f"Number of average trajectories per patient: {patient_data.group_by('pid').count().median()} Q25: {patient_data.group_by('pid').count().quantile(0.25)} Q75: {patient_data.group_by('pid').count().quantile(0.75)}"
        )
        events_per_traj = patient_data.select(
            events=pl.col("patient_end") - pl.col("event_start")
        ).get_column("events")
        print(
            f"Events per trajectory:{events_per_traj.median()} Q25: {events_per_traj.quantile(0.25)} Q75: {events_per_traj.quantile(0.75)}"
        )

        print(
            f"Number of events per modality: median: {modality_counts.group_by('modality').median()} q25: {modality_counts.group_by('modality').quantile(0.25)} q75: {modality_counts.group_by('modality').quantile(0.75)} total: {modality_counts.group_by('modality').sum()}"
        )

        print(
            "Number of features",
            {
                modality: len(vocab)
                for modality, vocab in tokenizer.modality_tokenizers.items()
            },
        )
        print(
            age_counts.filter(pl.col("modality").eq("lab"))
            .group_by("chapter")
            .sum()
            .sort("len")
        )

        atc_colors = pl.read_csv(ATC_COLORS, separator="\t")
        icd_colors = pl.read_csv(ICD_COLORS, separator="\t")
        lab_colors = pl.read_csv(LAB_COLORS, separator="\t")

        for modality, group in age_counts.to_pandas().groupby("modality"):
            colors = (
                atc_colors
                if modality == "prescription"
                else icd_colors
                if modality == "diagnosis"
                else lab_colors
            )
            pivot = group.pivot(index="age", columns="chapter", values="len").fillna(0)

            pivot.columns = [
                c.capitalize() if isinstance(c, str) else "Na" for c in pivot.columns
            ]

            if colors is not None:
                color_dict = {
                    row["description"]: row["color"] for row in colors.to_dicts()
                }
                chapter_order = colors.get_column("description").reverse().to_list()
                chapter_order = [c for c in chapter_order if c in pivot.columns]
            else:
                color_dict = None
                chapter_order = None

            if chapter_order:
                pivot = pivot.loc[:, chapter_order]

            ax = pivot.plot(
                kind="bar",
                stacked=True,
                figsize=(8, 6),
                alpha=0.75,
                width=1.0,
                legend=False,
                color=[color_dict.get(c.capitalize(), "#eeeeee") for c in pivot.columns]
                if color_dict
                else None,
            )

            ages = pivot.index.to_numpy()
            tick_ages = ages[ages % 5 == 0]

            ax.set_xticks([pivot.index.get_loc(a) for a in tick_ages])
            ax.set_xticklabels(tick_ages)
            ax.set_xlabel("Age")
            ax.set_ylabel("Number of occurrences")
            ax.set_title(f"Distribution of {modality} chapter occurrences by age")

            plt.tight_layout()
            plt.savefig(os.path.join(args.output, f"{subdir}_{modality}_agecounts.pdf"))


def convert_indexdict(index_to_events: dict):
    code_map = {"index": [], "code": [], "modality": []}
    for event in index_to_events.values():
        code_map["modality"].append(event["modality"])
        code_map["index"].append(event["token_index"])
        if event["modality"] == "lab":
            code_map["code"].append(
                ";".join(event["code"].split(";")[:2])
            )  # system;komponent
        elif event["modality"] == "diagnosis":
            code_map["code"].append(event["token"])
        else:
            code_map["code"].append(event["token"])
    return pl.from_dict(code_map).with_columns(pl.col("index").cast(pl.Int32))


if __name__ == "__main__":
    main()
