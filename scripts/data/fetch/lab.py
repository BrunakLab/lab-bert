import sys
from argparse import ArgumentParser
from pathlib import Path

import polars as pl
from polars import col

sys.path.append(str(Path(__file__).parents[3]))
from diabml.utils.typing import CprCols, LabCols

LAB_COLUMN_MAPPING = {
    "cpr_enc": CprCols.person_hash.value,
    "SAMPLINGDATE": LabCols.date.value,
    "ANALYSISCODE": LabCols.analysis_code.value,
    "LABORATORIUM_IDCODE": LabCols.labid.value,
    "VALUE": LabCols.val.value,
    "REFERENCEINTERVAL_UPPERLIMIT": LabCols.ref_upper.value,
    "REFERENCEINTERVAL_LOWERLIMIT": LabCols.ref_lower.value,
}
LABTERM_MAPPING = {
    "DNK/NPU kode": LabCols.analysis_code.value,
    "Komponent": LabCols.component.value,
    "System": LabCols.system.value,
    "Enhed": LabCols.unit.value,
    "Skalatype": LabCols.result_type.value,
}


def parse_args():
    parser = ArgumentParser(
        "Fetch Lab database answers for diabetic patients. Lab tests are defined in script."
    )

    parser.add_argument("--lab", help="Path to raw lab data.", required=True)
    parser.add_argument("--cpr", help="Path to the CPR parquet file", required=True)
    parser.add_argument(
        "--labterm",
        help="Csv containing components and system for codes",
        required=True,
    )

    parser.add_argument(
        "--output",
        action="store",
        help="Output path for storing the filtered lab results.",
        required=True,
    )
    return parser.parse_args()


def main():
    args = parse_args()
    labterm = (
        pl.scan_csv(
            args.labterm,
            separator=";",
        )
        .select(list(LABTERM_MAPPING.keys()))
        .rename(LABTERM_MAPPING)
    )
    lab_data = pl.scan_csv(args.lab, separator=";")

    lab_data = lab_data.rename(LAB_COLUMN_MAPPING).select(LAB_COLUMN_MAPPING.values())

    lab_data = (
        lab_data.filter(
            pl.col(LabCols.val).str.to_lowercase().str.contains("rhd").not_()
        )
        .with_columns(
            col(LabCols.val)
            .str.to_lowercase()
            .str.replace_many(["<", ">", ","], "")  # Comma is 1,000.00
            .str.replace("^pos.*", "1")
            .str.replace("forhoejet", "1")
            .str.replace("^paavist", "1")
            .str.replace("^vaekst", "1")
            .str.replace("^normal.*", "0")
            .str.replace_many(
                [
                    "ikke paavist",
                    "ingen vaekst",
                    "ej paavist",
                ],
                "0",
            )
            .str.replace("^neg.*", "-1")
            .str.replace(r"^(\d+)-\d*$", "${1}")
            .str.replace(r"^(\d+)/./.\d*$", "${1}")
            .str.strip_chars()
            .alias(LabCols.val),
            pl.when(col(LabCols.ref_lower).eq(" "))
            .then(None)
            .otherwise(col(LabCols.ref_lower))
            .str.to_lowercase()
            .str.replace_many(["<", ">", ","], "")
            .str.replace("^neg.*", "-1")
            .cast(pl.Float32)
            .alias(LabCols.ref_lower),
            pl.when(col(LabCols.ref_upper).eq(" "))
            .then(None)
            .otherwise(col(LabCols.ref_upper))
            .str.to_lowercase()
            .str.replace_many(["<", ">", ","], "")
            .str.replace("^neg.*", "-1")
            .cast(pl.Float32)
            .alias(LabCols.ref_upper),
            pl.col(LabCols.date).str.strptime(pl.Date, "%Y-%m-%d"),
        )
        .with_columns(pl.col(LabCols.val).cast(pl.Float32, strict=False))
        .filter(col(LabCols.val).is_not_null())
        .join(
            pl.scan_parquet(args.cpr).select(CprCols.person_hash, CprCols.person_id),
            on=CprCols.person_hash,
        )
        .drop(CprCols.person_hash)
    )
    lab_data.join(labterm, on=LabCols.analysis_code).filter(
        pl.col(LabCols.result_type).is_in(["Ratio", "Differential", "Logarithmic"])
        | (
            pl.col(LabCols.result_type).eq("Ordinal")
            & pl.col(LabCols.val).is_in([-1, 0, 1, 2, 3, 4, 5])
        )
    ).collect().write_parquet(args.output)


if __name__ == "__main__":
    main()
