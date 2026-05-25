import polars as pl

C_PEPTIDE_TESTS = [
    "NPU18004",  # non-fasting most prevalent
    "NPU18005",  # fasting
]

GAD_TESTS = ["NPU26737", "NPU12544", "NPU29550", "NPU54727"]

DIAG_INSULIN = ["DE10", "249"]
DIAG_NON_INSULIN = ["DE11", "250"]
DIAG_OTHER = ["DE12", "DE13", "DE14"]
DIAG_PCOS = ["DE282", "61520", "61521"]
PRESCRIPTION_INSULIN = ["A10A"]
PRESCRIPTION_ANTI_DIABETICA = ["A10B"]
DIAG_GDM = ["DO24", "63474", "Y6449"]


def get_metadata(
    icd10_descriptions: str,
    atc_descriptions: str,
    npu_descriptions: str,
    lab_categories: str,
):
    diagnosis = pl.read_csv(icd10_descriptions, separator="\t")
    diagnosis = diagnosis.select(
        pl.concat_str(pl.lit("D"), pl.col("code")).alias("code"),
        pl.col.level3_description.alias("code_description"),
        pl.col("level1_num").alias("chapter").cast(pl.Utf8),
        pl.lit("diag").alias("modality"),
    ).filter(pl.col("code").str.len_chars().eq(4))
    prescription = (
        pl.read_csv(atc_descriptions)
        .select(
            pl.col("atc_code").alias("code"),
            pl.lit("prescription").alias("modality"),
            pl.col("atc_code").str.slice(0, 1).alias("join"),
            pl.col.atc_name.alias("code_description"),
        )
        .filter(pl.col("code").str.len_chars().eq(5))
    )
    pres_chapter = (
        pl.read_csv(atc_descriptions)
        .select(pl.col("atc_name").alias("chapter"), pl.col("atc_code").alias("join"))
        .filter(pl.col("join").str.len_chars().eq(1))
    )
    prescription = (
        prescription.join(pres_chapter, on="join")
        .drop("join")
        .select("code", "code_description", "chapter", "modality")
    )

    lab = pl.read_parquet(npu_descriptions).select(
        pl.concat_str(pl.col("system"), pl.col("component"), separator=";").alias(
            "code"
        ),
        pl.col("analysis_code").alias("analysiscode"),
        pl.lit("lab").alias("modality"),
    )
    lab_to_cat = (
        pl.read_csv(lab_categories, separator="\t")
        .join(lab, on="analysiscode")
        .select(
            "code",
            pl.lit(None).alias("code_description"),
            pl.col("category").alias("chapter"),
            "modality",
        )
        .unique()
    )
    return pl.concat([diagnosis, prescription, lab_to_cat])
