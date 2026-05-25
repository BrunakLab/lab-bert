from argparse import ArgumentParser
from datetime import datetime

import hail as hl
import prsedm


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--bgen", required=True)
    parser.add_argument("--score", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


# T1D GRS: t1dgrs2-luckett25
# T2D GRS: t2dp-suzuki24-eur
# T2D GRS: t2dp-smith24-eur


contig_recoding = {f"{i}": f"chr{i}" for i in list(range(1, 23)) + ["X"]}

entry_fields = ["GT", "GP"]


def main():
    args = parse_args()

    df = prsedm.get_snp_db(args.score)
    df = df.drop_duplicates().reset_index(drop=True)

    # Build a list of variant positions to extract
    pos_col = "position_hg38"  # change to hg19 if required
    variantIntervals = [
        f"chr{row['contig_id'].replace('chr', '')}:{row[pos_col]}-{row[pos_col] + 1}"
        for _, row in df.iterrows()
    ]
    print(f"Number of unique variants to extract: {len(variantIntervals)}")
    print(variantIntervals[0])
    print(df)

    index_map = {args.bgen: args.index}

    temp_dir = "/tmp"
    hl.init(
        idempotent=True,
        tmp_dir=temp_dir,
        local_tmpdir=temp_dir,
    )
    hl.default_reference("GRCh38")

    print(f"Indexing {args.bgen}...")
    hl.index_bgen(
        args.bgen,
        index_file_map=index_map,
        contig_recoding=contig_recoding,
    )
    print(f"Importing {args.bgen} into Hail...")
    mt = hl.import_bgen(
        args.bgen,
        sample_file=args.sample,
        index_file_map=index_map,
        entry_fields=entry_fields,
    )
    print(f"{args.bgen} imported successfully.")

    # Chunk up the regions incase there are too many variants requested
    print("Retrieve chunks from VDS and densify...")
    chunk_size = 1000
    chunked_intervals = [
        variantIntervals[i : i + chunk_size]
        for i in range(0, len(variantIntervals), chunk_size)
    ]
    mt_subsets = []
    for i, chunk in enumerate(chunked_intervals):
        print(f"Processing chunk: {i + 1}")
        bgen_filtered = hl.filter_intervals(
            mt, [hl.parse_locus_interval(x) for x in chunk]
        )
        bgen_filtered = hl.split_multi_hts(bgen_filtered)
        mt_subsets.append(bgen_filtered)

    # Combine chunks
    print("Combining retrieved chunks...")
    if mt_subsets:
        combined_mt = mt_subsets[0]
        for mt_n in mt_subsets[1:]:
            combined_mt = combined_mt.union_rows(mt_n)

        # Process the merged data
        print("Processing merged MT...")
        combined_mt = hl.variant_qc(combined_mt)
        combined_mt = combined_mt.annotate_rows(
            info=hl.struct(AF=combined_mt.variant_qc.AF)
        )

        # Export to VCF
        print("Exporting to VCF...")
        start = datetime.now()
        hl.export_vcf(combined_mt, args.output)
        print(f"Export took {(datetime.now() - start).total_seconds():.2f} seconds")
    else:
        print("No MatrixTables were imported; nothing to combine.")


if __name__ == "__main__":
    main()
