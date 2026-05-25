from argparse import ArgumentParser

import prsedm

# T1D GRS: t1dgrs2-luckett25
# T2D GRS: t2dp-suzuki24-ma


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--vcf", required=True, help="Path to vcf files")
    parser.add_argument("--norm", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    prsedm.gen_dm(vcf=args.vcf, col="GT", prsflags="GRS2")


if __name__ == "__main__":
    main()
