import argparse
import json
import os.path as p
import warnings
from dataclasses import fields
from logging import getLogger
from typing import List, Optional

from diabml.utils import config

logger = getLogger(__name__)


def parse_finetune_args() -> config.FinetuneConfig:
    argv, config_parser = extend_argv_from_config_file()

    parser = argparse.ArgumentParser(
        "Finetune",
        parents=[config_parser],
    )
    add_common_train_args(parser)

    parser.add_argument(
        "--train-data-frac",
        type=float,
        help="Fraction of training data to use 0-1 (default to 1)",
        default=1,
    )
    args = parser.parse_args(argv)
    args = validate_common_arguments(args)

    return config.FinetuneConfig(
        experiment_name=args.experiment_name,
        path=_config_from_args(args, config.PathConfig),
        data=_config_from_args(args, config.FinetuneDataConfig),
        train=_config_from_args(args, config.TrainingConfig),
        model=_config_from_args(args, config.ModelArgs),
    )


def parse_embedding_args() -> config.EmbeddingConfig:
    argv, config_parser = extend_argv_from_config_file()

    parser = argparse.ArgumentParser(
        "Downstream Embedding predictor",
        parents=[config_parser],
    )
    add_common_train_args(parser)

    parser.add_argument(
        "--use-embeddings",
        action="store_true",
        help="Whether to use pretrained embeddings in the embedding or not",
    )
    parser.add_argument(
        "--code-usage",
        help="Whether to use codes in the embedding or not",
        choices=["one_hot", "embed", None],
    )
    parser.add_argument(
        "--embeddings",
        type=str,
        help="Path to embedding directory",
    )
    parser.add_argument(
        "--genetics",
        type=str,
        help="Path to genetics file",
    )
    parser.add_argument(
        "--train-data-frac",
        type=float,
        help="Fraction of training data to use 0-1 (default to 1)",
        default=1,
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Use the pooled embeddings instead of longitudinal embeddings",
    )
    parser.add_argument("--no-train", action="store_true", help="dont_train")
    args = parser.parse_args(argv)
    args = validate_common_arguments(args)

    return config.EmbeddingConfig(
        experiment_name=args.experiment_name,
        path=_config_from_args(args, config.PathConfig),
        data=_config_from_args(args, config.EmbeddingDataConfig),
        train=_config_from_args(args, config.TrainingConfig),
    )


def parse_pretrain_args() -> config.PretrainConfig:
    argv, config_parser = extend_argv_from_config_file()

    parser = argparse.ArgumentParser(
        "Pretraining",
        parents=[config_parser],
    )
    add_common_train_args(parser)

    # Pretrain Arguments
    parser.add_argument(
        "--token-mask-probability",
        type=float,
        help="Probability of masking token for masked language modelling",
        default=0.15,
    )
    parser.add_argument(
        "--token-random-probability",
        type=float,
        help="Probability of corrupting input of a masked token to a random token.",
        default=0.10,
    )
    parser.add_argument(
        "--token-unchanged-probability",
        type=float,
        help="Probability of not masking the input of a masked token.",
        default=0.10,
    )

    args = parser.parse_args(argv)
    args = validate_common_arguments(args)

    if args.token_unchanged_probability + args.token_random_probability > 1:
        raise RuntimeError(
            "Unchanged and Random token probabilities cannot exceed 1. But should probably be much lower to also have masked tokens"
        )
    if args.pretrained_dir and args.model_config:
        raise RuntimeError(
            "Cannot specify both model checkpoint and a model configuration"
        )

    return config.PretrainConfig(
        experiment_name=args.experiment_name,
        path=_config_from_args(args, config.PathConfig),
        data=_config_from_args(args, config.PretrainDataConfig),
        train=_config_from_args(args, config.TrainingConfig),
        model=_config_from_args(args, config.ModelArgs),
    )


def add_common_train_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    # Training Arguments
    parser.add_argument(
        "--patience",
        type=int,
        default=3,
        help="Number of epochs to keep training while validation error is not improving",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=1000,
        help="Maximum number of epochs to train.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=-1,
        help="Maximum number of steps to train.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning Rate",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=50000,
        help="Maximum number of epochs to train.",
    )

    # Experiment Arguments
    parser.add_argument(
        "--experiment-name",
        required=True,
        help="Name of experiment files",
    )
    parser.add_argument(
        "--save-dir",
        default="outputs",
        help="Path for where to create experiment directory",
    )
    parser.add_argument(
        "--tensorboard-dir",
        help="Path for where to store tensorboard log files",
        default=None,
    )
    parser.add_argument(
        "--pretrained-dir",
        help="Load a pretrained model to continue training.",
        default=None,
    )
    parser.add_argument(
        "--model-config",
        help="Path to model configuration json file. Not required with --mode-checkpoint",
        default=None,
    )
    parser.add_argument(
        "--dataset-dir",
        help="Tensor dataset to use as dataset.",
        required=True,
    )

    parser.add_argument(
        "--checkpoint-dir",
        help="Directory to use for evaulation",
        choices=["final", "best"],
        default="final",
    )

    # Data Arguments
    parser.add_argument(
        "--batch-size",
        type=int,
        help="Size of batches per device",
        default=64,
    )

    parser.add_argument(
        "--trajectory-length",
        type=int,
        help="The max number of events in a trajectory. A longer trajectory will be truncated randomly. Shorter trajectories will be padded.",
        default=512,
    )
    parser.add_argument(
        "--code-embedder",
        help="The code embedder module to use. none means ignore, embed is an nn.Embedding layer",
        choices=["none", "embed"],
        default="embed",
    )
    parser.add_argument(
        "--value-embedder",
        help="The value embedder module to use. none means ignore, flag is an nn.Embedding layer, and continous is a projection onto the code embeddings.",
        choices=["none", "flag", "continuous"],
        default="continuous",
    )
    parser.add_argument(
        "--attn-lrp",
        help="Use the attention LRP implementation over flashattention",
        action="store_true",
    )
    return parser


def validate_common_arguments(args: argparse.Namespace):
    args.experiment_dir = p.join(args.save_dir, args.experiment_name)
    if p.exists(args.experiment_dir):
        warnings.warn("Experiment directory already exists.")

    if not args.tensorboard_dir:
        args.tensorboard_dir = p.join(args.save_dir, "tensorboard")
    args.tensorboard_dir = p.join(args.tensorboard_dir, args.experiment_name)

    return args


def _config_from_args(args: argparse.Namespace, cls):
    field_names = {f.name for f in fields(cls)}
    relevant_args = {k: v for k, v in vars(args).items() if k in field_names}
    return cls(**relevant_args)


def extend_argv_from_config_file(
    argv: Optional[List[str]] = None,
) -> tuple[List[str], argparse.ArgumentParser]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(f"--config", type=str, help="Path to JSON config file")

    config_args, argv = parser.parse_known_args(argv)

    config_file = getattr(config_args, "config", None)
    if config_file:
        file_args = dict_to_argv(json.load(open(config_file, "r")))
        argv = merge_argv(file_args, argv)

    return argv, parser


def merge_argv(config_argv: list[str], real_argv: list[str]) -> list[str]:
    # Collect which flags the real argv already supplies
    supplied_flags = {arg for arg in real_argv if arg.startswith("--")}

    merged = []
    skip_next = False
    for i, arg in enumerate(config_argv):
        if skip_next:
            skip_next = False
            continue

        if arg.startswith("--") and arg in supplied_flags:
            # skip this flag + its value (if any)
            if i + 1 < len(config_argv) and not config_argv[i + 1].startswith("--"):
                skip_next = True
            continue

        merged.append(arg)

    # Append real argv at the end (they take precedence)
    merged.extend(real_argv)
    return merged


def dict_to_argv(d: dict) -> list[str]:
    argv = []
    for key, value in d.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:  # only include if True
                argv.append(flag)
        elif isinstance(value, (list, tuple)):
            for v in value:
                argv.extend([flag, str(v)])
        elif value is not None:
            argv.extend([flag, str(value)])
    return argv
