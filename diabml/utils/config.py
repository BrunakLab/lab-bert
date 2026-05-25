from dataclasses import dataclass
from typing import Optional

from diabml.utils.typing import CodeEmbedStrategy, ValueEmbedStrategy


@dataclass
class PathConfig:
    experiment_dir: str
    save_dir: str
    tensorboard_dir: str
    pretrained_dir: Optional[str]
    model_config: str
    dataset_dir: str
    checkpoint_dir: str


@dataclass
class PretrainDataConfig:
    batch_size: int
    token_mask_probability: float
    token_random_probability: float
    token_unchanged_probability: float
    trajectory_length: int


@dataclass
class FinetuneDataConfig:
    batch_size: int
    trajectory_length: int
    train_data_frac: float


@dataclass
class EmbeddingDataConfig:
    batch_size: int
    train_data_frac: float
    embeddings: str
    genetics: str | None
    pooled: bool
    use_embeddings: bool
    code_usage: str


@dataclass
class TrainingConfig:
    patience: int
    learning_rate: int
    max_epochs: int
    max_steps: int
    warmup_steps: int
    no_train: bool = False


@dataclass
class ModelArgs:
    code_embedder: CodeEmbedStrategy
    value_embedder: ValueEmbedStrategy
    attn_lrp: bool


@dataclass
class FinetuneConfig:
    experiment_name: str
    path: PathConfig
    data: FinetuneDataConfig
    train: TrainingConfig
    model: ModelArgs


@dataclass
class EmbeddingConfig:
    experiment_name: str
    path: PathConfig
    data: EmbeddingDataConfig
    train: TrainingConfig


@dataclass
class PretrainConfig:
    experiment_name: str
    path: PathConfig
    data: PretrainDataConfig
    train: TrainingConfig
    model: ModelArgs
