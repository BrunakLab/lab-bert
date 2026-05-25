import json
import os
from functools import partial
from typing import Optional, cast

import lxt.efficient.models.bert as lxt_bert
import lxt.modules as lm
import torch
import torch.nn.functional as F
from flash_attn.models.bert import BertEncoder
from torch import Tensor, nn
from transformers import BertConfig, PreTrainedModel

from diabml.models.code_embedding import (
    VALUE_FLAG_CLASSES,
    CodeEmbedStrategy,
    Embedder,
    ValueEmbedStrategy,
)
from diabml.models.positional_embedding import PositionalEmbedding
from diabml.utils.typing import (
    EmbeddingBatch,
    MLMOutput,
    TrajectoryBatch,
)

CONFIG_FILE = "config.json"
MODEL_FILE = "model.pt"


class EhrConfig(BertConfig):
    model_type = "registry"

    def __init__(
        self,
        num_positional_bands: int = 6,
        num_classes: int = 1,
        num_layers_genetics: int = 1,
        hidden_size_genetics: int = 12,
        use_flash_attn: bool = True,
        classifier_dropout: float = 0.2,
        value_strategy: ValueEmbedStrategy = "continuous",
        code_strategy: CodeEmbedStrategy = "embed",
        **kwargs,
    ):
        self.num_positional_bands = num_positional_bands
        self.num_classes = num_classes
        self.num_layers_genetics = num_layers_genetics
        self.hidden_size_genetics = hidden_size_genetics
        self.use_flash_attn = use_flash_attn
        self.classifier_dropout = classifier_dropout
        self.value_strategy: ValueEmbedStrategy = value_strategy
        self.code_strategy: CodeEmbedStrategy = code_strategy

        super().__init__(**kwargs)

    @classmethod
    def from_json_file(cls, json_file) -> "EhrConfig":
        return cast(
            EhrConfig,
            super(EhrConfig, cls).from_json_file(json_file=json_file),
        )


class EhrPreTrainedModel(PreTrainedModel):
    config_class = EhrConfig


class EhrEmbeddings(nn.Module):
    def __init__(self, config: EhrConfig):
        super().__init__()
        self.config = config
        self.embedder = Embedder(
            vocab_size=config.vocab_size,
            d_model=config.hidden_size,
            padding_idx=config.pad_token_id or 0,
            value_strategy=config.value_strategy,
            code_strategy=config.code_strategy,
        )
        self.positional_embedder = PositionalEmbedding(
            nbands=config.num_positional_bands, d_model=config.hidden_size
        )

    def forward(
        self,
        codes: torch.Tensor,
        lab_values: torch.Tensor,
        timestamps: torch.Tensor,
        ages: torch.Tensor,
    ):
        embedding = self.embedder(codes, lab_values)
        positional = self.positional_embedder(time=timestamps, age_years=ages)
        return embedding + positional


class EhrModel(EhrPreTrainedModel):
    def __init__(self, config: EhrConfig):
        super().__init__(config)
        print(config)
        self.config = config
        self.embeddings = EhrEmbeddings(config)
        self.encoder = BertEncoder(config)

    def forward(
        self,
        codes: torch.Tensor | None,
        lab_values: torch.Tensor | None,
        timestamps: torch.Tensor | None,
        ages: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        input_embeddings: torch.Tensor | None = None,
    ):
        if input_embeddings is None:
            if (
                codes is None
                or lab_values is None
                or timestamps is None
                or ages is None
            ):
                raise RuntimeError()

            input_embeddings = self.embeddings(
                codes=codes, lab_values=lab_values, timestamps=timestamps, ages=ages
            )
        encoding = self.encoder(input_embeddings, key_padding_mask=attention_mask)

        return encoding


class EhrModelForExtract(EhrPreTrainedModel):
    def __init__(self, config: EhrConfig):
        super().__init__(config)
        self.config = config
        self.registry_model = EhrModel(config)

    def forward(
        self,
        codes: torch.Tensor | None,
        lab_values: torch.Tensor | None,
        timestamps: torch.Tensor | None,
        ages: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ):
        encoding = self.registry_model(
            codes=codes,
            lab_values=lab_values,
            timestamps=timestamps,
            ages=ages,
            attention_mask=attention_mask,
        )
        if attention_mask == None:
            return encoding.mean(dim=1)

        encoding = encoding.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
        norm = (attention_mask).sum(dim=1, keepdim=True)

        return {
            "encoding": encoding,
            "pooled": encoding.sum(dim=1) / norm,
        }


class EhrModelForPretrain(EhrPreTrainedModel):
    def __init__(self, config: EhrConfig):
        """Model for prediction of Masked Language Modelling and Next Trajectory Prediction.
        Predicting whether the two shown patient trajectories come from the same patient."""
        super().__init__(config)
        self.registry_model = EhrModel(config)
        self.mlm = nn.Linear(config.hidden_size, config.vocab_size)
        if config.value_strategy == "continuous":
            value_output = 1
        else:
            value_output = VALUE_FLAG_CLASSES

        self.value_predictor = nn.Linear(config.hidden_size, value_output)
        self.config = config

    def forward(
        self,
        codes: torch.Tensor | None,
        lab_values: torch.Tensor | None,
        timestamps: torch.Tensor | None,
        ages: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ):
        x = self.registry_model(
            codes=codes,
            lab_values=lab_values,
            timestamps=timestamps,
            ages=ages,
            attention_mask=attention_mask,
        )
        mlm: Tensor = self.mlm(x)
        val = F.sigmoid(self.value_predictor(x))

        result: MLMOutput = {
            "mlm": mlm,
            "encoding": x,
            "val": val,
        }

        return result


class EhrModelForClassification(EhrPreTrainedModel):
    def __init__(self, config: EhrConfig):
        super().__init__(config)
        self.registry_model = EhrModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_classes)

    def forward(
        self,
        codes: torch.Tensor | None,
        lab_values: torch.Tensor | None,
        timestamps: torch.Tensor | None,
        ages: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        input_embeddings: torch.Tensor | None = None,
    ):
        x = self.registry_model(
            codes=codes,
            lab_values=lab_values,
            timestamps=timestamps,
            ages=ages,
            attention_mask=attention_mask,
            input_embeddings=input_embeddings,
        )
        x = masked_pooling(x, attention_mask)
        x = self.dropout(x)
        return self.classifier(x)


class EhrAttnLRPModel(EhrPreTrainedModel):
    """Models using the AttnLRP model implementation (https://proceedings.mlr.press/v235/achtibat24a.html)"""

    def __init__(self, config: EhrConfig):
        super().__init__(config)
        print(config)
        self.config = config
        self.embeddings = EhrEmbeddings(config)
        self.encoder = lxt_bert.BertEncoder(config)

    def forward(
        self,
        codes: torch.Tensor | None,
        lab_values: torch.Tensor | None,
        timestamps: torch.Tensor | None,
        ages: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
        input_embeddings: torch.Tensor | None = None,
    ):
        if input_embeddings is None:
            if (
                codes is None
                or lab_values is None
                or timestamps is None
                or ages is None
            ):
                raise RuntimeError()
            input_embeddings = self.embeddings(
                codes=codes, lab_values=lab_values, timestamps=timestamps, ages=ages
            )
        if attention_mask is not None:
            mask = attention_mask[:, None, None, :]
            mask = mask.to(dtype=input_embeddings.dtype)
            mask = (1.0 - mask) * -10000000.0
        else:
            mask = None
        encoding = self.encoder(input_embeddings, attention_mask=mask)

        return encoding.last_hidden_state


class EhrAttnLRPModelForPretrain(EhrPreTrainedModel):
    def __init__(self, config: EhrConfig):
        super().__init__(config)
        self.registry_model = EhrAttnLRPModel(config)
        self.mlm = nn.Linear(config.hidden_size, config.vocab_size)
        if config.value_strategy == "continuous":
            value_output = 1
        else:
            value_output = VALUE_FLAG_CLASSES

        self.value_predictor = nn.Linear(config.hidden_size, value_output)
        self.config = config

    def forward(
        self,
        codes: torch.Tensor | None,
        lab_values: torch.Tensor | None,
        timestamps: torch.Tensor | None,
        ages: torch.Tensor | None,
        attention_mask: torch.Tensor | None,
    ):
        x = self.registry_model(
            codes=codes,
            lab_values=lab_values,
            timestamps=timestamps,
            ages=ages,
            attention_mask=attention_mask,
        )
        mlm: Tensor = self.mlm(x)
        val = F.sigmoid(self.value_predictor(x))

        result: MLMOutput = {
            "mlm": mlm,
            "encoding": x,
            "val": val,
        }

        return result


class EhrAttnLRPModelForClassification(EhrPreTrainedModel):
    def __init__(self, config: EhrConfig):
        super().__init__(config)
        self.registry_model = EhrAttnLRPModel(config)
        self.dropout = nn.Dropout(config.classifier_dropout)
        self.classifier = lm.LinearEpsilon(config.hidden_size, config.num_classes)

    def forward(
        self,
        codes: torch.Tensor | None = None,
        lab_values: torch.Tensor | None = None,
        timestamps: torch.Tensor | None = None,
        ages: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        input_embeddings: torch.Tensor | None = None,
    ):
        x = self.registry_model(
            codes=codes,
            lab_values=lab_values,
            timestamps=timestamps,
            ages=ages,
            attention_mask=attention_mask,
            input_embeddings=input_embeddings,
        )
        x = masked_pooling(x, attention_mask)
        x = self.dropout(x)
        return self.classifier(x)


class DownstreamConfig:
    def __init__(
        self,
        embedding_dim: int,
        vocab_size: int,
        use_embeddings: bool,
        code_usage: str | None,
        dropout: float = 0.2,
        genetic_features=0,
    ):
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.use_embeddings = use_embeddings
        self.code_usage = code_usage
        self.dropout = dropout
        self.genetic_features = genetic_features
        if not self.code_usage and not self.use_embeddings:
            raise RuntimeError("Either use_codes or use_embedding must be enabled")

    @classmethod
    def from_pretrained(cls, directory: str, **kwargs):
        config_args = json.load(open(os.path.join(directory, CONFIG_FILE), "r"))
        for arg, v in kwargs.items():
            config_args[arg] = v
        return cls(**config_args)

    def save_pretrained(self, directory: str):
        json.dump(self.__dict__, open(os.path.join(directory, CONFIG_FILE), "w"))


class DownstreamClassifier(nn.Module):
    def __init__(
        self,
        config: DownstreamConfig,
    ) -> None:
        self.config = config
        super().__init__()
        self.input_dim = self.config.embedding_dim if self.config.use_embeddings else 0
        self.input_dim += self.config.genetic_features
        if self.config.code_usage == "one_hot":
            self.code_embedder = partial(F.one_hot, num_classes=self.config.vocab_size)
            self.input_dim += self.config.vocab_size
        elif self.config.code_usage == "embed":
            self.input_dim += self.config.embedding_dim
            self.code_embedder = nn.Embedding(
                self.config.vocab_size, self.config.embedding_dim, padding_idx=0
            )
        else:
            self.code_embedder = None
        self.layer_norm = nn.LayerNorm(self.input_dim)

    def save_pretrained(self, dir: str):
        os.makedirs(dir, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(dir, MODEL_FILE))
        self.config.save_pretrained(dir)

    @classmethod
    def from_pretrained(
        cls, dir: str, genetic_features: int, **kwargs
    ) -> "DownstreamClassifier":
        config = DownstreamConfig.from_pretrained(directory=dir, **kwargs)
        state_dict = torch.load(os.path.join(dir, MODEL_FILE))
        old_genetics_features = config.genetic_features
        config.genetic_features = genetic_features
        model = cls(config)
        if old_genetics_features != genetic_features:
            filtered_state_dict = {
                k: v for k, v in state_dict.items() if not k.startswith("linear")
            }
            model.load_state_dict(filtered_state_dict, strict=False)
            nn.init.xavier_uniform_(model.linear.weight)
            print(
                "Initialized model from a model trained without genetics and reinitialzied final linear layer"
            )
        else:
            model.load_state_dict(state_dict)
        return model

    def forward(self, trained_embedding: torch.Tensor, codes: torch.Tensor):
        if not self.code_embedder:
            return self._forward(trained_embedding)

        embedding = self.code_embedder(codes.to(dtype=torch.long))

        if self.config.code_usage == "one_hot":
            embedding = embedding.to(dtype=torch.float32)

        # Pool and normalize in case of linear classifier
        if isinstance(self, LinearDownstreamClassifier):
            if self.config.code_usage == "one_hot":
                embedding = embedding.max(dim=1).values
            else:
                embedding = embedding.sum(dim=1)

            embedding[:, 0] = 0  # Remove padding
            concat_dim = 1
        else:
            concat_dim = 2

        if self.config.use_embeddings:
            embedding = torch.concat([embedding, trained_embedding], dim=concat_dim)

        embedding = self.layer_norm(embedding)
        return self._forward(embedding)

    def _forward(self, embedding: torch.Tensor):
        raise NotImplementedError()


class LinearDownstreamClassifier(DownstreamClassifier):
    def __init__(self, config: DownstreamConfig) -> None:
        super().__init__(config)
        self.linear = nn.Linear(self.input_dim, 1)
        self.dropout = nn.Dropout(self.config.dropout)

    def _forward(self, embedding: torch.Tensor):
        return self.linear(self.dropout(embedding))


class RecurrentDownstreamClassifier(DownstreamClassifier):
    def __init__(self, config: DownstreamConfig) -> None:
        super().__init__(config=config)
        self.dropout = nn.Dropout(self.config.dropout)
        self.lstm = nn.LSTM(
            input_size=self.input_dim,
            hidden_size=self.input_dim // 2,
            num_layers=1,
            batch_first=True,
        )
        self.linear = nn.Linear(self.input_dim // 2, 1)

    def _forward(self, embedding):
        embedding = self.dropout(embedding)
        # grab the output of last hidden state
        encoding = self.lstm(embedding)[1][0].squeeze()
        return self.linear(encoding)


def masked_pooling(encoding: Tensor, attention_mask: Optional[Tensor]) -> Tensor:
    """Mask is false for padding and true for positions that should be attended to"""
    if attention_mask == None:
        return encoding.mean(dim=1)

    encoding = encoding.masked_fill(~attention_mask.unsqueeze(-1), 0.0)
    norm = (attention_mask).sum(dim=1, keepdim=True)
    return encoding.sum(dim=1) / norm
