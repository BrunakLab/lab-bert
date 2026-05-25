import enum
import json
import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from logging import getLogger
from os import path
from typing import Optional

import polars as pl

from diabml.utils.typing import DataInputCols, Event, Modality, PathLike, TokenizerType

VOCAB_FILE = "vocabulary.json"
VOCAB_CONFIG_FILE = "vocabulary_config.json"

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
MASK_TOKEN = "<MASK>"

logger = getLogger(__name__)


@dataclass
class TokenizerConfig:
    diagnosis_min_events: int
    diagnosis_token_level: int
    prescription_min_events: int
    prescription_token_level: int
    lab_min_events: int
    combine_lab_token: bool


class Tokenizer:
    def __init__(
        self,
        additional_tokens: list[str] | dict[str, Event] = [
            PAD_TOKEN,
            UNK_TOKEN,
            MASK_TOKEN,
        ],
    ) -> None:
        if isinstance(additional_tokens, list):
            self.additional_vocabulary: dict[str, Event] = {
                t: {
                    "token_index": i,
                    "token": t,
                    "code": t,
                    "flag": 0,
                    "chapter": "Additional",
                    "modality": "Additional",
                }
                for i, t in enumerate(additional_tokens)
            }
        else:
            self.additional_vocabulary = additional_tokens
        self.modality_tokenizers: dict[Modality, PlModalityTokenizer] = {}

    def register(self, modality: Modality, tokenizer: "PlModalityTokenizer"):
        if modality in self.modality_tokenizers:
            raise RuntimeError(f"{modality} has already been assigned")

        self.modality_tokenizers[modality] = tokenizer

    def get(self, code: str, modality: Optional[Modality] = None) -> Event:
        if not modality:
            return self.additional_vocabulary.get(
                code, self.additional_vocabulary[UNK_TOKEN]
            )
        return self.modality_tokenizers[modality].get(
            code, default=self.additional_vocabulary[UNK_TOKEN]
        )

    def tokenize(
        self, data: pl.LazyFrame, modality: Modality, default: Event
    ) -> pl.LazyFrame:
        return self.modality_tokenizers[modality].tokenize(data, default)

    def __len__(self):
        return sum(
            [len(tokenizer) for tokenizer in self.modality_tokenizers.values()]
        ) + len(self.additional_vocabulary)

    def to_indexdict(self) -> dict[int, Event]:
        dicts = []
        dicts.append(
            {
                event["token_index"]: event
                for event in self.additional_vocabulary.values()
            }
        )
        for tokenizer in self.modality_tokenizers.values():
            if tokenizer.index_vocabulary:
                dicts.append(tokenizer.index_vocabulary)
            else:
                RuntimeError("Vocabulary has not been loaded/trained")

        return merge_dicts(dicts)

    def to_dict(self):
        dicts = []
        dicts.append(self.additional_vocabulary.values())
        for tokenizer in self.modality_tokenizers.values():
            if tokenizer.index_vocabulary:
                dicts.append(tokenizer.index_vocabulary)
            else:
                RuntimeError("Vocabulary has not been loaded/trained")

        return merge_dicts(dicts)

    @classmethod
    def from_pretrained(cls, directory: str):
        logger.info(f"Loading pretrained tokenizer from {directory}")
        additional_tokens = json.load(open(path.join(directory, VOCAB_FILE), "r"))
        tokenizer = cls(additional_tokens)
        loaded_modalities = []
        config: dict[Modality, bool] = json.load(
            open(path.join(directory, VOCAB_CONFIG_FILE), "r")
        )
        for modality, load in config.items():
            if load:
                loaded_modalities.append(modality)
                tokenizer_class = (
                    LabPlTokenizer if modality == Modality.LAB else HierachalPlTokenizer
                )
                modality_tokenizer = tokenizer_class.from_pretrained(
                    path.join(directory, modality)
                )
                tokenizer.register(modality, modality_tokenizer)
        logger.info(f"Finished loading tokenizer for {loaded_modalities}")
        return tokenizer

    def save_pretrained(self, directory: str):
        logger.info(f"Saving tokenizer to {directory}")
        os.makedirs(directory, exist_ok=True)
        json.dump(
            self.additional_vocabulary, open(path.join(directory, VOCAB_FILE), "w")
        )

        config = {
            Modality.DIAGNOSIS: Modality.DIAGNOSIS in self.modality_tokenizers,
            Modality.PRESCRIPTION: Modality.PRESCRIPTION in self.modality_tokenizers,
            Modality.LAB: Modality.LAB in self.modality_tokenizers,
        }
        json.dump(config, open(path.join(directory, VOCAB_CONFIG_FILE), "w"))
        for modality in Modality:  # pyright: ignore
            if config[modality]:
                self.modality_tokenizers[modality].save_pretrained(
                    path.join(directory, modality)
                )


class PlModalityTokenizer(ABC):
    def __init__(
        self,
        minimum_token_occurences: int,
        modality: Modality,
        additional_tokens: list[str] = [PAD_TOKEN, UNK_TOKEN],
    ) -> None:
        """Base Tokenizer class for a tokenizer based on joining polars dataframes"""
        self.minimum_token_occurences = minimum_token_occurences
        self.INDEX_COLUMN = "token_index"
        self.CODE_COLUMN = "code"
        self.TOKEN_COLUMN = "token"
        self.vocabulary: Optional[dict[str, Event]] = None
        self.index_vocabulary: Optional[dict[int, Event]] = None
        self.modality = modality

    def save_pretrained(self, directory: str) -> None:
        if self.vocabulary is None:
            raise RuntimeError("Cannot save the model before training.")
        os.makedirs(directory, exist_ok=True)
        json.dump(self.vocabulary, open(path.join(directory, VOCAB_FILE), "w"))

        config = {
            "modality": self.modality,
            "minimum_token_occurences": self.minimum_token_occurences,
        }

        if isinstance(self, HierachalPlTokenizer):
            config["token_hierarchy_level"] = self.token_hierarchy_level

        elif isinstance(self, LabPlTokenizer):
            pass
        else:
            raise RuntimeError
        json.dump(config, open(path.join(directory, VOCAB_CONFIG_FILE), "w"))

    def tokenize(self, data: "pl.LazyFrame", default: Event) -> pl.LazyFrame:
        """Tokenizes the data by joining on the event column. Will also fill not found events with unknown events"""
        if self.vocabulary is None:
            raise RuntimeError("Cannot tokenize before training.")
        df = self._vocab_to_df()
        if isinstance(self, LabPlTokenizer):
            data = self._resolve_lab_token(data)
        data = data.join(
            df,
            left_on=self.CODE_COLUMN,
            right_on=self.CODE_COLUMN,
            how="left",
        )
        return data.with_columns(
            pl.col(self.TOKEN_COLUMN).fill_null(default["token"]),
            pl.col(self.INDEX_COLUMN).fill_null(default["token_index"]),
        )

    def get(self, code: str, default: Event) -> Event:
        """Returns the UNK event if code is not found in the vocabulary"""
        if self.vocabulary:
            return self.vocabulary.get(code, default)
        raise RuntimeError(
            "Training or loading a pretrained tokenizer is required to get tokens."
        )

    def get_from_index(self, index: int, default: Event) -> Event:
        """Returns the UNK event if code is not found in the vocabulary"""
        if self.index_vocabulary:
            return self.index_vocabulary.get(index, default)
        raise RuntimeError(
            "Training or loading a pretrained tokenizer is required to get tokens."
        )

    @classmethod
    def from_pretrained(cls, pretrained_directory: PathLike) -> "PlModalityTokenizer":
        try:
            config = json.load(
                open(path.join(pretrained_directory, VOCAB_CONFIG_FILE), "r")
            )

            tokenizer = cls(**config)
            vocabulary = json.load(
                open(path.join(pretrained_directory, VOCAB_FILE), "r")
            )
            tokenizer._setup_vocabulary(vocabulary)
        except FileNotFoundError as err:
            print(err)
            print(
                f"Files {VOCAB_FILE} and {VOCAB_CONFIG_FILE} required to load tokenizer did not exist in {pretrained_directory}"
            )
            sys.exit(1)

        return tokenizer

    def _setup_vocabulary(self, vocaulary: dict[str, Event]):
        self.vocabulary = vocaulary
        # NOTE: May be overwriting events here. We just grap the last event for that indexi.e. tokens should be unique but codes may be overwritten
        self.index_vocabulary = {
            event["token_index"]: event for event in self.vocabulary.values()
        }

    @abstractmethod
    def train(self, data: pl.LazyFrame, offset: int) -> None:
        raise NotImplementedError("Method should be implemented separately")

    def _vocab_to_df(self) -> pl.LazyFrame:
        if self.vocabulary is None:
            raise RuntimeError("Model has not yet been trained")

        columns = [self.CODE_COLUMN, self.TOKEN_COLUMN, self.INDEX_COLUMN]
        data = {c: [] for c in columns}
        for v in self.vocabulary.values():
            for c in columns:
                data[c].append(v[c])

        return pl.DataFrame(data).lazy()

    def __len__(self):
        if self.vocabulary is None:
            return 0
        return len(set(event["token"] for event in self.vocabulary.values()))


class HierachalPlTokenizer(PlModalityTokenizer):
    def __init__(
        self,
        token_hierarchy_level: int,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.token_hierarchy_level = token_hierarchy_level
        self.chapter_hierachy_level = 0 if self.modality == Modality.PRESCRIPTION else 1
        self.CHAPTER_COLUMN = "chapter"

    def train(self, data: "pl.LazyFrame", offset: int):
        data = data.select(self.CODE_COLUMN).with_columns(
            self._slice_codes(
                pl.col(self.CODE_COLUMN), self.token_hierarchy_level
            ).alias(self.TOKEN_COLUMN),
            self._slice_codes(
                pl.col(self.CODE_COLUMN), self.chapter_hierachy_level
            ).alias(self.CHAPTER_COLUMN),
        )

        token_counts = data.group_by(self.TOKEN_COLUMN).count()

        filtered_tokens = (
            token_counts.filter(pl.col("count").ge(self.minimum_token_occurences))
            .select(pl.col(self.TOKEN_COLUMN))
            .with_row_index(offset=offset, name=self.INDEX_COLUMN)
        )
        vocab_list = filtered_tokens.join(
            data.unique(),
            on=self.TOKEN_COLUMN,
        ).collect()

        vocabulary: dict[str, Event] = {
            element[self.CODE_COLUMN]: {
                self.TOKEN_COLUMN: element[self.TOKEN_COLUMN],
                self.CODE_COLUMN: element[self.CODE_COLUMN],
                self.INDEX_COLUMN: element[self.INDEX_COLUMN],
                self.CHAPTER_COLUMN: element[self.CHAPTER_COLUMN],
                "modality": self.modality,
            }
            for element in vocab_list.iter_rows(named=True)
        }
        self._setup_vocabulary(vocabulary)

    def _slice_codes(self, codes: pl.Expr, level) -> pl.Expr:
        return codes.str.slice(0, level + 1)


class LabPlTokenizer(PlModalityTokenizer):
    def __init__(
        self,
        combine_tokens: bool = False,
        *args,
        **kwargs,
    ):
        self.combine_tokens = combine_tokens
        super().__init__(*args, **kwargs)

    def train(self, data: "pl.LazyFrame", offset: int):
        data = self._resolve_lab_token(data)
        data = (
            data.group_by(pl.col(self.CODE_COLUMN))
            .count()
            .filter(pl.col("count").ge(self.minimum_token_occurences))
            .drop("count")
            .with_columns(pl.col(self.CODE_COLUMN).alias(self.TOKEN_COLUMN))
            .with_row_index(offset=offset, name=self.INDEX_COLUMN)
        )
        vocabulary: dict[str, Event] = {
            element[self.CODE_COLUMN]: {
                self.TOKEN_COLUMN: element[self.TOKEN_COLUMN],
                self.CODE_COLUMN: element[self.CODE_COLUMN],
                self.INDEX_COLUMN: element[self.INDEX_COLUMN],
                "chapter": None,
                "modality": self.modality,
            }
            for element in data.collect().to_dicts()
        }
        self._setup_vocabulary(vocabulary)

    def _resolve_lab_token(self, data):
        if self.combine_tokens:
            data = data.with_columns(
                pl.concat_str(
                    pl.col(self.CODE_COLUMN),
                    pl.col(DataInputCols.val),
                    separator=";",
                ).alias(self.CODE_COLUMN),
                pl.lit(None).alias(DataInputCols.val),
            )

        return data


def _create_new_tokenizer(
    tokenizer_type: TokenizerType, **kwargs
) -> PlModalityTokenizer:
    if tokenizer_type == TokenizerType.LAB:
        return LabPlTokenizer(**kwargs)
    elif tokenizer_type == TokenizerType.HIERACHAL:
        return HierachalPlTokenizer(**kwargs)


def train_tokenizer(
    diagnosis_parquet: Optional[str],
    prescription_parquet: Optional[str],
    lab_parquet: Optional[str],
    tokenizer_config: TokenizerConfig,
) -> Tokenizer:
    tokenizer = Tokenizer()
    if diagnosis_parquet:
        logger.info("Training new tokenizer for diagnoses")
        diagnosis_tokenizer = _create_new_tokenizer(
            TokenizerType.HIERACHAL,
            token_hierarchy_level=tokenizer_config.diagnosis_token_level,
            minimum_token_occurences=tokenizer_config.diagnosis_min_events,
            modality=Modality.DIAGNOSIS,
        )
        diagnosis_tokenizer.train(
            pl.scan_parquet(diagnosis_parquet), offset=len(tokenizer)
        )
        tokenizer.register(modality=Modality.DIAGNOSIS, tokenizer=diagnosis_tokenizer)
    if prescription_parquet:
        logger.info("Training new tokenizer for prescriptions")
        prescription_tokenizer = _create_new_tokenizer(
            TokenizerType.HIERACHAL,
            token_hierarchy_level=tokenizer_config.prescription_token_level,
            minimum_token_occurences=tokenizer_config.prescription_min_events,
            modality=Modality.PRESCRIPTION,
        )
        prescription_tokenizer.train(
            pl.scan_parquet(prescription_parquet), offset=len(tokenizer)
        )
        tokenizer.register(
            modality=Modality.PRESCRIPTION, tokenizer=prescription_tokenizer
        )
    if lab_parquet:
        logger.info("Training new tokenizer for laboratory tests")
        lab_tokenizer = _create_new_tokenizer(
            TokenizerType.LAB,
            minimum_token_occurences=tokenizer_config.lab_min_events,
            combine_tokens=tokenizer_config.combine_lab_token,
            modality=Modality.LAB,
        )
        lab_tokenizer.train(pl.scan_parquet(lab_parquet), offset=len(tokenizer))
        tokenizer.register(modality=Modality.LAB, tokenizer=lab_tokenizer)
    return tokenizer


def merge_dicts(dicts: list[dict]):
    merged = {}
    for d in dicts:
        overlap = merged.keys() & d.keys()
        if overlap:
            raise ValueError(f"Overlapping keys found: {overlap}")
        merged.update(d)
    return merged
