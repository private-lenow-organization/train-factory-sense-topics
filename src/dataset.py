import os
from collections.abc import Callable
from typing import cast

import numpy as np
import pandas as pd
import torch
from clearml import Dataset as ClearMLDataset
from sklearn.model_selection import train_test_split
from torch import Tensor
from torch.utils.data import Dataset
from transformers import AutoTokenizer, PreTrainedTokenizer
from transformers.modeling_outputs import SequenceClassifierOutput
from transformers.tokenization_utils_base import BatchEncoding

from src.config import RootConfig
from src.optimize import create_weighted_loss_func


class BERTDataset(Dataset[dict[str, Tensor]]):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer: PreTrainedTokenizer,
        max_len: int,
    ) -> None:
        super().__init__()
        self.df: pd.DataFrame = df
        self.max_len: int = max_len
        self.text: np.ndarray = df.text.values  # type: ignore[assignment]
        self.tokenizer: PreTrainedTokenizer = tokenizer
        self.targets: np.ndarray = df.drop(columns=["text"]).values  # type: ignore[assignment]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        text = str(self.text[index])
        inputs: BatchEncoding = self.tokenizer(
            text,
            truncation=True,
            add_special_tokens=True,
            max_length=self.max_len,
            padding="max_length",
            return_token_type_ids=True,
            return_tensors="pt",
        )
        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "token_type_ids": (
                inputs["token_type_ids"].squeeze(0)
                if "token_type_ids" in inputs
                else torch.zeros_like(inputs["input_ids"].squeeze(0))
            ),
            "labels": torch.tensor(self.targets[index], dtype=torch.float),
        }


def prepare_data(
    cfg: RootConfig,
) -> tuple[
    BERTDataset,
    BERTDataset,
    BERTDataset,
    Callable[[SequenceClassifierOutput, Tensor, int | None], Tensor] | None,
    list[str],
]:
    # 1. Загрузка датасета из ClearML
    dataset_obj = ClearMLDataset.get(dataset_id=cfg.dataset.dataset_id, alias="input")
    dataset_path = dataset_obj.get_local_copy()

    df_train_raw = pd.read_csv(os.path.join(dataset_path, "train.csv"), index_col=0)
    _df_val_raw = pd.read_csv(os.path.join(dataset_path, "val.csv"), index_col=0)
    df_test_raw = pd.read_csv(os.path.join(dataset_path, "test.csv"), index_col=0)

    # 2. Разделение данных на train и val с заданной пропорцией
    df_train, df_val = train_test_split(
        df_train_raw, test_size=cfg.dataset.val_size, random_state=42
    )
    df_train = cast(pd.DataFrame, df_train).reset_index(drop=True)
    df_val = cast(pd.DataFrame, df_val).reset_index(drop=True)
    df_test = df_test_raw.reset_index(drop=True)

    # 3. Подготовка функции потерь и весов
    loss_fn: Callable[[SequenceClassifierOutput, Tensor, int | None], Tensor] | None = (
        None
    )
    if cfg.dataset.use_weighted_loss:
        pos_count = df_train.drop(columns=["text"]).sum(axis=0)
        neg_count = len(df_train) - pos_count
        pos_weight = neg_count / (pos_count + 1e-5)
        pos_weight_tensor = torch.tensor(pos_weight.values, dtype=torch.float32)

        if cfg.dataset.weight_scale_factor:
            pos_weight_tensor = pos_weight_tensor / cfg.dataset.weight_scale_factor

        loss_fn = create_weighted_loss_func(class_weights_tensor=pos_weight_tensor)

    # 4. Токенизация и Datasets
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.model_name)

    train_dataset = BERTDataset(df_train, tokenizer, cfg.dataset.max_len)
    val_dataset = BERTDataset(df_val, tokenizer, cfg.dataset.max_len)
    test_dataset = BERTDataset(df_test, tokenizer, cfg.dataset.max_len)

    target_cols: list[str] = [col for col in df_test.columns if col != "text"]

    return train_dataset, val_dataset, test_dataset, loss_fn, target_cols
