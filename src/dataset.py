import os
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoTokenizer
from clearml import Dataset as ClearMLDataset

# Импортируем вашу функцию для весов потерь
from src.optimize import create_weighted_loss_func


class BERTDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int):
        self.df = df
        self.max_len = max_len
        self.text = df.text.values
        self.tokenizer = tokenizer
        self.targets = df.drop(columns=["text"]).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        text = str(self.text[index])
        inputs = self.tokenizer(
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
            "token_type_ids": inputs["token_type_ids"].squeeze(0),
            "labels": torch.tensor(self.targets[index], dtype=torch.float),
        }


def prepare_data(
    cfg,
) -> tuple[BERTDataset, BERTDataset, BERTDataset, callable | None, list]:
    # 1. Загрузка датасета из ClearML
    dataset_obj = ClearMLDataset.get(dataset_id=cfg.dataset.dataset_id, alias="input")
    dataset_path = dataset_obj.get_local_copy()

    df_train_raw = pd.read_csv(os.path.join(dataset_path, "train.csv"), index_col=0)
    df_val_raw = pd.read_csv(os.path.join(dataset_path, "val.csv"), index_col=0)
    df_test_raw = pd.read_csv(os.path.join(dataset_path, "test.csv"), index_col=0)

    # 2. Разделение данных на train и val с заданной пропорцией
    df_train, df_val = train_test_split(
        df_train_raw, test_size=cfg.dataset.val_size, random_state=42
    )
    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test_raw.reset_index(drop=True)

    # 3. Подготовка функции потерь и весов
    loss_fn = None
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

    target_cols = [col for col in df_test.columns if col != "text"]

    return train_dataset, val_dataset, test_dataset, loss_fn, target_cols
