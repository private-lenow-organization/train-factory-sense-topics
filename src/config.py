"""Structured конфиги (dataclasses) для Hydra-типизации.

Используются как схемы для YAML-конфигов: регистрируются в ConfigStore
с теми же group/name, что и YAML-файлы, после чего basedpyright/mypy
понимают типы всех вложенных полей cfg.
"""

from dataclasses import dataclass, field

from hydra.core.config_store import ConfigStore


@dataclass
class ClearMLConfig:
    project_name: str = ""
    task_name: str = ""
    comment: str = ""


@dataclass
class DatasetConfig:
    dataset_id: str = ""
    val_size: float = 0.2
    max_len: int = 100
    class_threshold: float = 0.8
    is_none_class: bool = False
    use_weighted_loss: bool = True
    weight_scale_factor: float = 9.0


@dataclass
class ModelConfig:
    model_name: str = ""
    num_labels: int = 18
    use_lora: bool = False
    lora_r: int = 12
    lora_alpha: int = 24
    lora_dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["query", "value"])
    modules_to_save: list[str] = field(default_factory=lambda: ["classifier"])
    train_model: bool = False
    train_head: bool = True
    layers_to_train_count: int = 0
    use_llrd: bool = False
    base_lr: float = 5e-5
    decay_factor: float = 0.95


@dataclass
class TrainerConfig:
    epochs: int = 15
    batch_size_train: int = 16
    batch_size_eval: int = 32
    learning_rate: float = 1e-5
    warmup_steps: int = 3000
    weight_decay: float = 0.01
    early_stopping_patience: int = 5
    active_metrics: list[str] = field(
        default_factory=lambda: ["f1", "f2", "f05", "precision", "recall", "roc_auc"]
    )
    save_strategy: str = "no"
    eval_strategy: str = "epoch"
    logging_strategy: str = "epoch"
    report_to: str = "clearml"


@dataclass
class RootConfig:
    clearml: ClearMLConfig = field(default_factory=ClearMLConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)


def _register_configs() -> None:
    cs = ConfigStore.instance()
    cs.store(group="dataset", name="default", node=DatasetConfig)
    cs.store(group="model", name="rubert", node=ModelConfig)
    cs.store(group="model", name="rumodernbert", node=ModelConfig)
    cs.store(group="model", name="ruroberta", node=ModelConfig)
    cs.store(group="model", name="lora", node=ModelConfig)
    cs.store(group="trainer", name="default", node=TrainerConfig)
    cs.store(name="config", node=RootConfig)


_register_configs()
