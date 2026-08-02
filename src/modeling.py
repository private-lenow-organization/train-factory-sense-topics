import re
from typing import Any

from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification

from src.config import ModelConfig
from src.optimize import create_optimizer_with_llrd


def setup_model_and_optimizer(
    cfg: ModelConfig,
) -> tuple[Any, list[dict[str, Any]] | None]:
    # 1. Автоматическая загрузка любой BERT-подобной модели
    model: Any = AutoModelForSequenceClassification.from_pretrained(
        cfg.model_name,
        num_labels=cfg.num_labels,
        ignore_mismatched_sizes=True,
        problem_type="multi_label_classification",
    )

    # 2. Если используется LoRA
    if cfg.use_lora:
        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            target_modules=list(cfg.target_modules),
            modules_to_save=list(cfg.modules_to_save),
            lora_dropout=cfg.lora_dropout,
            bias="none",
        )
        model = get_peft_model(model, lora_config)

    # 3. Универсальная заморозка / разморозка слоев без LoRA
    else:
        # Получаем базовую модель динамически (работает для BERT, RoBERTa, DeBERTa и т.д.)
        base_model_name = getattr(model, "base_model_prefix", "model")
        base_model = getattr(model, base_model_name, model)

        # Замораживаем/размораживаем всю базовую модель
        for param in base_model.parameters():
            param.requires_grad = cfg.train_model

        # Размораживаем классификационную "голову" (classifier / head / summary / score)
        for name, param in model.named_parameters():
            if any(
                h in name.lower() for h in ["classifier", "head", "score", "summary"]
            ):
                param.requires_grad = cfg.train_head

        # Размораживаем N верхних слоев трансформера
        if cfg.layers_to_train_count > 0:
            num_layers = getattr(model.config, "num_hidden_layers", 12)
            start_idx = num_layers - cfg.layers_to_train_count

            for name, param in model.named_parameters():
                # Поддерживает и encoder.layer.X (BERT/RoBERTa) и layers.X (ModernBERT)
                layer_match = re.search(r"(?:layers|layer)\.(\d+)", name)
                if layer_match:
                    layer_idx = int(layer_match.group(1))
                    if layer_idx >= start_idx:
                        param.requires_grad = True

    # 4. LLRD Оптимизатор
    optimizer_grouped_params = None
    if cfg.use_llrd:
        optimizer_grouped_params = create_optimizer_with_llrd(
            model=model, base_lr=cfg.base_lr, decay_factor=cfg.decay_factor
        )

    return model, optimizer_grouped_params
