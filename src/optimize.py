import re
from collections.abc import Callable
from typing import Any

from torch import Tensor, nn
from transformers.modeling_outputs import SequenceClassifierOutput


def create_optimizer_with_llrd(
    model: nn.Module,
    base_lr: float = 5e-5,
    decay_factor: float = 0.95,
    weight_decay: float = 0.01,
) -> list[dict[str, Any]]:
    """
    Универсальный LLRD оптимизатор для BERT, RoBERTa, DeBERTa, ModernBERT и др.
    """
    optimizer_grouped_parameters: list[dict[Any, Any]] = []

    # Динамически получаем число слоев из конфига загруженной модели
    config = getattr(model, "config", None)
    num_layers = getattr(config, "num_hidden_layers", 12)

    # Универсальный список нормализаций и biases без weight_decay
    no_decay = ["bias", "norm", "layernorm", "layer_norm"]

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        name_lower = name.lower()

        # 1. Weight decay
        wd = 0.0 if any(nd in name_lower for nd in no_decay) else weight_decay

        # 2. Вычисляем LR по типу и глубине слоя
        layer_match = re.search(r"(?:layers|layer)\.(\d+)", name)

        if any(h in name_lower for h in ["classifier", "head", "score", "summary"]):
            # Голова классификации -> базовый (максимальный) LR
            lr = base_lr

        elif layer_match:
            # Слои трансформера -> затухание в зависимости от глубины
            layer_idx = int(layer_match.group(1))
            depth = num_layers - layer_idx
            lr = base_lr * (decay_factor**depth)

        elif any(e in name_lower for e in ["embedding", "embed_tokens"]):
            # Эмбеддинги -> минимальный LR
            lr = base_lr * (decay_factor ** (num_layers + 1))

        else:
            lr = base_lr

        optimizer_grouped_parameters.append(
            {
                "params": [param],
                "lr": lr,
                "weight_decay": wd,
                "name": name,
            }
        )

    return optimizer_grouped_parameters


def create_weighted_loss_func(
    class_weights_tensor: Tensor,
) -> Callable[[SequenceClassifierOutput, Tensor, int | None], Tensor]:

    def compute_loss_func(
        outputs: SequenceClassifierOutput,
        labels: Tensor,
        num_items_in_batch: None | int = None,
    ) -> Tensor:
        if not isinstance(outputs.logits, Tensor):
            raise TypeError(
                "Выходные данные модели outputs.logits должны быть типом torch.Tensor"
            )

        logits: Tensor = outputs.logits
        device_weights: Tensor = class_weights_tensor.to(logits.device)
        num_classes: int = logits.size(-1)

        if num_items_in_batch is not None:
            # При суммировании делим на (число_элементов * число_классов) для сохранения масштаба
            loss_fct = nn.BCEWithLogitsLoss(pos_weight=device_weights, reduction="sum")
            loss = loss_fct(logits, labels.float())
            return loss / (num_items_in_batch * num_classes)
        else:
            loss_fct = nn.BCEWithLogitsLoss(pos_weight=device_weights, reduction="mean")
            return loss_fct(logits, labels.float())

    return compute_loss_func
