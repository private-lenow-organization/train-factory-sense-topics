import hydra
from clearml import Task
from omegaconf import OmegaConf
from torch.optim import AdamW
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments

from src.clearml_utils import generate_and_log_reports
from src.config import RootConfig, register_configs
from src.dataset import prepare_data
from src.metrics import build_metrics_calculator
from src.modeling import setup_model_and_optimizer

register_configs()


@hydra.main(version_base="1.2", config_path="configs", config_name="config")
def main(cfg: RootConfig) -> None:
    # 1. Инициализация ClearML Task
    task: Task = Task.init(
        project_name=cfg.clearml.project_name,
        task_name=cfg.clearml.task_name,
    )
    task.set_comment(cfg.clearml.comment)

    # Автоматическое логирование всего Hydra-конфига в ClearML
    task.connect(OmegaConf.to_container(cfg, resolve=True))

    # 2. Подготовка данных
    train_ds, val_ds, test_ds, loss_fn, target_cols = prepare_data(cfg)

    # 3. Подготовка модели и оптимизатора
    model, optimizer_grouped_params = setup_model_and_optimizer(cfg.model)

    # 4. Настройка параметров обучения (БЕЗ СОХРАНЕНИЯ ЧЕКПОИНТОВ)
    training_args = TrainingArguments(
        output_dir="./tmp_checkpoints",
        num_train_epochs=cfg.trainer.epochs,
        per_device_train_batch_size=cfg.trainer.batch_size_train,
        per_device_eval_batch_size=cfg.trainer.batch_size_eval,
        logging_strategy=cfg.trainer.logging_strategy,
        eval_strategy=cfg.trainer.eval_strategy,
        learning_rate=cfg.trainer.learning_rate,
        warmup_steps=cfg.trainer.warmup_steps,
        weight_decay=cfg.trainer.weight_decay,
        # Гарантируем отсутствие генерации файлов чекпоинтов на диске
        save_strategy=cfg.trainer.save_strategy,
        load_best_model_at_end=False,  # Обязательно False, если save_strategy="no"
        report_to=cfg.trainer.report_to,
        metric_for_best_model=cfg.trainer.metric_for_best_model,
    )

    # 5. Метрики
    compute_metrics_fn = build_metrics_calculator(
        active_metrics=cfg.trainer.active_metrics,
        threshold=cfg.dataset.class_threshold,
        is_none_class=cfg.dataset.is_none_class,
    )

    # 6. Сборка HuggingFace Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        compute_metrics=compute_metrics_fn,
        compute_loss_func=loss_fn,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        optimizer_cls_and_kwargs=(
            (AdamW, {"params": optimizer_grouped_params})
            if optimizer_grouped_params is not None
            else None
        ),
    )
    trainer.add_callback(EarlyStoppingCallback(cfg.trainer.early_stopping_patience))

    # 7. Запуск обучения
    _ = trainer.train()

    # 8. Предикт на тестовой выборке и построение графиков
    predictions = trainer.predict(test_ds)
    preds_raw = predictions.predictions
    if isinstance(preds_raw, tuple):
        preds_raw = preds_raw[0]

    generate_and_log_reports(
        task=task,
        test_dataset=test_ds,
        predictions_raw=preds_raw,
        target_cols=target_cols,
        threshold=cfg.dataset.class_threshold,
        is_none=cfg.dataset.is_none_class,
    )

    task.flush()
    task.mark_completed()
    task.close()


if __name__ == "__main__":
    main()
