from collections.abc import Callable
from typing import Any

import evaluate
import numpy as np
import torch
from sklearn.metrics import fbeta_score, recall_score


def build_metrics_calculator(
    active_metrics: list[str], threshold: float, is_none_class: bool
) -> Callable[[Any], dict[str, float]]:
    # Загрузка используемых метрик
    metric_f1 = evaluate.load("f1", "multilabel")
    metric_roc_auc = evaluate.load("roc_auc", "multilabel")
    metric_precision = evaluate.load("precision", "multilabel")
    metric_recall = evaluate.load("recall", "multilabel")

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        probabilities = torch.sigmoid(torch.tensor(logits)).numpy()
        predictions = (probabilities >= threshold).astype(int)

        metrics: dict[str, float] = {}

        if "f1" in active_metrics:
            result = metric_f1.compute(
                predictions=predictions, references=labels, average="macro"
            )
            assert result is not None
            metrics["macro_f1"] = result["f1"]

        if "precision" in active_metrics:
            result = metric_precision.compute(
                predictions=predictions,
                references=labels,
                average="macro",
                zero_division=0,  # pyright: ignore[reportArgumentType]
            )
            assert result is not None
            metrics["macro_precision"] = result["precision"]

        if "recall" in active_metrics:
            result = metric_recall.compute(
                predictions=predictions, references=labels, average="macro"
            )
            assert result is not None
            metrics["macro_recall"] = result["recall"]

        if "f2" in active_metrics:
            metrics["macro_f2"] = fbeta_score(
                y_true=labels, y_pred=predictions, beta=2.0, average="macro"
            )

        if "f05" in active_metrics:
            metrics["macro_f05"] = fbeta_score(
                y_true=labels, y_pred=predictions, beta=0.5, average="macro"
            )

        if "roc_auc" in active_metrics:
            result = metric_roc_auc.compute(
                prediction_scores=probabilities, references=labels, average="macro"
            )
            assert result is not None
            metrics["roc_auc"] = result["roc_auc"]

        if is_none_class and labels.shape[1] > 18:
            none_rec = recall_score(
                y_true=labels[:, 18],
                y_pred=predictions[:, 18],
                zero_division=0,  # pyright: ignore[reportArgumentType]
            )
            metrics["none_recall"] = none_rec

        return metrics

    return compute_metrics
