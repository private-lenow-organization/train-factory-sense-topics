import torch
import evaluate
from sklearn.metrics import fbeta_score, recall_score


def build_metrics_calculator(
    active_metrics: list, threshold: float, is_none_class: bool
):
    # Загрузка используемых метрик
    metric_f1 = evaluate.load("f1", "multilabel")
    metric_roc_auc = evaluate.load("roc_auc", "multilabel")
    metric_precision = evaluate.load("precision", "multilabel")
    metric_recall = evaluate.load("recall", "multilabel")

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probabilities = torch.sigmoid(torch.tensor(logits)).numpy()
        predictions = (probabilities >= threshold).astype(int)

        metrics = {}

        if "f1" in active_metrics:
            metrics["macro_f1"] = metric_f1.compute(
                predictions=predictions, references=labels, average="macro"
            )["f1"]

        if "precision" in active_metrics:
            metrics["macro_precision"] = metric_precision.compute(
                predictions=predictions,
                references=labels,
                average="macro",
                zero_division=0,
            )["precision"]

        if "recall" in active_metrics:
            metrics["macro_recall"] = metric_recall.compute(
                predictions=predictions, references=labels, average="macro"
            )["recall"]

        if "f2" in active_metrics:
            metrics["macro_f2"] = fbeta_score(
                y_true=labels, y_pred=predictions, beta=2.0, average="macro"
            )

        if "f05" in active_metrics:
            metrics["macro_f05"] = fbeta_score(
                y_true=labels, y_pred=predictions, beta=0.5, average="macro"
            )

        if "roc_auc" in active_metrics:
            metrics["roc_auc"] = metric_roc_auc.compute(
                prediction_scores=probabilities, references=labels, average="macro"
            )["roc_auc"]

        if is_none_class and labels.shape[1] > 18:
            none_rec = recall_score(
                y_true=labels[:, 18], y_pred=predictions[:, 18], zero_division=0
            )
            metrics["none_recall"] = none_rec

        return metrics

    return compute_metrics
