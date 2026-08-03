import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from clearml import Task
from sklearn.metrics import (
    classification_report,
    multilabel_confusion_matrix,
    precision_recall_curve,
    roc_curve,
)

from src.dataset import BERTDataset


def generate_and_log_reports(
    task: Task,
    test_dataset: BERTDataset,
    predictions_raw: np.ndarray,
    target_cols: list[str],
    threshold: float,
    is_none: bool,
) -> None:
    logger = task.get_logger()  # type: ignore[attr-defined]
    probabilities = 1 / (1 + np.exp(-predictions_raw))  # sigmoid
    predictions = (probabilities >= threshold).astype(int)

    # 1. Сформировать NONE класс при необходимости
    if not is_none:
        predictions_n = np.column_stack(
            (predictions, 1 - predictions.any(axis=1).astype(int))
        )
        probabilities_n = np.column_stack(
            (probabilities, 1 - probabilities.sum(axis=1))
        )
        cols = list(target_cols) + ["none"]
        y_true = np.column_stack(
            (test_dataset.targets, (test_dataset.targets.sum(axis=1) == 0).astype(int))
        )
    else:
        predictions_n = predictions
        probabilities_n = probabilities
        cols = target_cols
        y_true = test_dataset.targets

    # 2. Classification Report Table
    report_dict = classification_report(
        y_true,
        predictions_n,
        target_names=cols,
        zero_division=0,  # pyright: ignore[reportArgumentType]
        output_dict=True,
    )
    if isinstance(report_dict, str):
        raise RuntimeError("classification_report вернул строку вместо dict")
    report_df = pd.DataFrame.from_dict(report_dict).T.round(2)
    logger.report_table(
        title="Test Report",
        series="Classification Report",
        table_plot=report_df,
    )  # type: ignore[attr-defined]

    # 3. Confusion Matrix (Plotly)
    # 3a. Co-occurrence matrix (матрица совместности)
    co_matrix = np.dot(y_true.T, predictions_n)
    fig_cm = px.imshow(
        co_matrix,
        text_auto=True,
        labels=dict(x="Predicted", y="True", color="Count"),
        x=cols,
        y=cols,
        color_continuous_scale="Blues",
    )
    logger.report_plotly(  # type: ignore[attr-defined]
        title="Test Report", series="Confusion Matrix", figure=fig_cm
    )

    # # 3b. One-vs-Rest confusion matrices для каждого класса
    # all_class_indices = np.arange(len(cols))
    # mcm = multilabel_confusion_matrix(y_true, predictions_n, labels=all_class_indices)
    # for i, matrix in enumerate(mcm):
    #     class_name = cols[i]
    #     fig_mcm = px.imshow(
    #         matrix,
    #         text_auto=True,
    #         labels=dict(x="Predicted", y="True", color="Count"),
    #         x=["No (0)", "Yes (1)"],
    #         y=["No (0)", "Yes (1)"],
    #         color_continuous_scale="Blues",
    #         title=f"Matrix: {class_name}",
    #     )
    #     logger.report_plotly(  # type: ignore[attr-defined]
    #         title="Test Confusion Matrices (One-vs-Rest)",
    #         series=class_name,
    #         figure=fig_mcm,
    #     )

    # 4. ROC Curve (Plotly)
    fig_roc = go.Figure()
    fpr_m, tpr_m, _ = roc_curve(y_true.ravel(), probabilities_n.ravel())
    fig_roc.add_trace(
        go.Scatter(
            x=fpr_m,
            y=tpr_m,
            name="Micro-average",
            line=dict(color="deeppink", dash="dot", width=3),
        )
    )

    for i, col in enumerate(cols):
        fpr, tpr, _ = roc_curve(y_true[:, i], probabilities_n[:, i])
        fig_roc.add_trace(
            go.Scatter(x=fpr, y=tpr, name=f"Class {col}", line=dict(width=1.5))
        )

    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="black", dash="dash"),
            showlegend=False,
        )
    )
    fig_roc.update_layout(
        title="Multiclass ROC Curve", xaxis_title="FPR", yaxis_title="TPR"
    )
    logger.report_plotly(title="Test Report", series="ROC Curve", figure=fig_roc)  # type: ignore[attr-defined]

    # 5. PR Curve (Plotly)
    fig_pr = go.Figure()
    p_m, r_m, _ = precision_recall_curve(y_true.ravel(), probabilities_n.ravel())
    fig_pr.add_trace(
        go.Scatter(
            x=r_m,
            y=p_m,
            name="Micro-average",
            line=dict(color="navy", dash="dot", width=3),
        )
    )

    for i, col in enumerate(cols):
        p, r, _ = precision_recall_curve(y_true[:, i], probabilities_n[:, i])
        fig_pr.add_trace(
            go.Scatter(x=r, y=p, name=f"Class {col}", line=dict(width=1.5))
        )

    fig_pr.update_layout(
        title="Multiclass Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
    )
    logger.report_plotly(title="Test Report", series="PR Curve", figure=fig_pr)  # type: ignore[attr-defined]
