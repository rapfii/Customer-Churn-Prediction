from __future__ import annotations
import json
import logging
from pathlib import Path
from typing import Any, Dict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor': '#121212', 'axes.facecolor': '#121212', 'axes.edgecolor': '#333333', 'axes.labelcolor': '#E0E0E0', 'xtick.color': '#E0E0E0', 'ytick.color': '#E0E0E0', 'text.color': '#E0E0E0', 'grid.color': '#333333', 'grid.alpha': 0.5})
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from src.config import AppConfig
logger = logging.getLogger(__name__)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, config: AppConfig) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {'accuracy': float(round(accuracy_score(y_true, y_pred), 6)), 'precision': float(round(precision_score(y_true, y_pred), 6)), 'recall': float(round(recall_score(y_true, y_pred), 6)), 'f1_score': float(round(f1_score(y_true, y_pred), 6)), 'roc_auc': float(round(roc_auc_score(y_true, y_proba), 6))}
    metrics_path = config.artifacts.metrics_path
    Path(metrics_path).parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as fh:
        json.dump(metrics, fh, indent=2)
    logger.info("Metrics saved to '%s'.", metrics_path)
    report = classification_report(y_true, y_pred)
    logger.info('Classification Report:\n%s', report)
    for name, value in metrics.items():
        logger.info('  %s: %.6f', name, value)
    return metrics

def plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, config: AppConfig) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    RocCurveDisplay.from_predictions(y_true, y_proba, ax=ax, color='#00D4FF', lw=2, name='LightGBM')
    ax.plot([0, 1], [0, 1], linestyle='--', color='#666666', lw=1)
    ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.legend(loc='lower right', fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_path = config.artifacts.roc_curve_path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("ROC curve saved to '%s'.", save_path)

def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, config: AppConfig) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Churn', 'Churn'])
    disp.plot(ax=ax, cmap='magma', values_format='d')
    ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
    fig.tight_layout()
    save_path = config.artifacts.confusion_matrix_path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    logger.info("Confusion matrix saved to '%s'.", save_path)

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray, config: AppConfig) -> Dict[str, Any]:
    metrics = compute_metrics(y_true, y_pred, y_proba, config)
    plot_roc_curve(y_true, y_proba, config)
    plot_confusion_matrix(y_true, y_pred, config)
    logger.info('Evaluation pipeline complete.')
    return metrics
