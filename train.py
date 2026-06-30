from __future__ import annotations
import logging
import sys
import time
from pathlib import Path
import numpy as np
from src.config import AppConfig, load_config
from src.evaluate import evaluate_model
from src.explain import compute_shap_values, get_feature_names_from_preprocessor
from src.model import build_model, save_artifact, train_model
from src.pipeline import prepare_data

def setup_logging(log_path: str) -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()
    formatter = logging.Formatter(fmt='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    file_handler = logging.FileHandler(log_path, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

def main() -> None:
    config: AppConfig = load_config()
    setup_logging(config.artifacts.log_path)
    logger = logging.getLogger(__name__)
    logger.info('=' * 70)
    logger.info('  %s — Training Pipeline', config.project_name)
    logger.info('=' * 70)
    logger.info('Random seed: %d', config.random_seed)
    logger.info('Device: %s', config.model.device)
    pipeline_start = time.time()
    try:
        logger.info('-' * 70)
        logger.info('STEP 1 — Data Ingestion & Preprocessing')
        logger.info('-' * 70)
        X_train, X_test, y_train, y_test, preprocessor = prepare_data(config)
        logger.info('-' * 70)
        logger.info('STEP 2 — Model Training (LightGBM)')
        logger.info('-' * 70)
        clf = build_model(config)
        train_start = time.time()
        clf = train_model(clf, X_train, y_train)
        train_duration = time.time() - train_start
        logger.info('Training duration: %.2f seconds.', train_duration)
        logger.info('-' * 70)
        logger.info('STEP 3 — Artifact Serialization')
        logger.info('-' * 70)
        save_artifact(preprocessor, config.artifacts.preprocessor_path)
        save_artifact(clf, config.artifacts.model_path)
        logger.info('-' * 70)
        logger.info('STEP 4 — Evaluation')
        logger.info('-' * 70)
        y_proba: np.ndarray = clf.predict_proba(X_test)[:, 1]
        threshold = config.evaluation.threshold
        y_pred: np.ndarray = (y_proba >= threshold).astype(int)
        metrics = evaluate_model(y_test, y_pred, y_proba, config)
        logger.info('-' * 70)
        logger.info('STEP 5 — SHAP Explainability')
        logger.info('-' * 70)
        feature_names = get_feature_names_from_preprocessor(preprocessor, config)
        shap_sample_size = min(5000, X_test.shape[0])
        X_shap = X_test[:shap_sample_size]
        logger.info('Computing SHAP on %d samples (from %d total test samples).', shap_sample_size, X_test.shape[0])
        compute_shap_values(clf, X_shap, feature_names, config)
        total_duration = time.time() - pipeline_start
        logger.info('=' * 70)
        logger.info('  PIPELINE COMPLETE')
        logger.info('=' * 70)
        logger.info('Total pipeline duration: %.2f seconds.', total_duration)
        logger.info("Artifacts directory: '%s'", config.artifacts.directory)
        logger.info('  |-- preprocessor : %s', config.artifacts.preprocessor_path)
        logger.info('  |-- model        : %s', config.artifacts.model_path)
        logger.info('  |-- metrics      : %s', config.artifacts.metrics_path)
        logger.info('  |-- ROC curve    : %s', config.artifacts.roc_curve_path)
        logger.info('  |-- Confusion Mx : %s', config.artifacts.confusion_matrix_path)
        logger.info('  |-- SHAP summary : %s', config.artifacts.shap_summary_path)
        logger.info('  +-- Log file     : %s', config.artifacts.log_path)
        logger.info('Key metrics — ROC-AUC: %.4f | F1-Score: %.4f | Accuracy: %.4f', metrics['roc_auc'], metrics['f1_score'], metrics['accuracy'])
    except Exception:
        logger.exception('Pipeline failed with an unhandled exception.')
        raise
if __name__ == '__main__':
    main()
