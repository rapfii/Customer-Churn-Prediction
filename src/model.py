from __future__ import annotations
import logging
from pathlib import Path
import joblib
import numpy as np
from lightgbm import LGBMClassifier
from src.config import AppConfig
logger = logging.getLogger(__name__)

def build_model(config: AppConfig) -> LGBMClassifier:
    model_params = config.model
    clf = LGBMClassifier(device=model_params.device, gpu_platform_id=model_params.gpu_platform_id, gpu_device_id=model_params.gpu_device_id, n_estimators=model_params.n_estimators, max_depth=model_params.max_depth, learning_rate=model_params.learning_rate, num_leaves=model_params.num_leaves, min_child_samples=model_params.min_child_samples, subsample=model_params.subsample, colsample_bytree=model_params.colsample_bytree, reg_alpha=model_params.reg_alpha, reg_lambda=model_params.reg_lambda, random_state=config.random_seed, n_jobs=-1, verbose=-1)
    logger.info('LGBMClassifier initialized — device: %s, n_estimators: %d, max_depth: %d, learning_rate: %.4f.', model_params.device, model_params.n_estimators, model_params.max_depth, model_params.learning_rate)
    return clf

def train_model(clf: LGBMClassifier, X_train: np.ndarray, y_train: np.ndarray) -> LGBMClassifier:
    logger.info('Training started — X_train shape: %s, y_train shape: %s.', X_train.shape, y_train.shape)
    clf.fit(X_train, y_train)
    logger.info('Training complete.')
    return clf

def save_artifact(obj: object, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Artifact saved to '%s'.", path)

def load_artifact(path: str) -> object:
    if not Path(path).exists():
        raise FileNotFoundError(f"Artifact not found at '{path}'.")
    obj = joblib.load(path)
    logger.info("Artifact loaded from '%s'.", path)
    return obj
