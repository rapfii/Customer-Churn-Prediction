from __future__ import annotations
import logging
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.style.use('dark_background')
plt.rcParams.update({'figure.facecolor': '#121212', 'axes.facecolor': '#121212', 'axes.edgecolor': '#333333', 'axes.labelcolor': '#E0E0E0', 'xtick.color': '#E0E0E0', 'ytick.color': '#E0E0E0', 'text.color': '#E0E0E0', 'grid.color': '#333333', 'grid.alpha': 0.5})
import numpy as np
import shap
from lightgbm import LGBMClassifier
from src.config import AppConfig
logger = logging.getLogger(__name__)

def compute_shap_values(model: LGBMClassifier, X_test: np.ndarray, feature_names: list[str], config: AppConfig) -> None:
    logger.info('Computing SHAP values with TreeExplainer...')
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values_positive = shap_values[1]
    else:
        shap_values_positive = shap_values
    logger.info('SHAP values computed — shape: %s.', shap_values_positive.shape)
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values_positive, X_test, feature_names=feature_names, show=False, plot_size=None)
    save_path = config.artifacts.shap_summary_path
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close('all')
    logger.info("SHAP summary plot saved to '%s'.", save_path)

def get_feature_names_from_preprocessor(preprocessor: object, config: AppConfig) -> list[str]:
    try:
        feature_names: list[str] = list(preprocessor.get_feature_names_out())
    except AttributeError:
        num_names = [f'num__{n}' for n in config.features.numerical]
        cat_encoder = preprocessor.named_transformers_['cat']['encoder']
        cat_names = [f'cat__{name}' for name in cat_encoder.get_feature_names_out(config.features.categorical)]
        feature_names = num_names + cat_names
    logger.info('Extracted %d feature names from preprocessor.', len(feature_names))
    return feature_names
