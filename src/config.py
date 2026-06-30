from __future__ import annotations
import logging
from pathlib import Path
from typing import List
import yaml
from pydantic import BaseModel, Field, field_validator
logger = logging.getLogger(__name__)

class DataConfig(BaseModel):
    training_path: str
    testing_path: str

class ArtifactsConfig(BaseModel):
    directory: str
    preprocessor_path: str
    model_path: str
    metrics_path: str
    roc_curve_path: str
    confusion_matrix_path: str
    shap_summary_path: str
    log_path: str

class FeaturesConfig(BaseModel):
    target: str
    drop_columns: List[str]
    categorical: List[str]
    numerical: List[str]

class ModelConfig(BaseModel):
    device: str = Field(default='cpu')
    gpu_platform_id: int = Field(default=0, ge=0)
    gpu_device_id: int = Field(default=0, ge=0)
    n_estimators: int = Field(gt=0)
    max_depth: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    num_leaves: int = Field(gt=0)
    min_child_samples: int = Field(gt=0)
    subsample: float = Field(gt=0.0, le=1.0)
    colsample_bytree: float = Field(gt=0.0, le=1.0)
    reg_alpha: float = Field(ge=0.0)
    reg_lambda: float = Field(ge=0.0)

class EvaluationConfig(BaseModel):
    threshold: float = Field(gt=0.0, lt=1.0)

class ApiConfig(BaseModel):
    host: str
    port: int = Field(gt=0, le=65535)

class AppConfig(BaseModel):
    project_name: str
    random_seed: int
    data: DataConfig
    artifacts: ArtifactsConfig
    features: FeaturesConfig
    model: ModelConfig
    evaluation: EvaluationConfig
    api: ApiConfig

    @field_validator('random_seed')
    @classmethod
    def seed_must_be_non_negative(cls, value: int) -> int:
        if value < 0:
            raise ValueError('random_seed must be a non-negative integer')
        return value

def load_config(config_path: str='config.yaml') -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f'Configuration file not found: {path.resolve()}')
    with open(path, 'r', encoding='utf-8') as fh:
        raw: dict = yaml.safe_load(fh)
    config = AppConfig(**raw)
    logger.info("Configuration loaded and validated from '%s'.", config_path)
    return config
