from __future__ import annotations
import logging
from typing import Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.config import AppConfig
logger = logging.getLogger(__name__)

def load_dataframe(path: str) -> pd.DataFrame:
    logger.info("Loading dataset from '%s'.", path)
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Dataset not found at '{path}'. Ensure the file exists and the path in config.yaml is correct.") from exc
    logger.info('Dataset loaded: %d rows, %d columns.', df.shape[0], df.shape[1])
    return df

def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    existing = [c for c in columns if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
        logger.info('Dropped columns: %s.', existing)
    return df

def build_preprocessor(config: AppConfig) -> ColumnTransformer:
    numerical_pipeline = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    categorical_pipeline = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent')), ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    preprocessor = ColumnTransformer(transformers=[('num', numerical_pipeline, config.features.numerical), ('cat', categorical_pipeline, config.features.categorical)], remainder='drop')
    logger.info('Preprocessor built — numerical: %s, categorical: %s.', config.features.numerical, config.features.categorical)
    return preprocessor

def prepare_data(config: AppConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer]:
    train_df = load_dataframe(config.data.training_path)
    test_df = load_dataframe(config.data.testing_path)
    train_df = drop_columns(train_df, config.features.drop_columns)
    test_df = drop_columns(test_df, config.features.drop_columns)
    target = config.features.target
    train_nan_count = train_df[target].isna().sum()
    test_nan_count = test_df[target].isna().sum()
    if train_nan_count > 0:
        train_df = train_df.dropna(subset=[target])
        logger.warning('Dropped %d rows with NaN target from training set.', train_nan_count)
    if test_nan_count > 0:
        test_df = test_df.dropna(subset=[target])
        logger.warning('Dropped %d rows with NaN target from testing set.', test_nan_count)
    y_train = train_df[target].astype(int).values
    y_test = test_df[target].astype(int).values
    X_train_raw = train_df.drop(columns=[target])
    X_test_raw = test_df.drop(columns=[target])
    logger.info("Target '%s' separated — train: %d, test: %d.", target, len(y_train), len(y_test))
    preprocessor = build_preprocessor(config)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    logger.info('Preprocessing complete — X_train shape: %s, X_test shape: %s.', X_train.shape, X_test.shape)
    return (X_train, X_test, y_train, y_test, preprocessor)
