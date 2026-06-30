from __future__ import annotations
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.config import AppConfig, load_config
from src.model import load_artifact
logger = logging.getLogger(__name__)
_preprocessor: Any = None
_model: Any = None
_config: AppConfig | None = None

class PredictionRequest(BaseModel):
    Age: int = Field(ge=0, description='Customer age in years.')
    Gender: str = Field(description="Customer gender (e.g., 'Male', 'Female').")
    Tenure: int = Field(ge=0, description='Months the customer has been subscribed.')
    Usage_Frequency: int = Field(ge=0, alias='Usage Frequency', description='Number of times the customer used the service.')
    Support_Calls: int = Field(ge=0, alias='Support Calls', description='Number of support calls made.')
    Payment_Delay: int = Field(ge=0, alias='Payment Delay', description='Payment delay in days.')
    Subscription_Type: str = Field(alias='Subscription Type', description="Subscription tier (e.g., 'Basic', 'Standard', 'Premium').")
    Contract_Length: str = Field(alias='Contract Length', description="Contract duration (e.g., 'Monthly', 'Quarterly', 'Annual').")
    Total_Spend: float = Field(ge=0, alias='Total Spend', description='Total amount spent by the customer.')
    Last_Interaction: int = Field(ge=0, alias='Last Interaction', description="Days since the customer's last interaction.")
    model_config = {'populate_by_name': True}

class PredictionResponse(BaseModel):
    churn_prediction: int = Field(description='Binary churn prediction (0 = No Churn, 1 = Churn).')
    churn_probability: float = Field(description='Probability of churn (0.0 to 1.0).')

class HealthResponse(BaseModel):
    status: str
    project: str

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _preprocessor, _model, _config
    _config = load_config()
    logger.info('Loading inference artifacts...')
    try:
        _preprocessor = load_artifact(_config.artifacts.preprocessor_path)
        _model = load_artifact(_config.artifacts.model_path)
    except FileNotFoundError as exc:
        logger.error('Failed to load artifacts: %s', exc)
        raise
    logger.info('Inference artifacts loaded successfully.')
    yield
    logger.info('Application shutting down.')
app = FastAPI(title='Customer Churn Prediction API', description='REST API for real-time customer churn inference.', version='1.0.0', lifespan=lifespan)

@app.get('/health', response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status='healthy', project=_config.project_name if _config else 'unknown')

@app.post('/predict', response_model=PredictionResponse)
async def predict(request: PredictionRequest) -> PredictionResponse:
    if _preprocessor is None or _model is None or _config is None:
        raise HTTPException(status_code=503, detail='Model artifacts are not loaded. Service unavailable.')
    input_data: Dict[str, Any] = {'Age': request.Age, 'Gender': request.Gender, 'Tenure': request.Tenure, 'Usage Frequency': request.Usage_Frequency, 'Support Calls': request.Support_Calls, 'Payment Delay': request.Payment_Delay, 'Subscription Type': request.Subscription_Type, 'Contract Length': request.Contract_Length, 'Total Spend': request.Total_Spend, 'Last Interaction': request.Last_Interaction}
    df = pd.DataFrame([input_data])
    try:
        X_processed = _preprocessor.transform(df)
        proba: float = float(_model.predict_proba(X_processed)[0, 1])
    except Exception as exc:
        logger.error('Prediction failed: %s', exc)
        raise HTTPException(status_code=500, detail=f'Prediction error: {exc}') from exc
    threshold = _config.evaluation.threshold
    prediction = int(proba >= threshold)
    logger.info('Prediction: %d (probability: %.4f, threshold: %.2f).', prediction, proba, threshold)
    return PredictionResponse(churn_prediction=prediction, churn_probability=round(proba, 6))

def main() -> None:
    config = load_config()
    uvicorn.run('src.api:app', host=config.api.host, port=config.api.port, reload=False)
if __name__ == '__main__':
    main()
