from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pathlib import Path
import sys

from pydantic import BaseModel, ConfigDict, Field, StrictFloat

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import FraudPredictor


app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="REST API for detecting fraudulent credit card transactions.",
    version="1.0.0"
)

predictor = FraudPredictor()


class TransactionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    Time: StrictFloat = Field(ge=0, allow_inf_nan=False)
    V1: StrictFloat = Field(allow_inf_nan=False)
    V2: StrictFloat = Field(allow_inf_nan=False)
    V3: StrictFloat = Field(allow_inf_nan=False)
    V4: StrictFloat = Field(allow_inf_nan=False)
    V5: StrictFloat = Field(allow_inf_nan=False)
    V6: StrictFloat = Field(allow_inf_nan=False)
    V7: StrictFloat = Field(allow_inf_nan=False)
    V8: StrictFloat = Field(allow_inf_nan=False)
    V9: StrictFloat = Field(allow_inf_nan=False)
    V10: StrictFloat = Field(allow_inf_nan=False)
    V11: StrictFloat = Field(allow_inf_nan=False)
    V12: StrictFloat = Field(allow_inf_nan=False)
    V13: StrictFloat = Field(allow_inf_nan=False)
    V14: StrictFloat = Field(allow_inf_nan=False)
    V15: StrictFloat = Field(allow_inf_nan=False)
    V16: StrictFloat = Field(allow_inf_nan=False)
    V17: StrictFloat = Field(allow_inf_nan=False)
    V18: StrictFloat = Field(allow_inf_nan=False)
    V19: StrictFloat = Field(allow_inf_nan=False)
    V20: StrictFloat = Field(allow_inf_nan=False)
    V21: StrictFloat = Field(allow_inf_nan=False)
    V22: StrictFloat = Field(allow_inf_nan=False)
    V23: StrictFloat = Field(allow_inf_nan=False)
    V24: StrictFloat = Field(allow_inf_nan=False)
    V25: StrictFloat = Field(allow_inf_nan=False)
    V26: StrictFloat = Field(allow_inf_nan=False)
    V27: StrictFloat = Field(allow_inf_nan=False)
    V28: StrictFloat = Field(allow_inf_nan=False)
    Amount: StrictFloat = Field(ge=0, allow_inf_nan=False)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError
):
    safe_errors = [
        {
            "location": list(error["loc"]),
            "message": error["msg"],
            "type": error["type"]
        }
        for error in exc.errors()
    ]

    return JSONResponse(
        status_code=422,
        content={"detail": safe_errors}
    )


@app.get("/")
def root():
    return {
        "service": "Credit Card Fraud Detection API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": predictor.model is not None,
        "model_name": predictor.config["model"]["name"],
        "threshold": predictor.threshold
    }


@app.post("/predict")
def predict(transaction: TransactionRequest):
    try:
        result = predictor.predict_transaction(
            transaction.model_dump()
        )
        return result

    except (TypeError, ValueError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        ) from error
