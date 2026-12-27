
import json

import pytest
from fastapi.testclient import TestClient

from app.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app, raise_server_exceptions=False) as test_client:
        yield test_client


@pytest.fixture
def valid_transaction():
    transaction = {
        "Time": 50000.0,
        **{f"V{i}": 0.0 for i in range(1, 29)},
        "Amount": 25.0
    }
    return transaction


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "running"
    assert data["service"] == "Credit Card Fraud Detection API"
    assert data["docs"] == "/docs"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["model_name"] == "Tuned Random Forest + Random Oversampling"
    assert data["threshold"] == 0.32


def test_valid_prediction(client, valid_transaction):
    response = client.post("/predict", json=valid_transaction)

    assert response.status_code == 200

    data = response.json()

    assert data["prediction"] in [0, 1]
    assert data["label"] in ["Legitimate", "Fraudulent"]
    assert isinstance(data["fraud_probability"], float)
    assert 0.0 <= data["fraud_probability"] <= 1.0
    assert data["threshold"] == 0.32
    assert data["is_fraud"] == (data["prediction"] == 1)


def test_missing_feature_returns_422(client, valid_transaction):
    transaction = valid_transaction.copy()
    transaction.pop("V1")

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


def test_extra_feature_returns_422(client, valid_transaction):
    transaction = valid_transaction.copy()
    transaction["ExtraFeature"] = 1.0

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "invalid_value",
    ["invalid", "50000", True]
)
def test_strict_float_validation(client, valid_transaction, invalid_value):
    transaction = valid_transaction.copy()
    transaction["V1"] = invalid_value

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "feature",
    ["Time", "Amount"]
)
def test_negative_nonnegative_features_rejected(
    client,
    valid_transaction,
    feature
):
    transaction = valid_transaction.copy()
    transaction[feature] = -1.0

    response = client.post("/predict", json=transaction)

    assert response.status_code == 422


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        -float("inf")
    ]
)
def test_non_finite_values_rejected(
    client,
    valid_transaction,
    invalid_value
):
    transaction = valid_transaction.copy()
    transaction["V1"] = invalid_value

    response = client.post(
        "/predict",
        content=json.dumps(transaction, allow_nan=True),
        headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422


def test_swagger_documentation(client):
    response = client.get("/docs")

    assert response.status_code == 200


def test_openapi_schema(client):
    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert "/predict" in schema["paths"]
    assert "/health" in schema["paths"]