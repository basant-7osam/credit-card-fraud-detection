import ast
import math
from pathlib import Path

import pandas as pd
import pytest
import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit" / "app.py"

FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

API_HEALTH_URL = "http://127.0.0.1:8000/health"
API_PREDICT_URL = "http://127.0.0.1:8000/predict"


# Extract application functions without running the Streamlit interface.
def load_app_functions():
    source = APP_PATH.read_text(encoding="utf-8")
    syntax_tree = ast.parse(source)

    required_functions = {
        "validate_transaction",
        "predict_transaction",
        "check_api_connection"
    }

    function_nodes = [
        node
        for node in syntax_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in required_functions
    ]

    found_functions = {node.name for node in function_nodes}

    missing_functions = required_functions - found_functions

    if missing_functions:
        raise RuntimeError(
            f"Missing application functions: {missing_functions}"
        )

    isolated_module = ast.Module(
        body=function_nodes,
        type_ignores=[]
    )

    namespace = {
        "FEATURES": FEATURES,
        "API_HEALTH_URL": API_HEALTH_URL,
        "API_PREDICT_URL": API_PREDICT_URL,
        "pd": pd,
        "requests": requests,
        "math": math
    }

    exec(
        compile(isolated_module, str(APP_PATH), "exec"),
        namespace
    )

    return namespace


APP_FUNCTIONS = load_app_functions()

validate_transaction = APP_FUNCTIONS["validate_transaction"]
predict_transaction = APP_FUNCTIONS["predict_transaction"]
check_api_connection = APP_FUNCTIONS["check_api_connection"]


@pytest.fixture
def valid_transaction():
    transaction = {
        feature: 0.0 for feature in FEATURES
    }

    transaction["Time"] = 50000.0
    transaction["Amount"] = 25.0

    return transaction


# Transaction validation tests

def test_valid_transaction(valid_transaction):
    result = validate_transaction(valid_transaction)

    assert isinstance(result, dict)
    assert len(result) == 30
    assert list(result.keys()) == FEATURES
    assert all(isinstance(value, float) for value in result.values())


def test_non_dictionary_input():
    with pytest.raises(ValueError, match="JSON object"):
        validate_transaction([1, 2, 3])


def test_missing_feature(valid_transaction):
    transaction = valid_transaction.copy()
    transaction.pop("V1")

    with pytest.raises(ValueError, match="Missing features"):
        validate_transaction(transaction)


def test_extra_feature(valid_transaction):
    transaction = valid_transaction.copy()
    transaction["ExtraFeature"] = 10.0

    with pytest.raises(ValueError, match="Unexpected features"):
        validate_transaction(transaction)


def test_boolean_value_rejected(valid_transaction):
    transaction = valid_transaction.copy()
    transaction["V1"] = True

    with pytest.raises(ValueError, match="must be numeric"):
        validate_transaction(transaction)


def test_nonnumeric_value_rejected(valid_transaction):
    transaction = valid_transaction.copy()
    transaction["V1"] = "invalid"

    with pytest.raises(ValueError, match="must be numeric"):
        validate_transaction(transaction)


@pytest.mark.parametrize(
    "invalid_value",
    [
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_non_finite_values_rejected(valid_transaction, invalid_value):
    transaction = valid_transaction.copy()
    transaction["V1"] = invalid_value

    with pytest.raises(ValueError, match="must be finite"):
        validate_transaction(transaction)


def test_negative_time_rejected(valid_transaction):
    transaction = valid_transaction.copy()
    transaction["Time"] = -1.0

    with pytest.raises(ValueError, match="Time cannot be negative"):
        validate_transaction(transaction)


def test_negative_amount_rejected(valid_transaction):
    transaction = valid_transaction.copy()
    transaction["Amount"] = -1.0

    with pytest.raises(ValueError, match="Amount cannot be negative"):
        validate_transaction(transaction)


def test_original_transaction_not_modified(valid_transaction):
    original = valid_transaction.copy()

    validate_transaction(valid_transaction)

    assert valid_transaction == original


# Prediction request tests

def test_predict_transaction(valid_transaction, monkeypatch):
    expected_result = {
        "prediction": 0,
        "label": "Legitimate",
        "fraud_probability": 0.0,
        "threshold": 0.32,
        "is_fraud": False
    }

    captured = {}

    class MockResponse:
        def raise_for_status(self):
            captured["raise_for_status_called"] = True

        def json(self):
            return expected_result

    def mock_post(url, json, timeout):
        captured["url"] = url
        captured["json"] = json
        captured["timeout"] = timeout
        return MockResponse()

    monkeypatch.setattr(requests, "post", mock_post)

    result = predict_transaction(valid_transaction)

    assert result == expected_result
    assert captured["url"] == API_PREDICT_URL
    assert captured["json"] == valid_transaction
    assert captured["timeout"] == 30
    assert captured["raise_for_status_called"] is True


# API connection tests

def test_api_connection_success(monkeypatch):
    expected_health = {
        "status": "healthy",
        "model_loaded": True,
        "threshold": 0.32
    }

    class MockResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return expected_health

    def mock_get(url, timeout):
        assert url == API_HEALTH_URL
        assert timeout == 5
        return MockResponse()

    monkeypatch.setattr(requests, "get", mock_get)

    result = check_api_connection()

    assert result == expected_health


def test_api_connection_failure(monkeypatch):
    def mock_get(url, timeout):
        raise requests.ConnectionError("API unavailable")

    monkeypatch.setattr(requests, "get", mock_get)

    result = check_api_connection()

    assert result is None
    