import math

import pytest

from src.prediction import FraudPredictor


@pytest.fixture(scope="module")
def predictor():
    return FraudPredictor()


@pytest.fixture
def valid_transaction():
    transaction = {
        feature: 0.0
        for feature in [
            "Time",
            *[f"V{i}" for i in range(1, 29)],
            "Amount"
        ]
    }

    transaction["Time"] = 50000.0
    transaction["Amount"] = 25.0

    return transaction


def test_predictor_initialization(predictor):
    assert predictor.model is not None
    assert predictor.threshold == 0.32


def test_feature_schema(predictor):
    assert len(predictor.features) == 30
    assert predictor.features[0] == "Time"
    assert predictor.features[-1] == "Amount"
    assert predictor.features[1:29] == [
        f"V{i}" for i in range(1, 29)
    ]


def test_valid_transaction_prediction(predictor, valid_transaction):
    result = predictor.predict_transaction(valid_transaction)

    assert result["prediction"] in [0, 1]
    assert result["label"] in ["Legitimate", "Fraudulent"]
    assert isinstance(result["fraud_probability"], float)
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["threshold"] == 0.32
    assert result["is_fraud"] == (result["prediction"] == 1)


def test_missing_feature_rejected(predictor, valid_transaction):
    transaction = valid_transaction.copy()
    transaction.pop("V1")

    with pytest.raises(ValueError, match="Missing features"):
        predictor.predict_transaction(transaction)


def test_extra_feature_rejected(predictor, valid_transaction):
    transaction = valid_transaction.copy()
    transaction["ExtraFeature"] = 1.0

    with pytest.raises(ValueError, match="Unexpected features"):
        predictor.predict_transaction(transaction)


def test_non_mapping_input_rejected(predictor):
    with pytest.raises(TypeError, match="mapping"):
        predictor.predict_transaction([0.0] * 30)


@pytest.mark.parametrize(
    "invalid_value",
    [
        "invalid",
        True,
        float("nan"),
        float("inf"),
        -float("inf")
    ]
)
def test_invalid_numeric_values_rejected(
    predictor,
    valid_transaction,
    invalid_value
):
    transaction = valid_transaction.copy()
    transaction["V1"] = invalid_value

    with pytest.raises(ValueError):
        predictor.predict_transaction(transaction)


def test_numpy_boolean_rejected(predictor, valid_transaction):
    import numpy as np

    transaction = valid_transaction.copy()
    transaction["V1"] = np.bool_(True)

    with pytest.raises(ValueError, match="boolean"):
        predictor.predict_transaction(transaction)


def test_transaction_input_not_mutated(predictor, valid_transaction):
    original = valid_transaction.copy()

    predictor.predict_transaction(valid_transaction)

    assert valid_transaction == original


def test_prediction_independent_of_input_order(
    predictor,
    valid_transaction
):
    shuffled_transaction = dict(
        reversed(list(valid_transaction.items()))
    )

    original_result = predictor.predict_transaction(valid_transaction)
    shuffled_result = predictor.predict_transaction(shuffled_transaction)

    assert original_result["prediction"] == shuffled_result["prediction"]

    assert math.isclose(
        original_result["fraud_probability"],
        shuffled_result["fraud_probability"],
        rel_tol=0,
        abs_tol=1e-12
    )
