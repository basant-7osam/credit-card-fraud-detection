import json
from pathlib import Path
from collections.abc import Mapping

import joblib
import numpy as np
import pandas as pd


class FraudPredictor:
    """Reusable prediction interface for the packaged fraud detection model."""

    def __init__(self, config_path=None):
        project_root = Path(__file__).resolve().parents[1]

        if config_path is None:
            config_path = project_root / "configs" / "model_config.json"
        else:
            config_path = Path(config_path).resolve()

        if not config_path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = json.load(file)

        model_relative_path = self.config["model"]["artifact_path"]
        model_path = project_root / model_relative_path

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        self.model = joblib.load(model_path)

        self.features = self.config["input_schema"]["features"]
        self.threshold = float(self.config["prediction"]["threshold"])

        self.positive_class = self.config["prediction"]["positive_class"]
        self.negative_class = self.config["prediction"]["negative_class"]

        self.positive_label = self.config["prediction"]["positive_label"]
        self.negative_label = self.config["prediction"]["negative_label"]

        self.probability_column = int(
            self.config["prediction"]["probability_column"]
        )

        if len(self.features) != self.config["input_schema"]["feature_count"]:
            raise ValueError("Configured feature count is inconsistent.")

        if list(self.model.feature_names_in_) != self.features:
            raise ValueError("Model and configuration feature schemas differ.")

        model_classes = list(
            self.model.named_steps["classifier"].classes_
        )

        if (
            self.positive_class not in model_classes
            or self.negative_class not in model_classes
        ):
            raise ValueError("Configured class labels do not match the model.")

        if model_classes[self.probability_column] != self.positive_class:
            raise ValueError("Probability column does not match positive class.")

    def _validate_transaction(self, transaction):
        if not isinstance(transaction, Mapping):
            raise TypeError("Transaction must be a dictionary-like mapping.")

        missing_features = [
            feature for feature in self.features
            if feature not in transaction
        ]

        extra_features = [
            feature for feature in transaction
            if feature not in self.features
        ]

        if missing_features:
            raise ValueError(
                f"Missing features: {missing_features}"
            )

        if extra_features:
            raise ValueError(
                f"Unexpected features: {extra_features}"
            )

        ordered_values = []

        for feature in self.features:
            value = transaction[feature]

            if isinstance(value, (bool, np.bool_)):
                raise ValueError(
                    f"Feature '{feature}' must be numeric, not boolean."
                )

            try:
                numeric_value = float(value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Feature '{feature}' must contain a numeric value."
                ) from None

            if not np.isfinite(numeric_value):
                raise ValueError(
                    f"Feature '{feature}' must be finite."
                )

            ordered_values.append(numeric_value)

        return pd.DataFrame(
            [ordered_values],
            columns=self.features
        )

    def predict_transaction(self, transaction):
        """Validate one transaction and return its fraud prediction."""

        transaction_df = self._validate_transaction(transaction)

        probabilities = self.model.predict_proba(transaction_df)[0]

        fraud_probability = float(
            probabilities[self.probability_column]
        )

        prediction = (
            self.positive_class
            if fraud_probability >= self.threshold
            else self.negative_class
        )

        is_fraud = prediction == self.positive_class

        return {
            "prediction": int(prediction),
            "label": self.positive_label if is_fraud else self.negative_label,
            "fraud_probability": fraud_probability,
            "threshold": self.threshold,
            "is_fraud": bool(is_fraud)
        }
