
import json
import math
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st


API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
)

API_HEALTH_URL = f"{API_BASE_URL}/health"
API_PREDICT_URL = f"{API_BASE_URL}/predict"

FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

st.title("Credit Card Fraud Detection")
st.caption("Machine Learning-powered transaction risk assessment")

st.markdown(
    """
    This application sends transaction data to the FastAPI prediction service.
    The optimized model evaluates the transaction and returns its prediction.
    """
)


def check_api_connection():
    try:
        response = requests.get(API_HEALTH_URL, timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.RequestException:
        return None


def validate_transaction(data):
    if not isinstance(data, dict):
        raise ValueError("Transaction must be a JSON object.")

    missing = [feature for feature in FEATURES if feature not in data]
    extra = [feature for feature in data if feature not in FEATURES]

    if missing:
        raise ValueError(f"Missing features: {missing}")

    if extra:
        raise ValueError(f"Unexpected features: {extra}")

    validated = {}

    for feature in FEATURES:
        value = data[feature]

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{feature} must be numeric.")

        if not math.isfinite(float(value)):
            raise ValueError(f"{feature} must be finite.")

        validated[feature] = float(value)

    if validated["Time"] < 0:
        raise ValueError("Time cannot be negative.")

    if validated["Amount"] < 0:
        raise ValueError("Amount cannot be negative.")

    return validated


def predict_transaction(transaction):
    response = requests.post(
        API_PREDICT_URL,
        json=transaction,
        timeout=30
    )
    response.raise_for_status()
    return response.json()


def display_prediction(result):
    prediction = result["prediction"]
    probability = result["fraud_probability"]

    st.divider()
    st.subheader("Prediction Result")

    col1, col2, col3 = st.columns(3)

    with col1:
        if prediction == 1:
            st.error("Fraudulent Transaction")
        else:
            st.success("Legitimate Transaction")

    with col2:
        st.metric(
            "Fraud Probability",
            f"{probability:.2%}"
        )

    with col3:
        st.metric(
            "Decision Threshold",
            f"{result['threshold']:.2f}"
        )

    st.progress(min(max(probability, 0.0), 1.0))

    st.write(f"**Prediction:** {result['label']}")
    st.write(f"**Is Fraud:** {result['is_fraud']}")


def handle_prediction(transaction):
    try:
        validated = validate_transaction(transaction)

        with st.spinner("Analyzing transaction..."):
            result = predict_transaction(validated)

        display_prediction(result)

    except ValueError as error:
        st.error(f"Input validation error: {error}")

    except requests.HTTPError as error:
        status_code = (
            error.response.status_code
            if error.response is not None
            else "Unknown"
        )

        try:
            details = error.response.json()
        except (ValueError, AttributeError):
            details = str(error)

        st.error(f"API request failed ({status_code}): {details}")

    except requests.RequestException as error:
        st.error(f"Could not connect to the API: {error}")

    except (KeyError, TypeError) as error:
        st.error(f"Unexpected API response: {error}")


# Sidebar: API status
st.sidebar.header("API Status")

health_data = check_api_connection()

if health_data and health_data.get("model_loaded"):
    st.sidebar.success("API Connected")
    st.sidebar.write(f"Model: {health_data.get('model_name', 'Unknown')}")
    st.sidebar.write(
        f"Threshold: {health_data.get('threshold', 'Unknown')}"
    )
else:
    st.sidebar.error("API Unavailable")
    st.sidebar.info(
        "Start FastAPI before submitting transactions."
    )

st.sidebar.divider()
st.sidebar.caption("Credit Card Fraud Detection Project")


# Main input interface
st.subheader("Transaction Input")

input_method = st.radio(
    "Choose input method",
    ["JSON Input", "CSV Upload"],
    horizontal=True
)

if input_method == "JSON Input":
    example_transaction = {
        feature: 0.0 for feature in FEATURES
    }

    example_transaction["Time"] = 50000.0
    example_transaction["Amount"] = 25.0

    with st.expander("View JSON format example"):
        st.code(
            json.dumps(example_transaction, indent=4),
            language="json"
        )

    json_input = st.text_area(
        "Paste transaction JSON",
        height=300,
        placeholder="Paste a JSON object containing all 30 features..."
    )

    if st.button("Analyze Transaction", type="primary"):
        if not json_input.strip():
            st.warning("Please enter transaction JSON.")
        else:
            try:
                transaction = json.loads(json_input)
                handle_prediction(transaction)
            except json.JSONDecodeError as error:
                st.error(f"Invalid JSON: {error}")


else:
    uploaded_file = st.file_uploader(
        "Upload a CSV file containing one transaction",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            dataframe = pd.read_csv(uploaded_file)

            st.write("Uploaded Transaction")
            st.dataframe(dataframe, use_container_width=True)

            if len(dataframe) != 1:
                st.error(
                    "The CSV file must contain exactly one transaction."
                )
            elif st.button("Analyze Transaction", type="primary"):
                transaction = dataframe.iloc[0].to_dict()
                handle_prediction(transaction)

        except Exception as error:
            st.error(f"Could not read CSV file: {error}")


st.divider()
st.caption(
    "Educational project — predictions are model outputs and should not "
    "be treated as definitive financial decisions."
)
