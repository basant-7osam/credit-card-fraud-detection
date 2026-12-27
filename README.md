# Credit Card Fraud Detection

An end-to-end Machine Learning project for detecting fraudulent credit card transactions using data analysis, class imbalance handling, model optimization, explainable AI, and deployment.

## Project Overview

Credit card fraud detection is a highly imbalanced binary classification problem. The objective of this project is to develop a machine learning model that can identify fraudulent transactions while maintaining a practical balance between detecting fraud and minimizing false alarms.

The project covers the complete machine learning lifecycle, from exploratory data analysis and preprocessing to model development, evaluation, explainability, API integration, frontend development, automated testing, and Docker deployment.

## Dataset

The project uses a credit card transactions dataset with the following characteristics:

| Description | Value |
|---|---:|
| Total Transactions | 284,807 |
| Legitimate Transactions | 284,315 |
| Fraudulent Transactions | 492 |
| Input Features | 30 |
| Fraud Percentage | 0.1727% |

**Features:**
- `Time`: Seconds elapsed between each transaction and the first transaction.
- `V1` to `V28`: PCA-transformed numerical features.
- `Amount`: Transaction amount.
- `Class`: Target variable (0 = Legitimate, 1 = Fraudulent).

Expected dataset location: `data/raw/creditcard.csv`

## Project Workflow

The project was developed through the following phases:

1. Problem Definition
2. Exploratory Data Analysis (EDA)
3. Data Splitting
4. Data Preprocessing and Feature Engineering
5. Baseline Model Development
6. Classical Machine Learning Comparison
7. Class Imbalance Handling
8. Hyperparameter and Threshold Optimization
9. Final Model Evaluation and Explainability
10. Model Packaging and Deployment

## Data Splitting and Leakage Prevention

The dataset was divided into three independent subsets:

| Dataset | Transactions |
|---|---:|
| Training | 199,391 |
| Validation | 42,688 |
| Testing | 42,728 |

Data leakage prevention was considered throughout the workflow:
- The test set was kept separate during model selection and optimization.
- Preprocessing was fitted using training data only.
- Resampling was applied only to training data.
- Validation data was used for model selection and threshold optimization.
- The test set was reserved for final evaluation.

## Final Model

**Selected Model:** Tuned Random Forest + Random Oversampling

- Framework: Scikit-learn
- Random State: 42
- Classification Threshold: 0.32
- Threshold Selection Metric: Validation F1-score

The final model includes its preprocessing pipeline, so external preprocessing is not required during inference.

### Preprocessing

- `Time`: StandardScaler
- `Amount`: Logarithmic transformation using `log1p`, followed by StandardScaler.
- `V1`–`V28`: StandardScaler

## Final Model Evaluation

The final model was evaluated using the untouched test set.

| Metric | Test Score |
|---|---:|
| Precision | 0.8261 |
| Recall | 0.7917 |
| F1-score | 0.8085 |
| PR-AUC | 0.8103 |
| ROC-AUC | 0.9420 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 42,644 | 12 |
| Actual Fraud | 15 | 57 |

The model successfully detected 57 out of 72 fraudulent transactions, with 12 false positive predictions.

Precision, Recall, F1-score, and PR-AUC were emphasized because of the severe class imbalance.

## Model Explainability

SHAP (SHapley Additive exPlanations) was used with TreeExplainer to understand the contribution of individual features to model predictions.

The explainability analysis includes:
- Global feature importance.
- SHAP summary plots.
- Feature contribution analysis.

SHAP results help explain model behavior but do not establish causal relationships.

## Application and Deployment

The final model was integrated into a complete application consisting of:

### FastAPI Backend
- Model loading and prediction.
- Input validation.
- Fraud probability calculation.
- Configurable classification threshold.
- Health-check endpoint.
- Interactive API documentation.

Available endpoints:
- `GET /`
- `GET /health`
- `POST /predict`

### Streamlit Frontend

The web interface supports:
- Single transaction prediction.
- Batch prediction through CSV upload.
- Fraud probability display.
- Classification results.
- Sample CSV download.

### Docker Deployment

The application is containerized using Docker Compose with two services:
- FastAPI backend.
- Streamlit frontend.

The services communicate through the Docker Compose network.

## Project Structure

```text
credit card fraud detection/
├── app/
│   ├── api/
│   │   └── main.py
│   └── streamlit/
│       ├── app.py
│       └── sample_transaction.csv
├── configs/
│   └── model_config.json
├── data/
│   ├── raw/
│   └── processed/
│       └── splits/
├── docker/
│   ├── requirements-api.txt
│   └── requirements-streamlit.txt
├── models/
│   ├── baseline/
│   ├── classical/
│   ├── imbalance/
│   ├── optimized/
│   └── preprocessing/
├── notebooks/
├── reports/
│   ├── experiments/
│   ├── figures/
│   └── metrics/
├── src/
│   └── prediction.py
├── tests/
│   ├── test_api.py
│   ├── test_prediction.py
│   └── test_streamlit.py
├── .dockerignore
├── Dockerfile.api
├── Dockerfile.streamlit
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- SHAP
- FastAPI
- Streamlit
- Docker
- Pytest

## Installation

Clone the repository:

```bash
git clone https://github.com/basant-7osam/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Make sure the dataset is available at `data/raw/creditcard.csv`.

## Running Locally

### 1. Start the FastAPI Backend

```bash
uvicorn app.api.main:app --reload --host 127.0.0.1 --port 8000
```

API base URL:

`http://localhost:8000`

Interactive API documentation:

`http://localhost:8000/docs`

Health check:

`http://localhost:8000/health`

### 2. Start the Streamlit Frontend

Open another terminal and execute:

```bash
streamlit run app/streamlit/app.py
```

Streamlit application:

`http://localhost:8501`

## Running with Docker

Make sure Docker Desktop is running.

Build and start the containers:

```bash
docker compose up -d --build
```

Check running services:

```bash
docker compose ps
```

Access the application:

| Service | URL |
|---|---|
| Streamlit Frontend | http://localhost:8501 |
| FastAPI Backend | http://localhost:8000 |
| API Documentation | http://localhost:8000/docs |

Check API health:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/health" -Method Get
```

Stop the containers:

```bash
docker compose down
```

## API Prediction

The prediction endpoint accepts a JSON request containing the 30 required numerical features.

**Endpoint:**

`POST /predict`

The API validates the input and returns:
- Predicted class.
- Prediction label.
- Fraud probability.
- Classification threshold.
- Fraud classification result.

The prediction pipeline rejects missing or unexpected features, non-numeric values, invalid numerical values, and negative transaction time or amount.

## Automated Testing

Automated tests were implemented for:

- Prediction pipeline.
- API endpoints and input validation.
- Streamlit application behavior.

**Test Results: 44 passed**

Run the tests using:

```bash
pytest -v
```

## Limitations

- The dataset is highly imbalanced.
- The test set contains only 72 fraudulent transactions.
- Features `V1`–`V28` are PCA-transformed, limiting direct interpretation.
- The selected threshold is based on validation performance.
- Model explanations do not imply causal relationships.

## Future Improvements

- Evaluate performance on additional real-world transaction datasets.
- Implement model monitoring and data drift detection.
- Explore alternative anomaly detection techniques.
- Add authentication and production monitoring.
- Improve deployment scalability.

## Conclusion

This project demonstrates a complete end-to-end machine learning workflow for credit card fraud detection, combining data analysis, machine learning, class imbalance handling, hyperparameter optimization, explainable AI, API development, frontend integration, automated testing, and Docker deployment.

