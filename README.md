# Loan Prediction MLOps Pipeline

This repository contains a complete MLOps lifecycle implementation for a Loan Prediction dataset. 

## Architecture Diagram

```mermaid
graph TD
    A[Raw Data] --> B[Preprocessing Script]
    B --> C[Processed Data]
    C --> D[Training Script]
    D --> E[MLflow Tracking]
    E --> F[Best Model Saved]
    F --> G[FastAPI Application]
    G --> H[End User / API Clients]
    
    subgraph Containerization
        G
    end
    
    subgraph CI/CD
        B
        D
        G
    end
```

## Project Structure

- `data/`: Contains raw and processed CSV files.
- `src/`: Source code for preprocessing and training.
  - `preprocessing.py`: Cleans data, handles missing values, and encodes features.
  - `train.py`: Trains models and tracks experiments with MLflow.
- `app/`: FastAPI application code.
  - `main.py`: Main API entry point with `/predict` endpoint.
- `models/`: Successfully trained and versioned models.
- `tests/`: Automated unit tests for the API.
- `.github/workflows/`: GitHub Actions for automated training on push.
- `Dockerfile`: Container definition for deployment.

## Getting Started

### 1. Prerequisites
- Python 3.12+
- Docker (optional)

### 2. Setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Run Pipeline
```bash
# Preprocess data
python src/preprocessing.py

# Train models
python src/train.py
```

### 4. Run API
```bash
uvicorn app.main:app --reload
```

### 5. Docker
```bash
docker build -t loan-prediction-api .
docker run -p 8000:8000 loan-prediction-api
```

## API Endpoint: `/predict`
**Method**: `POST`  
**Payload**:
```json
{
    "Gender": "Male",
    "Married": "Yes",
    "Dependents": "1",
    "Education": "Graduate",
    "Self_Employed": "No",
    "ApplicantIncome": 4583,
    "CoapplicantIncome": 1508,
    "LoanAmount": 128,
    "Loan_Amount_Term": 360,
    "Credit_History": 1.0,
    "Property_Area": "Rural"
}
```

## Experiment Tracking
Run `mlflow ui` to view the training metrics and model versions.
