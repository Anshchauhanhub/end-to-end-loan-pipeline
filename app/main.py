from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Loan Prediction API", description="API to predict loan eligibility", version="1.0.0")

# Load model and encoders
MODEL_PATH = 'models/best_model.joblib'
ENCODER_PATH = 'data/processed/label_encoders.joblib'

if os.path.exists(MODEL_PATH) and os.path.exists(ENCODER_PATH):
    model = joblib.load(MODEL_PATH)
    label_encoders = joblib.load(ENCODER_PATH)
    logger.info("Model and Encoders loaded successfully")
else:
    logger.error("Model or Encoders not found")
    model = None
    label_encoders = None

class LoanInput(BaseModel):
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: float
    Property_Area: str

@app.get("/")
def read_root():
    return {"message": "Welcome to the Loan Prediction API"}

@app.post("/predict")
def predict(input_data: LoanInput):
    if model is None or label_encoders is None:
        raise HTTPException(status_code=500, detail="Model or Encoders not loaded")
    
    try:
        data = input_data.dict()
        df = pd.DataFrame([data])
        
        # Preprocessing
        # Handle Dependents
        df['Dependents'] = df['Dependents'].replace('3+', 3)
        df['Dependents'] = pd.to_numeric(df['Dependents'], errors='coerce').fillna(0)
        
        # Categorical Encoding
        cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area']
        for col in cat_cols:
            if col in label_encoders:
                le = label_encoders[col]
                # Handle unseen categories by taking the first one if needed, or error
                try:
                    df[col] = le.transform(df[col])
                except ValueError:
                    # Generic handle for unseen: use mode or default
                    df[col] = le.transform([le.classes_[0]])[0]
        
        # Prediction
        prediction = model.predict(df)
        prediction_label = "Y" if prediction[0] == 1 else "N"
        
        logger.info(f"Prediction made: {prediction_label} for input: {data}")
        
        return {
            "prediction": prediction_label,
            "probability": float(model.predict_proba(df)[0][1]) if hasattr(model, "predict_proba") else None
        }
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
