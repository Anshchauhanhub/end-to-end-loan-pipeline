import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

def preprocess_data(input_path, output_dir):
    # Load data
    df = pd.read_csv(input_path)
    
    # Drop Loan_ID
    if 'Loan_ID' in df.columns:
        df = df.drop('Loan_ID', axis=1)
    
    # Handle Dependents (convert '3+' to 3)
    df['Dependents'] = df['Dependents'].replace('3+', 3)
    df['Dependents'] = pd.to_numeric(df['Dependents'], errors='coerce')
    
    # Missing value handling
    # Categorical: Fill with mode
    cat_columns = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
    for col in cat_columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    # Numerical: Fill with median
    num_columns = ['Dependents', 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']
    for col in num_columns:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    # Label Encoding for categorical features
    le_dict = {}
    for col in cat_columns:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
            le_dict[col] = le
            
    # Split features and target
    if 'Loan_Status' in df.columns:
        X = df.drop('Loan_Status', axis=1)
        y = df['Loan_Status']
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Save processed data
        os.makedirs(output_dir, exist_ok=True)
        X_train.to_csv(os.path.join(output_dir, 'X_train.csv'), index=False)
        X_test.to_csv(os.path.join(output_dir, 'X_test.csv'), index=False)
        y_train.to_csv(os.path.join(output_dir, 'y_train.csv'), index=False)
        y_test.to_csv(os.path.join(output_dir, 'y_test.csv'), index=False)
        
        # Save LabelEncoders for inference
        joblib.dump(le_dict, os.path.join(output_dir, 'label_encoders.joblib'))
        
        print(f"Data preprocessed and saved to {output_dir}")
    else:
        print("Loan_Status column not found in dataset")

if __name__ == "__main__":
    preprocess_data('data/train_u6lujuX_CVtuZ9i.csv', 'data/processed')
