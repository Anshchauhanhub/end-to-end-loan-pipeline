import pandas as pd
import numpy as np
import os
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

def eval_metrics(actual, pred):
    accuracy = accuracy_score(actual, pred)
    precision = precision_score(actual, pred)
    recall = recall_score(actual, pred)
    f1 = f1_score(actual, pred)
    return accuracy, precision, recall, f1

def train_model():
    # Load processed data
    X_train = pd.read_csv('data/processed/X_train.csv')
    X_test = pd.read_csv('data/processed/X_test.csv')
    y_train = pd.read_csv('data/processed/y_train.csv').values.ravel()
    y_test = pd.read_csv('data/processed/y_test.csv').values.ravel()

    # Define models
    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    best_f1 = 0
    best_model_name = ""

    for name, model in models.items():
        with mlflow.start_run(run_name=name):
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            predictions = model.predict(X_test)
            
            # Metrics
            (accuracy, precision, recall, f1) = eval_metrics(y_test, predictions)
            
            print(f"Model: {name}")
            print(f"  Accuracy: {accuracy}")
            print(f"  Precision: {precision}")
            print(f"  Recall: {recall}")
            print(f"  F1: {f1}")

            # Log parameters and metrics
            if name == "RandomForest":
                mlflow.log_param("n_estimators", 100)
            
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1", f1)

            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            # Keep track of the best model
            if f1 > best_f1:
                best_f1 = f1
                best_model_name = name
                # Save the best model locally for API
                os.makedirs('models', exist_ok=True)
                joblib.dump(model, 'models/best_model.joblib')

    print(f"Best model: {best_model_name} with F1: {best_f1}")

if __name__ == "__main__":
    train_model()
