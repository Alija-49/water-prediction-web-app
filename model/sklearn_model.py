"""
Scikit-learn model for water potability prediction (fallback for when H2O is not available)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
import numpy as np


def train_sklearn_model(X_train, y_train, model_type="random_forest"):
    """
    Train a scikit-learn model for water potability prediction
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training labels
        model_type (str): Type of model to train ('random_forest', 'logistic_regression', 'svm')
        
    Returns:
        sklearn model: Trained model
    """
    if model_type == "random_forest":
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == "logistic_regression":
        model = LogisticRegression(random_state=42, max_iter=1000)
    elif model_type == "svm":
        model = SVC(random_state=42, probability=True)
    else:
        raise ValueError("Unsupported model type. Choose from 'random_forest', 'logistic_regression', 'svm'")
        
    model.fit(X_train, y_train)
    return model


def evaluate_sklearn_model(model, X_test, y_test):
    """
    Evaluate a scikit-learn model
    
    Args:
        model (sklearn model): Trained model
        X_test (pd.DataFrame): Test features
        y_test (pd.Series): Test labels
        
    Returns:
        dict: Evaluation results
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    results = {
        "accuracy": accuracy,
        "predictions": y_pred,
        "classification_report": classification_report(y_test, y_pred)
    }
    
    return results


def predict_with_probability(model, X):
    """
    Make predictions with probability scores
    
    Args:
        model (sklearn model): Trained model
        X (pd.DataFrame): Features to predict
        
    Returns:
        pd.DataFrame: Predictions with probabilities
    """
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)
    
    # Create a DataFrame with predictions and probabilities
    result = pd.DataFrame({
        'predict': predictions,
        'p0': probabilities[:, 0],  # Probability of class 0 (not potable)
        'p1': probabilities[:, 1]   # Probability of class 1 (potable)
    })
    
    return result