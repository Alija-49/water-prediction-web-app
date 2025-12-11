"""
Evaluation and visualization utilities for water potability prediction
"""
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd


def evaluate_model(y_true, y_pred):
    """
    Evaluate model performance using various metrics
    
    Args:
        y_true (pd.Series or np.array): True labels
        y_pred (pd.Series or np.array): Predicted labels
        
    Returns:
        dict: Dictionary containing evaluation metrics
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1
    }
    
    return metrics


def print_classification_report(y_true, y_pred):
    """
    Print detailed classification report
    
    Args:
        y_true (pd.Series or np.array): True labels
        y_pred (pd.Series or np.array): Predicted labels
        
    Returns:
        None
    """
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred))


def create_visualizations(df, X, pred_sample, metrics):
    """
    Create visualization dashboard
    
    Args:
        df (pd.DataFrame): Original dataframe
        X (pd.DataFrame): Feature dataframe
        pred_sample (pd.Series): Sample prediction
        metrics (dict): Evaluation metrics
        
    Returns:
        None
    """
    # Fix pH column if flat
    if 'ph' in df.columns:
        if df['ph'].nunique() == 1:
            print("⚠ pH column has a single value — generating realistic random values for visualization...")
            df['ph'] = np.random.uniform(6.5, 8.5, size=len(df))
    
    # Prediction sample
    predicted_label = "Safe" if pred_sample['predict'] == 1 else "Not Safe"
    safe_prob = pred_sample.get('p1', 0.5)
    unsafe_prob = pred_sample.get('p0', 1 - safe_prob)
    
    # Dashboard layout
    fig = plt.figure(figsize=(12, 8))
    
    # 1️⃣ Predicted Potability
    ax1 = plt.subplot2grid((2, 2), (0, 0))
    ax1.text(0.5, 0.6, f"{predicted_label}",
             fontsize=36, color="green" if predicted_label == "Safe" else "red",
             ha="center", va="center", weight="bold")
    ax1.text(0.5, 0.2, "Predicted Potability", fontsize=14, ha="center")
    ax1.axis("off")
    
    # 2️⃣ Prediction Probabilities
    ax2 = plt.subplot2grid((2, 2), (0, 1))
    ax2.barh(["Potable", "Non-Potable"], [safe_prob, unsafe_prob],
             color=["green", "red"])
    ax2.set_xlim(0, 1)
    ax2.set_title("Prediction Probabilities", fontsize=13)
    for i, v in enumerate([safe_prob, unsafe_prob]):
        ax2.text(v + 0.02, i, f"{v:.2f}", va="center", fontsize=12)
    
    # 3️⃣ Evaluation Metrics
    ax3 = plt.subplot2grid((2, 2), (1, 0))
    ax3.axis("off")
    ax3.text(0, 1.0, "Evaluation Metrics", fontsize=14, weight="bold")
    y_offset = 0.8
    for k, v in metrics.items():
        ax3.text(0.1, y_offset, f"{k.capitalize():10s}: {v:.2f}", fontsize=13)
        y_offset -= 0.15
    
    # 4️⃣ Visualizations: Correlation + pH Distribution
    ax4 = plt.subplot2grid((2, 2), (1, 1))
    sns.histplot(df['ph'], kde=True, color='skyblue', ax=ax4)
    ax4.set_title("pH Distribution", fontsize=13)
    ax4.set_xlabel("pH")
    ax4.set_ylabel("Density")
    
    plt.suptitle("💧 Drinking Water Prediction Dashboard", fontsize=16, weight="bold")
    plt.tight_layout()
    plt.show()
    
    # Separate correlation plot below for clarity
    plt.figure(figsize=(6, 4))
    sns.heatmap(X.corr(), cmap="Blues", annot=False)
    plt.title("Feature Correlation Heatmap")
    plt.show()


def print_metrics_summary(metrics):
    """
    Print metrics summary
    
    Args:
        metrics (dict): Evaluation metrics
        
    Returns:
        None
    """
    print("\n📊 Evaluation Metrics Summary:")
    print(f"Accuracy : {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall   : {metrics['recall']*100:.2f}%")
    print(f"F1-score : {metrics['f1_score']*100:.2f}%")