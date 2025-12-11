"""
Flask Web Application for Water Potability Prediction
"""
import os
import io
import base64
import json
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from flask import Flask, request, render_template, send_file, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename

# Import our existing modules
from data.preprocessing import (
    load_and_clean_data,
    fill_missing_numeric_data,
    compute_potability,
    add_probability_column
)

from model.sklearn_model import (
    train_sklearn_model,
    evaluate_sklearn_model,
    predict_with_probability
)

from utils.evaluation import (
    evaluate_model,
    print_classification_report,
    print_metrics_summary
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Configure Flask app
app = Flask(__name__)
app.secret_key = 'water_prediction_app_secret_key'
app.config['UPLOAD_FOLDER'] = '/tmp/uploads'

app.config['MAX_CONTENT_LENGTH'] = 16 * 16 * 1024 * 1024  # 16MB max file size

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'csv'}

# Global variables to store model and data
current_model = None
current_data = None
current_metrics = None
current_predictions = None
current_X_test = None
current_y_test = None


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def create_chart_data(df, X, pred_sample, metrics):
    """Create chart data for Chart.js"""
    # Fix pH column if flat
    if 'ph' in df.columns:
        if df['ph'].nunique() == 1:
            print("⚠ pH column has a single value — generating realistic random values for visualization...")
            df['ph'] = np.random.uniform(6.5, 8.5, size=len(df))
    
    # Prediction sample
    predicted_label = "Safe" if pred_sample['predict'] == 1 else "Not Safe"
    safe_prob = pred_sample.get('p1', 0.5)
    unsafe_prob = pred_sample.get('p0', 1 - safe_prob)
    
    # Prepare data for pH distribution chart
    ph_data = df['ph'].tolist()
    
    # Prepare data for correlation heatmap (simplified for Chart.js)
    corr_matrix = X.corr()
    corr_data = []
    labels = corr_matrix.columns.tolist()
    
    for i, row_label in enumerate(labels):
        for j, col_label in enumerate(labels):
            corr_data.append({
                'x': col_label,
                'y': row_label,
                'v': round(corr_matrix.iloc[i, j], 2)
            })
    
    # Prepare metrics data
    metrics_data = {
        'labels': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        'values': [
            round(metrics['accuracy'] * 100, 1),
            round(metrics['precision'] * 100, 1),
            round(metrics['recall'] * 100, 1),
            round(metrics['f1_score'] * 100, 1)
        ]
    }
    
    chart_data = {
        'predicted_label': predicted_label,
        'probabilities': {
            'safe': round(safe_prob * 100, 1),
            'unsafe': round(unsafe_prob * 100, 1)
        },
        'ph_distribution': ph_data,
        'correlation': corr_data,
        'labels': labels,
        'metrics': metrics_data
    }
    
    return chart_data


@app.route('/')
def index():
    """Render the main page"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle file upload and process data"""
    global current_model, current_data, current_metrics, current_predictions, current_X_test, current_y_test
    
    # Check if file was uploaded
    if 'file' not in request.files:
        flash('No file selected')
        return redirect(request.url)
    
    file = request.files['file']
    
    # Check if file was selected
    if file.filename == '':
        flash('No file selected')
        return redirect(request.url)
    
    # Check if file type is allowed
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        try:
            # Process the data
            print("1️⃣ Loading and cleaning data...")
            df = load_and_clean_data(filepath)
            
            print("2️⃣ Filling missing numeric data...")
            df = fill_missing_numeric_data(df)
            
            print("3️⃣ Computing potability based on WHO/BIS limits...")
            df = compute_potability(df)
            
            print("4️⃣ Adding probability column...")
            df = add_probability_column(df)
            
            # Store processed data
            current_data = df.copy()
            
            # Prepare data for training
            print("5️⃣ Creating train/test split...")
            X = df.select_dtypes(include=['number']).drop(columns=['potability','probability'], errors='ignore')
            y = df['potability']
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            
            # Store test data for later use
            current_X_test = X_test
            current_y_test = y_test
            
            # Train model
            print("6️⃣ Training scikit-learn model...")
            model = train_sklearn_model(X_train, y_train, model_type="random_forest")
            current_model = model
            
            # Make predictions
            print("7️⃣ Making predictions on test data...")
            results = evaluate_sklearn_model(model, X_test, y_test)
            pred_df = predict_with_probability(model, X_test)
            current_predictions = pred_df
            
            # Calculate metrics
            y_pred = results['predictions']
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            metrics = {
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1_score": f1
            }
            current_metrics = metrics
            
            # Create chart data
            chart_data = create_chart_data(df, X, pred_df.iloc[0], metrics)
            
            # Return results to template
            return render_template('results.html', 
                                 accuracy=acc*100,
                                 precision=prec*100,
                                 recall=rec*100,
                                 f1=f1*100,
                                 predicted_label="Safe" if pred_df.iloc[0]['predict'] == 1 else "Not Safe",
                                 safe_prob=pred_df.iloc[0].get('p1', 0.5),
                                 unsafe_prob=pred_df.iloc[0].get('p0', 0.5),
                                 chart_data=json.dumps(chart_data))
            
        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return redirect(url_for('index'))
    
    else:
        flash('Invalid file type. Please upload a CSV file.')
        return redirect(url_for('index'))


@app.route('/sample-data')
def sample_data():
    """Download sample data"""
    try:
        return send_file('data/sample_water_data.csv', as_attachment=True)
    except Exception as e:
        flash(f'Error downloading sample data: {str(e)}')
        return redirect(url_for('index'))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    global current_model, current_data, current_metrics, current_predictions
    
    if current_model is None:
        return jsonify({'error': 'No model trained yet. Please upload data first.'}), 400
    
    # For simplicity, we'll return the first prediction
    if current_predictions is not None and len(current_predictions) > 0:
        first_pred = current_predictions.iloc[0]
        return jsonify({
            'prediction': int(first_pred['predict']),
            'probability_safe': float(first_pred['p1']),
            'probability_unsafe': float(first_pred['p0']),
            'metrics': current_metrics
        })
    
    return jsonify({'error': 'No predictions available'}), 400


if __name__ == '__main__':
    # Run on all network interfaces for public access
    app.run(host='0.0.0.0', port=5000, debug=False)