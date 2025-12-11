"""
Drinking Water Potability Prediction App using H2O AutoML or Scikit-learn
"""
import os
import sys
import argparse
import pandas as pd

# Add the project root to the Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.preprocessing import (
    load_and_clean_data,
    fill_missing_numeric_data,
    compute_potability,
    add_probability_column
)

# Try to import H2O modules, fallback to sklearn if not available
try:
    from model.h2o_automl import (
        initialize_h2o_cluster,
        prepare_data_for_training,
        train_automl_model,
        make_predictions
    )
    H2O_AVAILABLE = True
except ImportError:
    H2O_AVAILABLE = False
    print("⚠ H2O not available, using scikit-learn as fallback")

from model.sklearn_model import (
    train_sklearn_model,
    evaluate_sklearn_model,
    predict_with_probability
)

from utils.evaluation import (
    evaluate_model,
    print_classification_report,
    create_visualizations,
    print_metrics_summary
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


def main(input_file, output_dir="./output", use_h2o=False):
    """
    Main function to run the water potability prediction app
    
    Args:
        input_file (str): Path to the input CSV file
        output_dir (str): Directory to save output files
        use_h2o (bool): Whether to use H2O AutoML (requires Java) or scikit-learn
        
    Returns:
        None
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    print("💧 Drinking Water Potability Prediction App")
    print("=" * 50)
    
    # Step 1: Load and clean data
    print("\n1️⃣ Loading and cleaning data...")
    df = load_and_clean_data(input_file)
    
    # Step 2: Fill missing numeric data
    print("\n2️⃣ Filling missing numeric data...")
    df = fill_missing_numeric_data(df)
    
    # Step 3: Compute potability
    print("\n3️⃣ Computing potability based on WHO/BIS limits...")
    df = compute_potability(df)
    
    # Step 4: Add probability column
    print("\n4️⃣ Adding probability column...")
    df = add_probability_column(df)
    
    # Step 5: Train/Test Split
    print("\n5️⃣ Creating train/test split...")
    X = df.select_dtypes(include=['number']).drop(columns=['potability','probability'], errors='ignore')
    y = df['potability']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Save train/test data
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)
    
    train_csv_path = os.path.join(output_dir, "train.csv")
    test_csv_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)
    
    print(f"✅ Train data saved to: {train_csv_path}")
    print(f"✅ Test data saved to: {test_csv_path}")
    
    # Check if user wants to use H2O and it's available
    if use_h2o and H2O_AVAILABLE:
        print("\n6️⃣ Using H2O AutoML for prediction...")
        run_h2o_prediction(train_csv_path, test_csv_path, train_df, test_df, X_train, X_test, y_train, y_test, df, X, output_dir)
    else:
        print("\n6️⃣ Using scikit-learn for prediction (fallback)...")
        run_sklearn_prediction(X_train, X_test, y_train, y_test, df, X, output_dir)
    
    print("\n✅ Water potability prediction app completed successfully!")


def run_h2o_prediction(train_csv_path, test_csv_path, train_df, test_df, X_train, X_test, y_train, y_test, df, X, output_dir):
    """
    Run prediction using H2O AutoML
    """
    # Step 7: Initialize H2O cluster
    print("\n7️⃣ Initializing H2O cluster...")
    initialize_h2o_cluster()
    
    # Step 8: Prepare data for training
    print("\n8️⃣ Preparing data for H2O AutoML...")
    train_h2o, test_h2o, x_features, y_target = prepare_data_for_training(
        train_csv_path, test_csv_path
    )
    
    # Step 9: Train AutoML model
    print("\n9️⃣ Training H2O AutoML model...")
    aml = train_automl_model(train_h2o, x_features, y_target, max_models=10, seed=1)
    
    # Step 10: Show leaderboard
    print("\n🏆 AutoML Leaderboard:")
    print(aml.leaderboard.head())
    
    # Step 11: Make predictions
    print("\n🔟 Making predictions on test data...")
    pred = make_predictions(aml, test_h2o)
    y_pred = pred['predict'].astype(int)
    y_true = test_h2o[y_target].as_data_frame().astype(int)
    
    # Step 12: Evaluate model
    print("\n1️⃣1️⃣ Evaluating model performance...")
    metrics = evaluate_model(y_true, y_pred)
    
    print(f"\n✅ Test Accuracy: {metrics['accuracy']*100:.2f}%")
    print_metrics_summary(metrics)
    print_classification_report(y_true, y_pred)
    
    # Step 13: Save output
    output_csv_path = os.path.join(output_dir, "water_with_potability_probability.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"\n💾 Saved output to: {output_csv_path}")
    
    # Step 14: Create visualizations
    print("\n🎨 Generating visualization dashboard...")
    create_visualizations(df, X, pred.iloc[0], metrics)


def run_sklearn_prediction(X_train, X_test, y_train, y_test, df, X, output_dir):
    """
    Run prediction using scikit-learn as fallback
    """
    # Step 7: Train scikit-learn model
    print("\n7️⃣ Training scikit-learn model...")
    model = train_sklearn_model(X_train, y_train, model_type="random_forest")
    
    # Step 8: Make predictions
    print("\n8️⃣ Making predictions on test data...")
    results = evaluate_sklearn_model(model, X_test, y_test)
    pred_df = predict_with_probability(model, X_test)
    
    print(f"\n✅ Test Accuracy: {results['accuracy']*100:.2f}%")
    
    # Calculate additional metrics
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
    
    print_metrics_summary(metrics)
    print("\nClassification Report:")
    print(results['classification_report'])
    
    # Step 9: Save output
    output_csv_path = os.path.join(output_dir, "water_with_potability_probability.csv")
    df.to_csv(output_csv_path, index=False)
    print(f"\n💾 Saved output to: {output_csv_path}")
    
    # Step 10: Create visualizations
    print("\n🎨 Generating visualization dashboard...")
    create_visualizations(df, X, pred_df.iloc[0], metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Drinking Water Potability Prediction App")
    parser.add_argument(
        "--input-file",
        type=str,
        required=True,
        help="Path to the input CSV file containing water quality data"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./output",
        help="Directory to save output files (default: ./output)"
    )
    parser.add_argument(
        "--use-h2o",
        action="store_true",
        help="Use H2O AutoML instead of scikit-learn (requires Java)"
    )
    
    args = parser.parse_args()
    main(args.input_file, args.output_dir, args.use_h2o)