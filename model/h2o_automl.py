"""
H2O AutoML model for water potability prediction
"""
import h2o
from h2o.automl import H2OAutoML
import pandas as pd


def initialize_h2o_cluster():
    """
    Initialize H2O cluster
    
    Returns:
        None
    """
    try: 
        h2o.shutdown(prompt=False)
    except: 
        pass
    
    h2o.init(nthreads=-1, max_mem_size="4G")


def prepare_data_for_training(train_csv_path, test_csv_path):
    """
    Prepare data for H2O AutoML training
    
    Args:
        train_csv_path (str): Path to training CSV
        test_csv_path (str): Path to test CSV
        
    Returns:
        tuple: (train_h2o_frame, test_h2o_frame, feature_columns, target_column)
    """
    # Import data to H2O
    train = h2o.import_file(train_csv_path)
    test = h2o.import_file(test_csv_path)
    
    # Define target and features
    y = 'potability'
    x = [c for c in train.columns if c != y]
    
    # Convert target to factor
    train[y] = train[y].asfactor()
    test[y] = test[y].asfactor()
    
    return train, test, x, y


def train_automl_model(train_frame, x_features, y_target, max_models=10, seed=1):
    """
    Train H2O AutoML model
    
    Args:
        train_frame (H2OFrame): Training data
        x_features (list): Feature column names
        y_target (str): Target column name
        max_models (int): Maximum number of models to train
        seed (int): Random seed for reproducibility
        
    Returns:
        H2OAutoML: Trained AutoML model
    """
    aml = H2OAutoML(max_models=max_models, seed=seed, balance_classes=True, max_runtime_secs=120)
    aml.train(x=x_features, y=y_target, training_frame=train_frame)
    
    return aml


def make_predictions(model, test_frame):
    """
    Make predictions using trained model
    
    Args:
        model (H2OAutoML): Trained model
        test_frame (H2OFrame): Test data
        
    Returns:
        pd.DataFrame: Predictions as pandas DataFrame
    """
    pred = model.leader.predict(test_frame).as_data_frame()
    return pred