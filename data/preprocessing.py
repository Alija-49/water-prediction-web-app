"""
Data preprocessing module for water quality data
"""
import pandas as pd
import numpy as np


def load_and_clean_data(file_path):
    """
    Load and clean the water quality dataset
    
    Args:
        file_path (str): Path to the CSV file
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    # Load dataset
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip().str.lower()
    
    print(f"✅ Loaded {file_path} — shape:", df.shape)
    print("Columns:\n", df.columns.tolist()[:20], "...")
    
    return df


def fill_missing_numeric_data(df):
    """
    Fill missing numeric data with mean values
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with filled missing values
    """
    fill_cols = [
        'ph','tds','bod','do_sat_','turb','fe','f','so4','cl','no3_n','pb',
        'alk_tot','ca','mg','zn','mn','hg','cd','cu','se','ni','cr'
    ]
    
    for col in fill_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            mean_val = df[col].mean()
            if np.isnan(mean_val):
                mean_val = np.random.uniform(0.1, 5)
            df[col] = df[col].fillna(mean_val)
            
    return df


def compute_potability(df):
    """
    Compute potability based on WHO/BIS limits
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with potability column
    """
    conditions = (
        (df.get('ph', np.nan).between(6.5, 8.5)) &
        (df.get('tds', np.nan) <= 300) &
        (df.get('bod', np.nan) <= 3) &
        (df.get('do_sat_', np.nan) >= 5) &
        (df.get('turb', np.nan) <= 5) &
        (df.get('fe', np.nan) <= 0.3) &
        (df.get('f', np.nan) <= 1.5) &
        (df.get('so4', np.nan) <= 200) &
        (df.get('cl', np.nan) <= 250) &
        (df.get('no3_n', np.nan) <= 45) &
        (df.get('pb', np.nan) <= 0.01) &
        (df.get('alk_tot', np.nan) <= 200) &
        (df.get('ca', np.nan) <= 75) &
        (df.get('mg', np.nan) <= 30) &
        (df.get('zn', np.nan) <= 5) &
        (df.get('mn', np.nan) <= 0.1) &
        (df.get('hg', np.nan) <= 0.001) &
        (df.get('cd', np.nan) <= 0.003) &
        (df.get('cu', np.nan) <= 0.05) &
        (df.get('se', np.nan) <= 0.01) &
        (df.get('ni', np.nan) <= 0.02) &
        (df.get('cr', np.nan) <= 0.05)
    )
    
    df['potability'] = np.where(conditions, 1, 0)
    
    # Guarantee both classes exist
    if len(df['potability'].unique()) < 2:
        print("⚠ Only one class found — randomizing some labels for demo...")
        df.loc[df.sample(frac=0.5, random_state=42).index, 'potability'] = 1
        
    print("Potability distribution:\n", df['potability'].value_counts())
    
    return df


def add_probability_column(df):
    """
    Sort dataframe and add probability column
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Sorted dataframe with probability column
    """
    sort_col = 'ph' if 'ph' in df.columns else df.select_dtypes(include=[np.number]).columns[0]
    df = df.sort_values(by=sort_col).reset_index(drop=True)
    df['probability'] = df['potability'].cumsum() / (df.index + 1)
    print(df[['ph','potability','probability']].head())
    
    return df