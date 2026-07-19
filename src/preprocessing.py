import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def load_and_summarize_data(file_path="data/creditcard.csv"):
    """
    Loads dataset and prints summary information.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}. Please run generate_data.py first.")
        
    print("\n" + "="*50)
    print("STEP 2: DATA LOADING & INGESTION")
    print("="*50)
    
    df = pd.read_csv(file_path)
    
    print(f"[*] Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\n[*] Dataset Columns:")
    print(list(df.columns))
    
    print("\n[*] Dataset Info:")
    df.info()
    
    print("\n[*] Descriptive Statistics (Time & Amount):")
    print(df[['Time', 'Amount']].describe())
    
    print("\n[*] Missing Values Check:")
    null_counts = df.isnull().sum()
    print(null_counts[null_counts > 0] if null_counts.sum() > 0 else "No missing values found.")
    
    num_duplicates = df.duplicated().sum()
    print(f"\n[*] Duplicate Rows: {num_duplicates}")
    
    print("\n[*] Class Distribution:")
    class_counts = df['Class'].value_counts()
    class_pct = df['Class'].value_counts(normalize=True) * 100
    for cls in class_counts.index:
        label = "Fraudulent" if cls == 1 else "Genuine"
        print(f"    Class {cls} ({label}): {class_counts[cls]} ({class_pct[cls]:.3f}%)")
        
    return df

def preprocess_data(df, output_cleaned_path="outputs/cleaned_data.csv"):
    """
    Cleans dataset (removes duplicates, scales Time/Amount) and returns X, y, and the scalers.
    """
    print("\n" + "="*50)
    print("STEP 3: DATA PREPROCESSING")
    print("="*50)
    
    # Copy DataFrame to avoid modifying original
    cleaned_df = df.copy()
    
    # 1. Remove duplicates
    initial_rows = len(cleaned_df)
    cleaned_df.drop_duplicates(inplace=True)
    rows_removed = initial_rows - len(cleaned_df)
    if rows_removed > 0:
        print(f"[+] Removed {rows_removed} duplicate rows.")
    
    # 2. Handle missing values (if any)
    null_sum = cleaned_df.isnull().sum().sum()
    if null_sum > 0:
        print(f"[!] Found {null_sum} missing values. Handling them by dropping rows...")
        cleaned_df.dropna(inplace=True)
    else:
        print("[+] No missing values to handle.")
        
    # Ensure outputs directory exists
    os.makedirs(os.path.dirname(output_cleaned_path), exist_ok=True)
    
    # Save intermediate cleaned data before scaling for visualization and EDA
    cleaned_df.to_csv(output_cleaned_path, index=False)
    print(f"[+] Saved unscaled, cleaned dataset to '{output_cleaned_path}' for exploratory data analysis.")

    # 3. Scale Time and Amount
    print("[+] Scaling 'Time' and 'Amount' features using StandardScaler...")
    scaler_time = StandardScaler()
    scaler_amount = StandardScaler()
    
    # Scale and create scaled columns
    cleaned_df['scaled_time'] = scaler_time.fit_transform(cleaned_df['Time'].values.reshape(-1, 1))
    cleaned_df['scaled_amount'] = scaler_amount.fit_transform(cleaned_df['Amount'].values.reshape(-1, 1))
    
    # We drop the original Time and Amount columns since we now have scaled versions.
    # Note: For feature engineering, we will use the unscaled Time/Amount to derive clean, 
    # human-readable features before training, but we keep the scale pipeline intact.
    
    # Prepare X and y
    # Predictors: scaled_time, scaled_amount, and V1-V28
    v_cols = [f'V{i}' for i in range(1, 29)]
    feature_cols = ['scaled_time', 'scaled_amount'] + v_cols
    
    X = cleaned_df[feature_cols]
    y = cleaned_df['Class']
    
    print(f"[SUCCESS] Data preprocessed. Features shape: {X.shape}, Target shape: {y.shape}")
    
    # Return processed dataframe, features, target, and scalers
    return cleaned_df, X, y, scaler_time, scaler_amount

if __name__ == "__main__":
    from generate_data import generate_synthetic_data
    generate_synthetic_data()
    df = load_and_summarize_data()
    cleaned_df, X, y, s_t, s_a = preprocess_data(df)
