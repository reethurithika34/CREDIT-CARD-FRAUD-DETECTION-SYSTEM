import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Applies feature engineering to the preprocessed dataset.
    Creates TransactionHour, AmountCategory, HighValueTransaction, and TransactionPeriod.
    Explains the business context for each engineered feature.
    """
    print("\n" + "="*50)
    print("STEP 5: FEATURE ENGINEERING")
    print("="*50)
    
    engineered_df = df.copy()
    
    # 1. TransactionHour
    # Time represents seconds elapsed since the first transaction. 
    # (Time % 86400) calculates seconds elapsed in the current day (86400 seconds in 24 hours).
    # Dividing by 3600 converts it into a 24-hour hour (0 to 23).
    print("[+] Creating 'TransactionHour' feature...")
    engineered_df['TransactionHour'] = (engineered_df['Time'] % 86400) // 3600
    engineered_df['TransactionHour'] = engineered_df['TransactionHour'].astype(int)
    print("    -> Rationale: Fraudulent activities are historically more frequent during off-peak night hours ")
    print("       (e.g., 11 PM - 4 AM) when users are sleeping and banks might have delayed verification mechanisms.")
    
    # 2. AmountCategory
    # Segment transactions into Low, Medium, and High sizes.
    print("[+] Creating 'AmountCategory' feature...")
    def get_amount_cat(amount):
        if amount <= 20:
            return 0  # Low
        elif amount <= 100:
            return 1  # Medium
        else:
            return 2  # High
            
    engineered_df['AmountCategory'] = engineered_df['Amount'].apply(get_amount_cat)
    print("    -> Rationale: Categorizing transactions groups typical low-cost patterns versus high-risk spending, ")
    print("       enabling linear/tree classifiers to capture non-linear risk boundaries of card use.")

    # 3. HighValueTransaction
    # Flag transactions above $250 as high value.
    print("[+] Creating 'HighValueTransaction' feature...")
    threshold = 250.0
    engineered_df['HighValueTransaction'] = (engineered_df['Amount'] > threshold).astype(int)
    print(f"    -> Rationale: Fraudsters often target large amounts before a card is blocked. High value flags ")
    print(f"       (> ${threshold}) direct model focus toward transactions carrying higher financial risk.")
    
    # 4. TransactionPeriod
    # Group hours into Morning, Afternoon, Evening, Night periods.
    print("[+] Creating 'TransactionPeriod' feature...")
    def get_period(hour):
        if 6 <= hour < 12:
            return 1  # Morning
        elif 12 <= hour < 17:
            return 2  # Afternoon
        elif 17 <= hour < 21:
            return 3  # Evening
        else:
            return 0  # Night
            
    engineered_df['TransactionPeriod'] = engineered_df['TransactionHour'].apply(get_period)
    print("    -> Rationale: Period segmentation handles diurnal shifts in customer behavior (e.g., dining, shopping)")
    print("       allowing models to distinguish routine daytime activities from anomalies.")
    
    # Let's inspect the new features
    print("\n[*] Engineered Features Summary:")
    print(engineered_df[['Time', 'TransactionHour', 'Amount', 'AmountCategory', 'HighValueTransaction', 'TransactionPeriod']].head())
    
    return engineered_df

def get_final_features(df):
    """
    Selects and prepares final feature set for model training.
    """
    v_cols = [f'V{i}' for i in range(1, 29)]
    
    # Scale TransactionHour to ensure all features are in the same relative numeric range.
    from sklearn.preprocessing import StandardScaler
    df_scaled = df.copy()
    hour_scaler = StandardScaler()
    df_scaled['scaled_hour'] = hour_scaler.fit_transform(df_scaled['TransactionHour'].values.reshape(-1, 1))
    
    # Features will include scaled time, scaled amount, V1-V28, scaled_hour, and the encoded features
    feature_cols = ['scaled_time', 'scaled_amount', 'scaled_hour', 'AmountCategory', 'HighValueTransaction', 'TransactionPeriod'] + v_cols
    
    X = df_scaled[feature_cols]
    y = df_scaled['Class']
    
    return X, y, hour_scaler
