import os
import numpy as np
import pandas as pd

def generate_synthetic_data(output_path="data/creditcard.csv", num_rows=100000, random_state=42):
    """
    Generates a realistic synthetic credit card dataset matching the Kaggle creditcard.csv structure.
    If the file already exists, it does nothing.
    """
    if os.path.exists(output_path):
        print(f"[INFO] Dataset already exists at '{output_path}'. Skipping generation.")
        return

    print(f"[INFO] Dataset not found. Generating {num_rows} rows of synthetic credit card transaction data...")
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    np.random.seed(random_state)
    
    # Define class distribution (approx 0.17% fraud)
    fraud_rate = 0.0017
    num_fraud = int(num_rows * fraud_rate)
    num_genuine = num_rows - num_fraud
    
    # --- Generate Time ---
    # Representing 48 hours in seconds (0 to 172792)
    time_genuine = np.random.uniform(0, 172792, num_genuine)
    # Fraud transactions are often clustered in specific hours (e.g., night time)
    # Let's create clusters for fraud times
    fraud_clusters = [30000, 120000] # peaks at late night of day 1 and day 2
    time_fraud = np.concatenate([
        np.random.normal(loc=c, scale=10000, size=num_fraud // len(fraud_clusters))
        for c in fraud_clusters
    ])
    # Clip to ensure valid range
    time_fraud = np.clip(time_fraud, 0, 172792)
    # If division isn't exact, pad time_fraud to match num_fraud
    if len(time_fraud) < num_fraud:
        time_fraud = np.concatenate([time_fraud, np.random.uniform(0, 172792, num_fraud - len(time_fraud))])
        
    # --- Generate Amount ---
    # Genuine transactions: mostly low-to-medium values (median ~$22, log-normal)
    amount_genuine = np.random.lognormal(mean=3.0, sigma=1.2, size=num_genuine)
    # Fraud transactions: bi-modal (either very small test transactions or very large amounts)
    fraud_amount_group1 = np.random.lognormal(mean=1.5, sigma=0.5, size=num_fraud // 2)
    fraud_amount_group2 = np.random.lognormal(mean=6.2, sigma=0.8, size=num_fraud - (num_fraud // 2))
    amount_fraud = np.concatenate([fraud_amount_group1, fraud_amount_group2])
    
    # Clip amounts to be realistic and round to 2 decimal places
    amount_genuine = np.round(np.clip(amount_genuine, 0.01, 25000), 2)
    amount_fraud = np.round(np.clip(amount_fraud, 0.01, 25000), 2)
    
    # --- Generate V1 to V28 PCA Features ---
    # Create empty arrays
    v_genuine = np.zeros((num_genuine, 28))
    v_fraud = np.zeros((num_fraud, 28))
    
    # Fill V1 to V28 with standard normal distribution for genuine
    for i in range(28):
        v_genuine[:, i] = np.random.normal(0.0, 1.0, num_genuine)
        
    # For fraud, we shift the means and variances of key features to make them detectable.
    # Key negative correlation features in real dataset: V17, V14, V12, V10, V3, V16
    # Key positive correlation features in real dataset: V4, V11, V2, V19
    for i in range(28):
        feat_num = i + 1
        if feat_num == 17:
            v_fraud[:, i] = np.random.normal(-6.5, 2.5, num_fraud)
        elif feat_num == 14:
            v_fraud[:, i] = np.random.normal(-7.0, 2.5, num_fraud)
        elif feat_num == 12:
            v_fraud[:, i] = np.random.normal(-6.0, 2.0, num_fraud)
        elif feat_num == 10:
            v_fraud[:, i] = np.random.normal(-5.0, 2.2, num_fraud)
        elif feat_num == 3:
            v_fraud[:, i] = np.random.normal(-4.0, 2.0, num_fraud)
        elif feat_num == 16:
            v_fraud[:, i] = np.random.normal(-4.5, 2.0, num_fraud)
        elif feat_num == 4:
            v_fraud[:, i] = np.random.normal(4.5, 1.8, num_fraud)
        elif feat_num == 11:
            v_fraud[:, i] = np.random.normal(3.8, 1.5, num_fraud)
        elif feat_num == 2:
            v_fraud[:, i] = np.random.normal(3.0, 1.8, num_fraud)
        elif feat_num == 19:
            v_fraud[:, i] = np.random.normal(1.8, 1.2, num_fraud)
        else:
            # Other features are standard normal with minor shifts or noise
            v_fraud[:, i] = np.random.normal(np.random.uniform(-0.5, 0.5), 1.2, num_fraud)
            
    # --- Combine into DataFrames ---
    columns = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount', 'Class']
    
    df_genuine = pd.DataFrame(
        np.column_stack([time_genuine, v_genuine, amount_genuine, np.zeros(num_genuine)]),
        columns=columns
    )
    
    df_fraud = pd.DataFrame(
        np.column_stack([time_fraud, v_fraud, amount_fraud, np.ones(num_fraud)]),
        columns=columns
    )
    
    # Concatenate and shuffle
    df = pd.concat([df_genuine, df_fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    
    # Cast target and time variables to proper types
    df['Class'] = df['Class'].astype(int)
    
    # Save to CSV
    df.to_csv(output_path, index=False)
    print(f"[SUCCESS] Synthetic dataset generated successfully at '{output_path}'.")
    print(f"          Total records: {len(df)}")
    print(f"          Genuine transactions: {len(df[df['Class'] == 0])}")
    print(f"          Fraudulent transactions: {len(df[df['Class'] == 1])} ({fraud_rate*100:.3f}%)")

if __name__ == "__main__":
    generate_synthetic_data()
