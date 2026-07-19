import pandas as pd
import numpy as np
import os
import joblib

def generate_predictions(best_model, X_test, y_test, test_df, output_path="outputs/prediction.csv"):
    """
    Applies the model to predict fraud on the test subset.
    Saves a comprehensive CSV report containing target labels, model decisions, probabilities,
    and readable categorical labels for Power BI integration.
    """
    print("\n" + "="*50)
    print("STEP 10: BATCH INFERENCE & PREDICTIONS EXPORT")
    print("="*50)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 1. Predict labels and probabilities
    print("[+] Executing model inference on test subset...")
    y_pred = best_model.predict(X_test)
    
    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
    else:
        if hasattr(best_model, "decision_function"):
            y_prob = best_model.decision_function(X_test)
            # Map decision function output to 0-1 range roughly using sigmoid
            y_prob = 1 / (1 + np.exp(-y_prob))
        else:
            y_prob = y_pred
            
    # 2. Extract corresponding slice from the cleaned unscaled dataset (test_df)
    # The indexes in X_test correspond to the original indices in cleaned_df (test_df)
    test_indices = X_test.index
    df_pbi = test_df.loc[test_indices].copy()
    
    # Add predictions
    df_pbi['Actual_Class'] = y_test
    df_pbi['Predicted_Class'] = y_pred
    df_pbi['Fraud_Probability'] = np.round(y_prob, 4)
    
    # 3. Create human-readable category columns for Power BI visualization
    amount_map = {0: 'Low (<= $20)', 1: 'Medium ($20 - $100)', 2: 'High (> $100)'}
    period_map = {0: 'Night (21:00 - 06:00)', 1: 'Morning (06:00 - 12:00)', 
                  2: 'Afternoon (12:00 - 17:00)', 3: 'Evening (17:00 - 21:00)'}
                  
    df_pbi['Amount_Category_Label'] = df_pbi['AmountCategory'].map(amount_map)
    df_pbi['Transaction_Period_Label'] = df_pbi['TransactionPeriod'].map(period_map)
    df_pbi['High_Value_Label'] = df_pbi['HighValueTransaction'].map({0: 'Regular', 1: 'High Value (> $250)'})
    
    # Keep only columns necessary and descriptive for Power BI
    export_cols = [
        'Time', 'TransactionHour', 'Transaction_Period_Label', 
        'Amount', 'Amount_Category_Label', 'High_Value_Label', 
        'Actual_Class', 'Predicted_Class', 'Fraud_Probability'
    ]
    
    # Check if V columns are needed for PBI details (e.g. for PCA projection or scatter plots)
    # Let's include the top 3 V columns as well (V17, V14, V12) for detailed reports
    export_cols += ['V17', 'V14', 'V12']
    
    df_export = df_pbi[export_cols]
    
    # Save to file
    df_export.to_csv(output_path, index=False)
    print(f"[SUCCESS] Exported test predictions to '{output_path}'.")
    print(f"          Total predicted fraud: {sum(y_pred == 1)} out of {len(y_pred)} transactions.")
    print(f"          True Fraud cases: {sum(y_test == 1)}")
    
    # Quick view of predictions file
    print("\n[*] Sample Export Rows:")
    print(df_export.head())
    
    return df_export
