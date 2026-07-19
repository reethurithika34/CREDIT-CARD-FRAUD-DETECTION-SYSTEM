import os
import sys

# Ensure project root is in python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.generate_data import generate_synthetic_data
from src.preprocessing import load_and_summarize_data, preprocess_data
from src.feature_engineering import engineer_features, get_final_features
from src.train import split_dataset, balance_data, train_all_models
from src.evaluate import evaluate_all_models, generate_evaluation_plots, save_trained_models
from src.predict import generate_predictions

def main():
    # Setup directories
    directories = ["data", "notebooks", "src", "models", "outputs", "powerbi", "images"]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("\n" + "="*70)
    print("      CREDIT CARD FRAUD DETECTION PIPELINE (PRODUCTION-READY)")
    print("="*70)
    
    # 1. Data Generation
    csv_path = "data/creditcard.csv"
    generate_synthetic_data(output_path=csv_path, num_rows=100000, random_state=42)
    
    # 2. Data Loading & Ingestion
    df = load_and_summarize_data(file_path=csv_path)
    
    # 3. Data Preprocessing & Cleaning (scales time and amount)
    cleaned_df, X_temp, y_temp, scaler_time, scaler_amount = preprocess_data(df)
    
    # 4. Feature Engineering (uses cleaned dataframe)
    engineered_df = engineer_features(cleaned_df)
    
    # 5. Extract final features for model consumption
    X, y, hour_scaler = get_final_features(engineered_df)
    
    # 6. Train Test Split (80/20)
    X_train, X_test, y_train, y_test = split_dataset(X, y, test_size=0.2, random_state=42)
    
    # 7. Apply SMOTE to training subset
    X_train_resampled, y_train_resampled = balance_data(X_train, y_train, random_state=42)
    
    # 8. Train candidate classifiers
    trained_models, training_times = train_all_models(X_train_resampled, y_train_resampled, random_state=42)
    
    # 9. Model Evaluation & Best Model Selection
    df_results, best_model_name = evaluate_all_models(trained_models, X_test, y_test, output_dir="images")
    best_model = trained_models[best_model_name]
    
    # Save comparison report to outputs folder
    df_results.to_csv("outputs/model_comparison.csv", index=False)
    print("[+] Saved model comparison results to 'outputs/model_comparison.csv'")
    
    # Generate and save all evaluation plots
    feature_names = list(X.columns)
    generate_evaluation_plots(
        best_model_name=best_model_name,
        best_model=best_model,
        X_test=X_test,
        y_test=y_test,
        X_train_resampled=X_train_resampled,
        y_train_resampled=y_train_resampled,
        feature_names=feature_names,
        output_dir="images"
    )
    
    # Save the key models (Random Forest, Logistic Regression, and scalers)
    scalers_dict = {
        "scaler_time": scaler_time,
        "scaler_amount": scaler_amount,
        "hour_scaler": hour_scaler,
        "feature_names": feature_names
    }
    save_trained_models(trained_models, scalers_dict, output_dir="models")
    
    # 10. Predict on test data and export to prediction.csv
    # Note: we pass the engineered_df to predict script to extract original values for PBI
    generate_predictions(
        best_model=best_model,
        X_test=X_test,
        y_test=y_test,
        test_df=engineered_df,
        output_path="outputs/prediction.csv"
    )
    
    print("\n" + "="*70)
    print("      PIPELINE EXECUTION SUCCESSFULLY COMPLETED!")
    print("="*70)
    print("[*] All outputs saved under models/, outputs/, and images/ directories.")

if __name__ == "__main__":
    main()
