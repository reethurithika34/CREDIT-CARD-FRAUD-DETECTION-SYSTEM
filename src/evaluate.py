import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve
)
from sklearn.model_selection import learning_curve

def evaluate_all_models(trained_models, X_test, y_test, output_dir="images"):
    """
    Computes performance metrics on the test set for all trained models.
    Returns a comparison DataFrame and identifies the best model name.
    """
    print("\n" + "="*50)
    print("STEP 9: MODEL EVALUATION & SELECTION")
    print("="*50)
    
    results = []
    
    for name, model in trained_models.items():
        # Predict classes
        y_pred = model.predict(X_test)
        
        # Predict probabilities (if available)
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            # For linear models without predict_proba, fallback to decision_function
            if hasattr(model, "decision_function"):
                y_prob = model.decision_function(X_test)
            else:
                y_prob = y_pred
                
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        try:
            auc = roc_auc_score(y_test, y_prob)
        except Exception:
            auc = 0.5
            
        results.append({
            "Model Name": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": auc
        })
        
    df_results = pd.DataFrame(results)
    
    # Sort models by F1-Score (balances precision and recall, vital for fraud)
    df_results = df_results.sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    
    print("\n[*] Model Evaluation Comparison (Sorted by F1-Score):")
    print(df_results.to_string(index=False))
    
    best_model_name = df_results.iloc[0]["Model Name"]
    print(f"\n[+] Selected Best Model: '{best_model_name}' based on F1-Score.")
    
    return df_results, best_model_name

def generate_evaluation_plots(best_model_name, best_model, X_test, y_test, X_train_resampled, y_train_resampled, feature_names, output_dir="images"):
    """
    Generates and saves the required evaluation graphs.
    """
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    
    y_pred = best_model.predict(X_test)
    if hasattr(best_model, "predict_proba"):
        y_prob = best_model.predict_proba(X_test)[:, 1]
    else:
        if hasattr(best_model, "decision_function"):
            y_prob = best_model.decision_function(X_test)
        else:
            y_prob = y_pred

    # 1. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    # Define custom labels
    group_names = ['True Negatives', 'False Positives', 'False Negatives', 'True Positives']
    group_counts = [f"{value:d}" for value in cm.flatten()]
    group_percentages = [f"{value:.2%}" for value in cm.flatten()/np.sum(cm)]
    labels = [f"{v1}\n{v2}\n({v3})" for v1, v2, v3 in zip(group_names, group_counts, group_percentages)]
    labels = np.asarray(labels).reshape(2, 2)
    
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues", cbar=False,
                xticklabels=['Genuine', 'Fraud'], yticklabels=['Genuine', 'Fraud'])
    plt.title(f"Confusion Matrix - {best_model_name}", fontsize=14, fontweight='bold', pad=15)
    plt.xlabel("Predicted Class", fontsize=12, labelpad=10)
    plt.ylabel("Actual Class", fontsize=12, labelpad=10)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=300)
    plt.close()
    print(f"[+] Saved confusion matrix to {output_dir}/confusion_matrix.png")

    # 2. ROC Curve
    plt.figure(figsize=(7, 6))
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {auc_score:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title(f'Receiver Operating Characteristic (ROC) - {best_model_name}', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=300)
    plt.close()
    print(f"[+] Saved ROC curve to {output_dir}/roc_curve.png")

    # 3. Precision-Recall Curve
    plt.figure(figsize=(7, 6))
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
    plt.xlabel('Recall (Sensitivity)', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title(f'Precision-Recall (PR) Curve - {best_model_name}', fontsize=14, fontweight='bold', pad=15)
    plt.xlim([0.0, 1.02])
    plt.ylim([0.0, 1.02])
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "pr_curve.png"), dpi=300)
    plt.close()
    print(f"[+] Saved Precision-Recall curve to {output_dir}/pr_curve.png")

    # 4. Feature Importance (For Tree-Based / XGBoost Models)
    plt.figure(figsize=(10, 6))
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        # Plot top 15 features
        top_n = min(15, len(feature_names))
        top_indices = indices[:top_n]
        top_features = [feature_names[i] for i in top_indices]
        top_importances = importances[top_indices]
        
        sns.barplot(x=top_importances, y=top_features, hue=top_features, palette="viridis", legend=False)
        plt.title(f"Feature Importances - {best_model_name}", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Relative Importance", fontsize=12)
        plt.ylabel("Feature Name", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=300)
        plt.close()
        print(f"[+] Saved Feature Importance plot to {output_dir}/feature_importance.png")
    elif hasattr(best_model, "coef_"):
        # For Logistic Regression
        coefs = best_model.coef_[0]
        indices = np.argsort(np.abs(coefs))[::-1]
        
        top_n = min(15, len(feature_names))
        top_indices = indices[:top_n]
        top_features = [feature_names[i] for i in top_indices]
        top_coefs = coefs[top_indices]
        
        sns.barplot(x=top_coefs, y=top_features, hue=top_features, palette="coolwarm", legend=False)
        plt.title(f"Logistic Regression Coefficients - {best_model_name}", fontsize=14, fontweight='bold', pad=15)
        plt.xlabel("Coefficient Value", fontsize=12)
        plt.ylabel("Feature Name", fontsize=12)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "feature_importance.png"), dpi=300)
        plt.close()
        print(f"[+] Saved Coefficient Importance plot to {output_dir}/feature_importance.png")
    else:
        # Fallback empty plot if model doesn't support coefficients
        plt.text(0.5, 0.5, "Feature importance not available for this model", 
                 ha='center', va='center', fontsize=12)
        plt.savefig(os.path.join(output_dir, "feature_importance.png"))
        plt.close()

    # 5. Learning Curve
    print("[*] Computing learning curve (this may take a few seconds)...")
    plt.figure(figsize=(8, 6))
    
    # Downsample resampled data specifically for learning curve to speed up execution.
    # A learning curve represents the general trend of performance as sample size increases,
    # so we sample down to a maximum of 15,000 rows. This runs in a few seconds while keeping
    # the process stable across both numpy arrays and pandas DataFrames.
    max_lc_samples = 15000
    if len(X_train_resampled) > max_lc_samples:
        rng = np.random.RandomState(42)
        sample_indices = rng.choice(len(X_train_resampled), size=max_lc_samples, replace=False)
        if hasattr(X_train_resampled, "iloc"):
            X_lc = X_train_resampled.iloc[sample_indices]
        else:
            X_lc = X_train_resampled[sample_indices]

        if hasattr(y_train_resampled, "iloc"):
            y_lc = y_train_resampled.iloc[sample_indices]
        else:
            y_lc = y_train_resampled[sample_indices]
        print(f"    -> Sampled down from {len(X_train_resampled)} to {len(X_lc)} rows for fast learning curve plotting.")
    else:
        X_lc = X_train_resampled
        y_lc = y_train_resampled
        
    train_sizes, train_scores, test_scores = learning_curve(
        best_model, X_lc, y_lc,
        cv=3, scoring='f1', n_jobs=1, 
        train_sizes=np.linspace(0.1, 1.0, 5),
        random_state=42
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.plot(train_sizes, train_mean, 'o-', color="r", label="Training F1-Score")
    plt.plot(train_sizes, test_mean, 'o-', color="g", label="Cross-Validation F1-Score")
    
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color="r")
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color="g")
    
    plt.xlabel("Training Set Size", fontsize=12)
    plt.ylabel("F1-Score", fontsize=12)
    plt.title(f"Learning Curve - {best_model_name}", fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="best", fontsize=11)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "learning_curve.png"), dpi=300)
    plt.close()
    print(f"[+] Saved learning curve to {output_dir}/learning_curve.png")

def save_trained_models(trained_models, scalers_dict, output_dir="models"):
    """
    Saves required models (random_forest.pkl, logistic_regression.pkl) and scalers.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save specific required models if trained
    if "Logistic Regression" in trained_models:
        lr_path = os.path.join(output_dir, "logistic_regression.pkl")
        joblib.dump(trained_models["Logistic Regression"], lr_path)
        print(f"[+] Saved Logistic Regression model to '{lr_path}'")
        
    if "Random Forest" in trained_models:
        rf_path = os.path.join(output_dir, "random_forest.pkl")
        joblib.dump(trained_models["Random Forest"], rf_path)
        print(f"[+] Saved Random Forest model to '{rf_path}'")
        
    # Save all scalers
    scalers_path = os.path.join(output_dir, "scalers.pkl")
    joblib.dump(scalers_dict, scalers_path)
    print(f"[+] Saved preprocessing scalers to '{scalers_path}'")
