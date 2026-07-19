import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import time

def split_dataset(X, y, test_size=0.2, random_state=42):
    """
    Performs train-test split (80% training, 20% testing).
    Uses stratification to preserve fraud class proportions.
    """
    print("\n" + "="*50)
    print("STEP 6: TRAIN TEST SPLIT")
    print("="*50)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    print(f"[+] Split dataset successfully:")
    print(f"    -> Train set shape: {X_train.shape} (Fraud cases: {sum(y_train == 1)})")
    print(f"    -> Test set shape: {X_test.shape} (Fraud cases: {sum(y_test == 1)})")
    
    return X_train, X_test, y_train, y_test

def balance_data(X_train, y_train, random_state=42):
    """
    Applies SMOTE (Synthetic Minority Over-sampling Technique) to the training set.
    """
    print("\n" + "="*50)
    print("STEP 7: HANDLING IMBALANCED DATA (SMOTE)")
    print("="*50)
    
    print("[*] Why is SMOTE required?")
    print("    -> Credit card fraud datasets are heavily imbalanced (e.g. 0.17% fraud).")
    print("    -> Standard machine learning algorithms are designed to maximize overall accuracy.")
    # Explain that a dummy model could get 99.83% accuracy by predicting class 0.
    print("    -> A naive model predicting 'Genuine' for all transactions achieves 99.83% accuracy, ")
    print("       but misses 100% of fraud, causing severe financial loss.")
    print("    -> SMOTE (Synthetic Minority Over-sampling Technique) addresses this by creating synthetic ")
    print("       fraudulent transactions along the feature space lines connecting nearest neighbors, ")
    print("       balancing the class ratio so the model learns the boundary characteristics of fraud.")
    
    print(f"\n[*] Class distribution BEFORE SMOTE:")
    print(f"    -> Genuine: {sum(y_train == 0)}")
    print(f"    -> Fraudulent: {sum(y_train == 1)}")
    
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    
    print(f"\n[+] Class distribution AFTER SMOTE:")
    print(f"    -> Genuine: {sum(y_train_resampled == 0)}")
    print(f"    -> Fraudulent: {sum(y_train_resampled == 1)}")
    print(f"    -> Resampled features shape: {X_train_resampled.shape}")
    
    return X_train_resampled, y_train_resampled

def train_all_models(X_train_resampled, y_train_resampled, random_state=42):
    """
    Trains multiple machine learning models on the resampled training set.
    Includes Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.
    """
    print("\n" + "="*50)
    print("STEP 8: MODEL TRAINING & COMPARISON")
    print("="*50)
    
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=random_state),
        "Random Forest": RandomForestClassifier(n_estimators=80, max_depth=8, random_state=random_state, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=20,
            learning_rate=0.1,
            max_depth=2,
            random_state=random_state,
            subsample=0.8,
        )
    }
    
    # Try importing XGBoost
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, 
            max_depth=4, 
            random_state=random_state, 
            eval_metric='logloss',
            n_jobs=-1
        )
        print("[+] XGBoost successfully loaded and added to candidate models.")
    except ImportError:
        print("[!] XGBoost package is not installed. Standard Gradient Boosting will be used as the primary boosting model.")
        
    trained_models = {}
    training_times = {}
    
    for name, model in models.items():
        print(f"[*] Training model: {name}...")
        start_time = time.time()
        
        # Fit model
        model.fit(X_train_resampled, y_train_resampled)
        
        elapsed_time = time.time() - start_time
        trained_models[name] = model
        training_times[name] = elapsed_time
        print(f"    -> Training completed in {elapsed_time:.2f} seconds.")
        
    return trained_models, training_times
