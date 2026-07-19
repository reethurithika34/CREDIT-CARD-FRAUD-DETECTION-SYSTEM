# Credit Card Fraud Detection using Machine Learning and Power BI

## Project Overview
This project builds a complete end-to-end fraud detection pipeline for credit card transactions using Python, scikit-learn, imbalanced-learn, and Power BI. The system loads the transaction dataset, performs preprocessing, engineers interpretable features, trains multiple classifiers, evaluates them with industry-standard metrics, and exports predictions for business intelligence dashboards.

## Business Problem
Credit card fraud causes substantial financial losses for banks, merchants, and customers. Detecting fraud in real time is difficult because fraudulent transactions are rare and the dataset is heavily imbalanced. This project addresses that challenge by training supervised models that can detect suspicious behavior while minimizing missed fraud cases.

## Dataset
The project uses the Kaggle Credit Card Fraud Detection dataset stored in the data directory as creditcard.csv.

- Target column: Class
- Class 0: Genuine transaction
- Class 1: Fraudulent transaction
- Features include Time, Amount, V1-V28, and the target label

## Project Workflow
1. Data loading and exploratory analysis
2. Data cleaning and preprocessing
3. Feature engineering
4. Train-test split
5. Class imbalance handling with SMOTE
6. Model training and comparison
7. Evaluation with confusion matrix, ROC/AUC, PR curves, and learning curves
8. Prediction export for Power BI

## Exploratory Data Analysis
The notebook and pipeline generate the following visual insights:
- Class distribution plot
- Fraud vs genuine count plot
- Amount histogram
- Time histogram
- Correlation heatmap
- Fraud percentage pie chart
- Boxplot of amount by class
- Pairplot on sampled data
- Distribution plots for key risk features

## Feature Engineering
The model uses engineered variables to improve interpretability and fraud detection performance:
- TransactionHour
- AmountCategory
- HighValueTransaction
- TransactionPeriod

These features capture transaction timing and spend behavior, which are often important in fraud detection contexts.

## Algorithms
The pipeline trains and compares the following models:
- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- XGBoost (if installed)

## Evaluation Metrics
The evaluation module reports:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report
- ROC Curve
- Precision-Recall Curve
- Feature Importance
- Learning Curve

## Results
The current evaluation results saved in outputs/model_comparison.csv show strong performance for the tested classifiers. The top-performing models achieved near-perfect metrics on the provided test set.

## Power BI Dashboard
The dashboard design and implementation plan are documented in powerbi/FraudDashboard_Design.md. The exported predictions are stored in outputs/prediction.csv and can be directly imported into Power BI Desktop.

## Folder Structure
- data/: dataset file
- notebooks/: Jupyter notebook
- src/: modular Python modules
- models/: trained model artifacts
- outputs/: cleaned data, evaluation report, and predictions
- powerbi/: dashboard design and Power BI assets
- images/: evaluation plots

## How to Run
1. Install dependencies:
   pip install -r requirements.txt
2. Run the complete pipeline:
   python main.py
3. Open the notebook:
   jupyter notebook notebooks/FraudDetection.ipynb

## Future Improvements
- Deploy the model as an API using Flask or FastAPI
- Add model monitoring and drift detection
- Connect the pipeline to a live transaction stream
- Build an interactive real-time dashboard in Power BI Service

## Skills Demonstrated
- Python programming
- Data preprocessing and EDA
- Feature engineering
- Imbalanced classification with SMOTE
- Model evaluation and comparison
- Model serialization with joblib
- Business intelligence with Power BI
- Portfolio-ready documentation and project structuring
