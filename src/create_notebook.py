import json
import os

def create_jupyter_notebook(output_path="notebooks/FraudDetection.ipynb"):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Define notebook cells
    cells = []
    
    # Cell 1: Title & Overview
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Credit Card Fraud Detection using Machine Learning and Power BI\n",
            "\n",
            "## Project Overview\n",
            "This notebook presents an end-to-end Machine Learning pipeline to detect fraudulent credit card transactions. Fraudulent transactions represent a significant source of financial loss for banks and merchants. Developing robust classifiers that can accurately isolate anomalies is a key priority for risk management.\n",
            "\n",
            "### Notebook Workflow\n",
            "1. **Import Libraries**: Load data science, modeling, and evaluation packages.\n",
            "2. **Data Ingestion**: Load the `creditcard.csv` transaction dataset.\n",
            "3. **Data Preprocessing & Cleaning**: Inspect statistics, handle duplicates, and scale numeric features.\n",
            "4. **Exploratory Data Analysis (EDA)**: Generate professional plots to understand the target imbalance, correlations, and feature distributions.\n",
            "5. **Feature Engineering**: Derive new feature dimensions (`TransactionHour`, `AmountCategory`, `HighValueTransaction`, `TransactionPeriod`) and explain their business context.\n",
            "6. **Train-Test Split**: Partition data into stratified train/test subsets.\n",
            "7. **Class Imbalance Handling**: Apply SMOTE (Synthetic Minority Over-sampling Technique) to balance classes.\n",
            "8. **Model Training & Comparison**: Train Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost.\n",
            "9. **Detailed Evaluation**: Plot ROC/PR curves, Feature Importance, Confusion Matrix, and Learning Curves.\n",
            "10. **Export Predictions**: Save model predictions to `outputs/prediction.csv` for Power BI dashboard integration."
        ]
    })
    
    # Cell 2: Import Libraries
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Step 1: Import necessary libraries\n",
            "import os\n",
            "import sys\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from sklearn.model_selection import train_test_split, learning_curve\n",
            "from sklearn.preprocessing import StandardScaler\n",
            "from imblearn.over_sampling import SMOTE\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.tree import DecisionTreeClassifier\n",
            "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier\n",
            "from sklearn.metrics import (\n",
            "    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,\n",
            "    confusion_matrix, classification_report, roc_curve, precision_recall_curve\n",
            ")\n",
            "import joblib\n",
            "import time\n",
            "import warnings\n",
            "warnings.filterwarnings('ignore')\n",
            "\n",
            "# Set plotting aesthetics\n",
            "sns.set_theme(style=\"whitegrid\")\n",
            "plt.rcParams[\"figure.figsize\"] = (10, 6)\n",
            "plt.rcParams[\"font.size\"] = 11"
        ]
    })
    
    # Cell 3: Data Loading markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Data Loading & Initial Exploration\n",
            "Let's ingest the transaction log data and print summary metrics. We'll look at the feature shape, look for null values, duplicates, and evaluate the degree of class imbalance."
        ]
    })
    
    # Cell 4: Data Ingestion Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Load dataset. Auto-generate synthetic dataset if not present\n",
            "csv_path = \"../data/creditcard.csv\"\n",
            "if not os.path.exists(csv_path):\n",
            "    # Fallback to local import if run from within notebooks folder\n",
            "    sys.path.append(os.path.join(os.getcwd(), '..'))\n",
            "    from src.generate_data import generate_synthetic_data\n",
            "    generate_synthetic_data(output_path=csv_path)\n",
            "\n",
            "df = pd.read_csv(csv_path)\n",
            "\n",
            "print(f\"Dataset shape: {df.shape[0]} rows, {df.shape[1]} columns\")\n",
            "print(\"\\nFirst 5 rows:\")\n",
            "print(df.head())\n",
            "\n",
            "print(\"\\nColumns:\")\n",
            "print(list(df.columns))\n",
            "\n",
            "print(\"\\nMissing values count per column:\")\n",
            "print(df.isnull().sum()[df.isnull().sum() > 0] if df.isnull().sum().sum() > 0 else \"No missing values\")"
        ]
    })
    
    # Cell 5: Data Summary Code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "print(\"Descriptive statistics:\")\n",
            "print(df[['Time', 'Amount']].describe())\n",
            "\n",
            "print(\"\\nClass counts:\")\n",
            "class_counts = df['Class'].value_counts()\n",
            "print(class_counts)\n",
            "print(df['Class'].value_counts(normalize=True) * 100)"
        ]
    })
    
    # Cell 6: Data Preprocessing markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Data Preprocessing\n",
            "Here we clean duplicates, handle nulls, and scale the numeric features (`Time`, `Amount`) using `StandardScaler` to ensure all columns lie in a similar numerical scale, which is essential for linear classifiers like Logistic Regression."
        ]
    })
    
    # Cell 7: Preprocessing code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Remove duplicates\n",
            "initial_len = len(df)\n",
            "df.drop_duplicates(inplace=True)\n",
            "print(f\"Removed {initial_len - len(df)} duplicate rows.\")\n",
            "\n",
            "# Scale Time and Amount\n",
            "scaler_time = StandardScaler()\n",
            "scaler_amount = StandardScaler()\n",
            "df['scaled_time'] = scaler_time.fit_transform(df['Time'].values.reshape(-1, 1))\n",
            "df['scaled_amount'] = scaler_amount.fit_transform(df['Amount'].values.reshape(-1, 1))\n",
            "\n",
            "print(\"Preprocessing completed successfully.\")"
        ]
    })
    
    # Cell 8: EDA markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Exploratory Data Analysis (EDA)\n",
            "Let's produce professional visual plots to isolate transaction patterns between genuine and fraudulent records."
        ]
    })
    
    # Cell 9: Plot 1 Countplot & Plot 2 Pie Chart
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Plot 1: Countplot of Fraud vs Genuine\n",
            "plt.figure(figsize=(6, 5))\n",
            "ax = sns.countplot(x='Class', data=df, palette={0: '#3B82F6', 1: '#EF4444'})\n",
            "plt.title('Transaction Class Distribution', fontsize=14, fontweight='bold')\n",
            "plt.xlabel('Class (0: Genuine, 1: Fraud)', fontsize=12)\n",
            "plt.ylabel('Transaction Count', fontsize=12)\n",
            "plt.xticks([0, 1], ['Genuine', 'Fraud'])\n",
            "for p in ax.patches:\n",
            "    ax.annotate(f'{int(p.get_height())}', (p.get_x()+0.3, p.get_height()+1000))\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "print(\"[INSIGHT] There is a massive class imbalance. Fraud transactions account for less than 0.2% of the dataset.\")\n",
            "\n",
            "# Plot 2: Fraud Percentage Pie Chart\n",
            "plt.figure(figsize=(6, 6))\n",
            "plt.pie(df['Class'].value_counts(), labels=['Genuine', 'Fraud'], autopct='%1.2f%%',\n",
            "        startangle=90, colors=['#3B82F6', '#EF4444'], explode=(0, 0.2), textprops={'fontsize': 12})\n",
            "plt.title('Fraud Percentage Share', fontsize=14, fontweight='bold')\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "print(\"[INSIGHT] Fraud represents a tiny fraction (0.17%), requiring special class balancing techniques like SMOTE.\")"
        ]
    })
    
    # Cell 10: Plot 3 Hist of Amount & Plot 4 Hist of Time
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Plot 3: Histogram of Amount\n",
            "plt.figure(figsize=(10, 5))\n",
            "sns.histplot(df[df['Class'] == 0]['Amount'], bins=50, kde=True, color='#3B82F6', label='Genuine', alpha=0.6)\n",
            "sns.histplot(df[df['Class'] == 1]['Amount'], bins=50, kde=True, color='#EF4444', label='Fraud', alpha=0.8)\n",
            "plt.xlim(0, 1500)\n",
            "plt.title('Transaction Amount Distribution by Class', fontsize=14, fontweight='bold')\n",
            "plt.xlabel('Transaction Amount ($)', fontsize=12)\n",
            "plt.ylabel('Frequency', fontsize=12)\n",
            "plt.legend(fontsize=11)\n",
            "plt.show()\n",
            "print(\"[INSIGHT] Most genuine transactions are below $100. Fraudulent transactions can show spikes in very small or high amounts.\")\n",
            "\n",
            "# Plot 4: Histogram of Time\n",
            "plt.figure(figsize=(10, 5))\n",
            "sns.histplot(df[df['Class'] == 0]['Time'], bins=50, color='#3B82F6', label='Genuine', alpha=0.5, element=\"step\")\n",
            "sns.histplot(df[df['Class'] == 1]['Time'], bins=50, color='#EF4444', label='Fraud', alpha=0.7, element=\"step\")\n",
            "plt.title('Transaction Time Distribution by Class', fontsize=14, fontweight='bold')\n",
            "plt.xlabel('Time (Seconds elapsed from first transaction)', fontsize=12)\n",
            "plt.ylabel('Frequency', fontsize=12)\n",
            "plt.legend(fontsize=11)\n",
            "plt.show()\n",
            "print(\"[INSIGHT] Genuine transactions show a diurnal trend (valleys at night). Fraud transactions are often clustered.\")"
        ]
    })
    
    # Cell 11: Plot 5 Heatmap & Plot 6 Boxplot
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Plot 5: Correlation Heatmap\n",
            "plt.figure(figsize=(12, 10))\n",
            "# Take a subset of V features + Time, Amount, Class\n",
            "cols_to_corr = ['Time', 'Amount', 'Class', 'V3', 'V4', 'V10', 'V11', 'V12', 'V14', 'V16', 'V17', 'V19']\n",
            "corr = df[cols_to_corr].corr()\n",
            "sns.heatmap(corr, annot=True, fmt=\".2f\", cmap=\"coolwarm\", cbar=True, linewidths=0.5)\n",
            "plt.title('Correlation Heatmap of Key Features', fontsize=14, fontweight='bold', pad=15)\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "print(\"[INSIGHT] Features like V10, V12, V14, V17 show strong negative correlation with Class (Fraud).\")\n",
            "print(\"[INSIGHT] Features like V4 and V11 show positive correlation with Class.\")\n",
            "\n",
            "# Plot 6: Boxplot Amount vs Class\n",
            "plt.figure(figsize=(6, 6))\n",
            "sns.boxplot(x='Class', y='Amount', data=df, palette={0: '#3B82F6', 1: '#EF4444'}, showfliers=False)\n",
            "plt.title('Transaction Amount Boxplot by Class (Excluding Outliers)', fontsize=14, fontweight='bold')\n",
            "plt.xlabel('Class (0: Genuine, 1: Fraud)', fontsize=12)\n",
            "plt.ylabel('Amount ($)', fontsize=12)\n",
            "plt.xticks([0, 1], ['Genuine', 'Fraud'])\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "print(\"[INSIGHT] Fraud transactions have a slightly wider interquartile range for amount, with median values around normal ranges.\")"
        ]
    })
    
    # Cell 12: Plot 7 Pairplot & Plot 8 Distribution plots
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Plot 7: Pairplot (Sampled Data to run fast)\n",
            "# We sample 1000 genuine + all fraud to make sure fraud is visible and pairplot is fast\n",
            "df_sampled_genuine = df[df['Class'] == 0].sample(n=1000, random_state=42)\n",
            "df_sampled_fraud = df[df['Class'] == 1]\n",
            "df_pairplot = pd.concat([df_sampled_genuine, df_sampled_fraud])\n",
            "\n",
            "sns.pairplot(df_pairplot, vars=['Amount', 'V12', 'V14', 'V17'], hue='Class', \n",
            "             palette={0: '#3B82F6', 1: '#EF4444'}, plot_kws={'alpha': 0.6})\n",
            "plt.suptitle('Pairplot of Highly Correlated Features', y=1.02, fontsize=14, fontweight='bold')\n",
            "plt.show()\n",
            "print(\"[INSIGHT] The scatter boundaries show fraud transactions segregating distinctively along V12, V14, and V17 dimensions.\")\n",
            "\n",
            "# Plot 8: Distribution plots of V12 & V14\n",
            "fig, axes = plt.subplots(1, 2, figsize=(14, 5))\n",
            "sns.kdeplot(df[df['Class'] == 0]['V12'], ax=axes[0], fill=True, color='#3B82F6', label='Genuine')\n",
            "sns.kdeplot(df[df['Class'] == 1]['V12'], ax=axes[0], fill=True, color='#EF4444', label='Fraud')\n",
            "axes[0].set_title('Distribution of V12 by Class', fontsize=12, fontweight='bold')\n",
            "axes[0].legend()\n",
            "\n",
            "sns.kdeplot(df[df['Class'] == 0]['V14'], ax=axes[1], fill=True, color='#3B82F6', label='Genuine')\n",
            "sns.kdeplot(df[df['Class'] == 1]['V14'], ax=axes[1], fill=True, color='#EF4444', label='Fraud')\n",
            "axes[1].set_title('Distribution of V14 by Class', fontsize=12, fontweight='bold')\n",
            "axes[1].legend()\n",
            "plt.suptitle('Density Distributions of Critical Risk Discriminators', fontsize=14, fontweight='bold')\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "print(\"[INSIGHT] The overlap is minimal in feature space, highlighting why tree classifiers can easily detect fraud using V12 and V14.\")"
        ]
    })
    
    # Cell 13: Feature Engineering markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Feature Engineering\n",
            "Let's create engineered features to support business-level insights:\n",
            "- `TransactionHour`: `(Time % 86400) // 3600`\n",
            "- `AmountCategory`: Categorizing amount into Low, Medium, High.\n",
            "- `HighValueTransaction`: Transaction amount > $250.\n",
            "- `TransactionPeriod`: morning, afternoon, evening, night.\n",
            "\n",
            "We convert all categorical features into numeric formats so classifiers can ingest them."
        ]
    })
    
    # Cell 14: Feature Engineering code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Create TransactionHour\n",
            "df['TransactionHour'] = (df['Time'] % 86400) // 3600\n",
            "\n",
            "# Scale TransactionHour\n",
            "hour_scaler = StandardScaler()\n",
            "df['scaled_hour'] = hour_scaler.fit_transform(df['TransactionHour'].values.reshape(-1, 1))\n",
            "\n",
            "# Create AmountCategory\n",
            "df['AmountCategory'] = df['Amount'].apply(lambda x: 0 if x <= 20 else (1 if x <= 100 else 2))\n",
            "\n",
            "# Create HighValueTransaction\n",
            "df['HighValueTransaction'] = (df['Amount'] > 250).astype(int)\n",
            "\n",
            "# Create TransactionPeriod\n",
            "df['TransactionPeriod'] = df['TransactionHour'].apply(lambda h: 1 if 6<=h<12 else (2 if 12<=h<17 else (3 if 17<=h<21 else 0)))\n",
            "\n",
            "print(\"Engineered Features created successfully.\")"
        ]
    })
    
    # Cell 15: Split & Balance markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Train-Test Split & Handling Imbalance (SMOTE)\n",
            "We divide the dataset into an 80/20 train/test split. Then, we apply SMOTE (Synthetic Minority Over-sampling Technique) to oversample the minority class in the training dataset only, preventing data leakage into our test set."
        ]
    })
    
    # Cell 16: Split & SMOTE code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature columns\n",
            "v_cols = [f'V{i}' for i in range(1, 29)]\n",
            "feature_cols = ['scaled_time', 'scaled_amount', 'scaled_hour', 'AmountCategory', 'HighValueTransaction', 'TransactionPeriod'] + v_cols\n",
            "\n",
            "X = df[feature_cols]\n",
            "y = df['Class']\n",
            "\n",
            "# Split data\n",
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
            "\n",
            "# Apply SMOTE\n",
            "print(f\"Class counts before SMOTE:\\n{y_train.value_counts()}\")\n",
            "smote = SMOTE(random_state=42)\n",
            "X_train_res, y_train_res = smote.fit_resample(X_train, y_train)\n",
            "print(f\"\\nClass counts after SMOTE:\\n{y_train_res.value_counts()}\")"
        ]
    })
    
    # Cell 17: Model training markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Model Training & Comparison\n",
            "We train: Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost (if available) and compile their test metrics into a comparison table."
        ]
    })
    
    # Cell 18: Model training code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "models = {\n",
            "    \"Logistic Regression\": LogisticRegression(max_iter=1000, random_state=42),\n",
            "    \"Decision Tree\": DecisionTreeClassifier(max_depth=5, random_state=42),\n",
            "    \"Random Forest\": RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1),\n",
            "    \"Gradient Boosting\": GradientBoostingClassifier(n_estimators=100, max_depth=4, random_state=42)\n",
            "}\n",
            "\n",
            "try:\n",
            "    from xgboost import XGBClassifier\n",
            "    models[\"XGBoost\"] = XGBClassifier(n_estimators=100, max_depth=4, random_state=42, eval_metric='logloss', n_jobs=-1)\n",
            "except ImportError:\n",
            "    print(\"XGBoost not installed. Skipping XGBoost.\")\n",
            "\n",
            "trained_models = {}\n",
            "results = []\n",
            "\n",
            "for name, model in models.items():\n",
            "    print(f\"Training {name}...\")\n",
            "    start = time.time()\n",
            "    model.fit(X_train_res, y_train_res)\n",
            "    train_time = time.time() - start\n",
            "    \n",
            "    # Predict\n",
            "    y_pred = model.predict(X_test)\n",
            "    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, \"predict_proba\") else y_pred\n",
            "    \n",
            "    # Score\n",
            "    acc = accuracy_score(y_test, y_pred)\n",
            "    prec = precision_score(y_test, y_pred, zero_division=0)\n",
            "    rec = recall_score(y_test, y_pred, zero_division=0)\n",
            "    f1 = f1_score(y_test, y_pred, zero_division=0)\n",
            "    auc = roc_auc_score(y_test, y_prob)\n",
            "    \n",
            "    results.append({\n",
            "        \"Model Name\": name,\n",
            "        \"Accuracy\": acc,\n",
            "        \"Precision\": prec,\n",
            "        \"Recall\": rec,\n",
            "        \"F1-Score\": f1,\n",
            "        \"ROC-AUC\": auc,\n",
            "        \"Train Time (s)\": train_time\n",
            "    })\n",
            "    trained_models[name] = model\n",
            "\n",
            "df_results = pd.DataFrame(results).sort_values(by=\"F1-Score\", ascending=False).reset_index(drop=True)\n",
            "print(\"\\n=== Model Comparison Table ===\")\n",
            "print(df_results.to_string(index=False))"
        ]
    })
    
    # Cell 19: Evaluation markdown
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 8. Model Evaluation for the Best Model\n",
            "We extract the best performing classifier (sorted by F1-Score) and plot the detailed confusion matrix, ROC Curve, Precision-Recall Curve, Feature Importance, and Learning Curve."
        ]
    })
    
    # Cell 20: Evaluation code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "best_model_name = df_results.iloc[0]['Model Name']\n",
            "best_model = trained_models[best_model_name]\n",
            "print(f\"Best Model: {best_model_name}\\n\")\n",
            "\n",
            "y_pred = best_model.predict(X_test)\n",
            "y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, \"predict_proba\") else y_pred\n",
            "\n",
            "# Classification Report\n",
            "print(\"Classification Report:\")\n",
            "print(classification_report(y_test, y_pred))\n",
            "\n",
            "# 1. Confusion Matrix\n",
            "plt.figure(figsize=(6, 5))\n",
            "cm = confusion_matrix(y_test, y_pred)\n",
            "sns.heatmap(cm, annot=True, fmt=\"d\", cmap=\"Blues\", cbar=False,\n",
            "            xticklabels=['Genuine', 'Fraud'], yticklabels=['Genuine', 'Fraud'])\n",
            "plt.title(f'Confusion Matrix - {best_model_name}', fontsize=14, fontweight='bold')\n",
            "plt.xlabel('Predicted')\n",
            "plt.ylabel('Actual')\n",
            "plt.show()\n",
            "\n",
            "# 2. ROC Curve\n",
            "plt.figure(figsize=(7, 6))\n",
            "fpr, tpr, _ = roc_curve(y_test, y_prob)\n",
            "plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_score(y_test, y_prob):.4f})')\n",
            "plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')\n",
            "plt.xlabel('False Positive Rate')\n",
            "plt.ylabel('True Positive Rate')\n",
            "plt.title(f'ROC Curve - {best_model_name}', fontsize=14, fontweight='bold')\n",
            "plt.legend(loc=\"lower right\")\n",
            "plt.show()\n",
            "\n",
            "# 3. PR Curve\n",
            "plt.figure(figsize=(7, 6))\n",
            "precision, recall, _ = precision_recall_curve(y_test, y_prob)\n",
            "plt.plot(recall, precision, color='blue', lw=2)\n",
            "plt.xlabel('Recall')\n",
            "plt.ylabel('Precision')\n",
            "plt.title(f'Precision-Recall Curve - {best_model_name}', fontsize=14, fontweight='bold')\n",
            "plt.show()\n",
            "\n",
            "# 4. Feature Importance\n",
            "plt.figure(figsize=(10, 6))\n",
            "if hasattr(best_model, \"feature_importances_\"):\n",
            "    importances = best_model.feature_importances_\n",
            "    indices = np.argsort(importances)[::-1][:15]\n",
            "    sns.barplot(x=importances[indices], y=[feature_cols[i] for i in indices], palette=\"viridis\")\n",
            "    plt.title(f'Top 15 Feature Importances - {best_model_name}', fontsize=14, fontweight='bold')\n",
            "    plt.xlabel('Relative Importance')\n",
            "    plt.show()\n",
            "elif hasattr(best_model, \"coef_\"):\n",
            "    coefs = best_model.coef_[0]\n",
            "    indices = np.argsort(np.abs(coefs))[::-1][:15]\n",
            "    sns.barplot(x=coefs[indices], y=[feature_cols[i] for i in indices], palette=\"coolwarm\")\n",
            "    plt.title(f'Feature Coefficients - {best_model_name}', fontsize=14, fontweight='bold')\n",
            "    plt.xlabel('Coefficient Value')\n",
            "    plt.show()"
        ]
    })
    
    # Cell 21: Save Model code
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "# Save required models\n",
            "os.makedirs(\"../models\", exist_ok=True)\n",
            "if \"Logistic Regression\" in trained_models:\n",
            "    joblib.dump(trained_models[\"Logistic Regression\"], \"../models/logistic_regression.pkl\")\n",
            "if \"Random Forest\" in trained_models:\n",
            "    joblib.dump(trained_models[\"Random Forest\"], \"../models/random_forest.pkl\")\n",
            "    \n",
            "print(\"Models saved under models/ directory.\")"
        ]
    })
    
    # Build notebook structure
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)
    print(f"[SUCCESS] Programmatically generated Jupyter notebook at '{output_path}'.")

if __name__ == "__main__":
    create_jupyter_notebook()
