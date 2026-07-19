# Power BI Fraud Detection Dashboard Specification & Design Guide

This guide provides the complete blueprint for building the **Credit Card Fraud Detection Dashboard** in Power BI Desktop using the exported dataset `outputs/prediction.csv`.

---

## 1. Dashboard Color Palette & Styling (Dark Premium Theme)

To create a visually stunning, production-ready interface, we adopt a modern **deep navy dark mode theme**:

- **Dashboard Page Background**: `#0B0F19` (Deep Slate / Dark Navy)
- **Visual Containers Background**: `#1E293B` (Slate Blue / Dark Grey)
- **Primary Text Color**: `#F8FAFC` (Off-White)
- **Secondary/Supporting Text**: `#94A3B8` (Cool Grey)
- **Genuine Transaction Accent**: `#3B82F6` (Electric Blue)
- **Fraudulent Transaction Accent**: `#EF4444` (Vibrant Crimson Red)
- **Neutral Accent**: `#10B981` (Emerald Green - for predictions matching actual class)

---

## 2. Ingestion & Data Preparation

1. Open **Power BI Desktop**.
2. Click **Get Data** -> **Text/CSV**.
3. Navigate and select the exported prediction file: `outputs/prediction.csv`.
4. In the Power Query editor:
   - Ensure the column types are inferred correctly:
     - `Time`, `TransactionHour`, `Amount`, `Actual_Class`, `Predicted_Class`, `Fraud_Probability` -> **Numeric (Decimal / Integer)**.
     - `Transaction_Period_Label`, `Amount_Category_Label`, `High_Value_Label` -> **Text**.
   - Click **Close & Apply**.

---

## 3. DAX Calculated Measures

Create a new calculated table or add the following DAX measures to the `prediction` table:

```dax
// 1. Total Transactions Count
Total Transactions = COUNT(prediction[Actual_Class])

// 2. Total Fraudulent Transactions
Fraud Transactions = CALCULATE(
    COUNT(prediction[Actual_Class]), 
    prediction[Actual_Class] == 1
)

// 3. Total Genuine Transactions
Genuine Transactions = CALCULATE(
    COUNT(prediction[Actual_Class]), 
    prediction[Actual_Class] == 0
)

// 4. Fraud Percentage of Total Transactions (Format as Percentage: 0.00%)
Fraud Percentage = DIVIDE([Fraud Transactions], [Total Transactions], 0)

// 5. Average Transaction Amount (Format as Currency: $#,##0.00)
Average Amount = AVERAGE(prediction[Amount])

// 6. Highest Fraud Transaction Amount (Format as Currency: $#,##0.00)
Highest Fraud Amount = CALCULATE(
    MAX(prediction[Amount]), 
    prediction[Actual_Class] == 1
)

// 7. Model Accuracy (Format as Percentage: 0.00%)
Model Accuracy = 
VAR CorrectPredictions = CALCULATE(
    COUNT(prediction[Actual_Class]),
    prediction[Actual_Class] == prediction[Predicted_Class]
)
RETURN DIVIDE(CorrectPredictions, [Total Transactions], 0)
```

---

## 4. Dashboard Canvas Layout & Visuals

Set Canvas background to Solid `#0B0F19` with **0% transparency**. Enable visual borders with rounded corners (12px) and a subtle drop shadow on all visual containers (`#1E293B`).

### Row 1: KPI Summary Cards (Top Row)
*Arrange these horizontally across the top of the canvas.*

1. **Total Transactions Card**
   - **Measure**: `[Total Transactions]`
   - **Formatting**: Title "Total Transactions", Callout value color `#F8FAFC`, background `#1E293B`.
2. **Fraud Transactions Card**
   - **Measure**: `[Fraud Transactions]`
   - **Formatting**: Callout value color `#EF4444` (Vibrant Red) to emphasize financial risk.
3. **Genuine Transactions Card**
   - **Measure**: `[Genuine Transactions]`
   - **Formatting**: Callout value color `#3B82F6` (Electric Blue).
4. **Fraud Percentage Card**
   - **Measure**: `[Fraud Percentage]`
   - **Formatting**: Callout value color `#EF4444`. Represents the system's baseline anomaly rate (~0.17%).
5. **Average Amount Card**
   - **Measure**: `[Average Amount]`
   - **Formatting**: Callout value color `#F8FAFC`.
6. **Highest Fraud Amount Card**
   - **Measure**: `[Highest Fraud Amount]`
   - **Formatting**: Callout value color `#EF4444`. Highlight the single worst-case loss scenario.

---

### Row 2: Distribution & Trends (Middle Row)

1. **Fraud vs Genuine (Donut Chart)**
   - **Legend**: `Actual_Class` (Alias: 0 = "Genuine", 1 = "Fraud")
   - **Values**: `[Total Transactions]`
   - **Colors**: Genuine (`#3B82F6`), Fraud (`#EF4444`).
   - **Insight**: Visually captures the extreme class imbalance.

2. **Hourly Fraud Trend (Line / Area Chart)**
   - **Axis (X)**: `TransactionHour` (Sorted sequentially 0 to 23)
   - **Values (Y)**: `[Fraud Transactions]`
   - **Colors**: Red line (`#EF4444`) with standard shading under the curve.
   - **Insight**: Pinpoints off-peak hours (e.g. late night) where fraudulent activity peaks.

3. **Transaction Amount Distribution (Clustered Column Chart)**
   - **Axis (X)**: `Amount_Category_Label` (Low, Medium, High)
   - **Values (Y)**: `[Total Transactions]` and `[Fraud Transactions]` (Dual axis or side-by-side)
   - **Insight**: Demonstrates that while genuine transactions occupy all ranges, fraud is heavily clustered in specific brackets.

---

### Row 3: Model Performance & Analysis (Bottom Row)

1. **Confidence Matrix (Matrix / Confusion Matrix Visual)**
   - **Rows**: `Actual_Class` (0 / 1)
   - **Columns**: `Predicted_Class` (0 / 1)
   - **Values**: `[Total Transactions]`
   - **Formatting**: Enable **Conditional Formatting** (Background Color scale) using light blue for correct classifications (TN/TP) and light red for errors (FP/FN) to highlight model performance visually.

2. **Fraud Probability Distribution (Histogram / Bar Chart)**
   - **Axis (X)**: `Fraud_Probability` (Grouped using a 10-bin group: 0.0 - 0.1, 0.1 - 0.2 ... 0.9 - 1.0)
   - **Values (Y)**: `[Total Transactions]`
   - **Color**: Heatmap gradient shifting from Electric Blue (`#3B82F6`) at low risk to Crimson Red (`#EF4444`) at high risk.
   - **Insight**: Shows the model's confidence distribution, reflecting clear segregation between benign and anomalous transactions.

3. **Feature Importance (Horizontal Bar Chart)**
   - *Note: Import the feature importance weights exported in outputs/model_comparison.csv or build a static table.*
   - **Axis (Y)**: `Feature Name`
   - **Values (X)**: `Relative Importance` / `Weight`
   - **Color**: `#10B981` (Emerald Green) or `#3B82F6`.
   - **Insight**: Explains the transparency and interpretability of the ML model, showing which factors drive detection decisions.

---

### Right Sidebar: Interactive Slicers

Place these slicers vertically on the left or right sidebar to allow real-time dashboard filtering:

1. **Amount Slicer** (Slider range visual on the `Amount` column)
2. **Transaction Period Slicer** (Checkbox list of `Transaction_Period_Label`: Morning, Afternoon, Evening, Night)
3. **Prediction Accuracy Slicer** (Comparison filter of actual vs predicted flag)

---

## 5. Summary Dashboard Interactions

- **Cross-Filtering**: Clicking on "Fraud" in the Donut Chart should automatically filter the Line Chart, Amount Distribution, and Slicers to display fraudulent records exclusively.
- **Tooltips**: Add custom tooltips showing `Average Amount` and `Fraud Probability` when hovering over data points on the Hourly Fraud Trend line.
