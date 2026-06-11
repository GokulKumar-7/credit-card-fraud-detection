# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using three classification algorithms, with Random Forest identified as the optimal model achieving a perfect ROC AUC score of 1.0 and an error rate of just 0.015%.

## Problem Statement
Billions of dollars are lost annually due to credit card fraud. This project analyses European cardholders' transaction data (2023) from Kaggle to build and compare machine learning models capable of identifying fraudulent transactions — addressing key challenges such as anonymised PCA-transformed features, class imbalance, and multi-collinearity.

## Models Compared

| Model | True Positive | True Negative | False Positive | False Negative |
|---|---|---|---|---|
| Logistic Regression | 61,114 | 71,984 | 56 | 119 |
| Random Forest | 72,040 | 61,212 | 6 | 15 |
| XGBoost | 72,046 | 61,197 | 9 | 21 |

**Winner: Random Forest** — lowest error rate with fewer computational requirements than XGBoost.

## Results

- **ROC AUC Score:** 1.0
- **Accuracy:** 100%
- **Error Rate:** 0.015%
- **Precision / Recall / F1:** 1.00 across all metrics

## Key Techniques

- Exploratory Data Analysis (EDA) on PCA-transformed features
- Pearson correlation heatmap for identifying multicollinearity
- Class weighting (legitimate: 1.0, fraudulent: 2.0) to handle class imbalance
- Z-score standardisation of the `Amount` feature
- Feature importance analysis using Random Forest
- Model evaluation via confusion matrix, ROC-AUC curve, and classification report

## Project Structure
credit-card-fraud-detection/
├── notebooks/
│   ├── Logistic regression (1).ipynb
│   ├── Random_forest (1).ipynb
│   └── XGBoost_2024_10_28 (1).ipynb
├── reports/
│   └── Credit card fraud detection.pdf
└── .gitignore
## Tech Stack

- **Language:** Python
- **Libraries:** pandas, numpy, scikit-learn, XGBoost, matplotlib, seaborn
- **Environment:** Jupyter Notebook / Google Colab
- **Dataset:** Kaggle — European cardholders credit card transactions (2023)

## How to Run

1. Clone the repo
```bash
   git clone https://github.com/GokulKumar-7/credit-card-fraud-detection.git
   cd credit-card-fraud-detection
```
2. Install dependencies
```bash
   pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```
3. Download the dataset from Kaggle and place it in the root folder
4. Open any notebook in the `notebooks/` folder and run all cells

## Conclusions

Random Forest outperforms both Logistic Regression and XGBoost for fraud detection — it is robust to outliers, handles multicollinearity in PCA-transformed data, and delivers near-perfect results with lower computational cost than XGBoost. Class weighting was critical to prevent the model from being biased towards legitimate transactions.

## Future Improvements

- Implement Isolation Forest for faster anomaly detection with lower memory usage
- Apply Robust Scaler instead of Z-score to better handle outliers
- Map principal components back to original features using biplots to improve model interpretability
