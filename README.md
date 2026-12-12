# CM2604 – Telco Customer Churn Prediction

Individual coursework for **CM2604 Machine Learning** (IIT / Robert Gordon University).
The project predicts whether a telecom customer will churn using the IBM Telco Customer Churn dataset, and compares **K-Nearest Neighbours**, **Logistic Regression** and **Random Forest** before and after hyperparameter tuning.

## Repository structure

```
├── Data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # dataset (7,043 customers, 21 attributes)
├── figures/                                   # plots and results produced by Main.py
├── Main.py                                    # full pipeline: cleaning, EDA, preprocessing, training, evaluation
├── requirements.txt                           # Python dependencies
└── README.md
```

## What `Main.py` does

1. **Data cleaning** – converts `TotalCharges` to numeric, fills the 11 blanks (tenure = 0 customers) with 0, drops `customerID`, encodes `Churn` as 1/0.
2. **Exploratory data analysis** – saves churn distribution, numeric distributions by churn, churn rate by category and a correlation heatmap to `figures/`.
3. **Preprocessing** – stratified 80/20 train/test split; `StandardScaler` for numeric features and `OneHotEncoder` for categorical features inside a `Pipeline` to avoid data leakage.
4. **Baseline models** – KNN, Logistic Regression and Random Forest with default settings.
5. **Hyperparameter tuning** – `GridSearchCV` with 5-fold stratified cross-validation, optimising F1-score.
6. **Evaluation** – accuracy, precision, recall, F1 and ROC-AUC on the test set, confusion matrices, ROC curves and Random Forest feature importance.

## How to run

Requires Python 3.10 or later.

```bash
git clone https://github.com/BuwanekaBandara/CM2604-Telco-Customer-Churn.git
cd CM2604-Telco-Customer-Churn

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
python Main.py
```

Run the script from the repository root so the relative path `Data/...` resolves. Tuning takes about a minute. Results are printed to the console and figures are written to `figures/`, with the baseline vs tuned table saved as `figures/results_comparison.csv`.

## Results (test set, tuned models)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| KNN | 0.786 | 0.597 | 0.602 | 0.599 | 0.830 |
| Logistic Regression | 0.742 | 0.509 | 0.786 | 0.618 | 0.841 |
| **Random Forest** | 0.754 | 0.524 | **0.794** | **0.631** | **0.842** |

The tuned Random Forest gave the best F1-score and recall. Contract type, tenure and lack of online security or tech support were the strongest churn predictors.

## Dataset

BlastChar (2018) *Telco Customer Churn* [Dataset]. Kaggle. Available at: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
