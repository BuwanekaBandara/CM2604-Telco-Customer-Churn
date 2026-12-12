import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)


df = pd.read_csv("Data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
print("Shape:", df.shape)
df.info()                     

df_clean = df.copy()    

# TotalCharges is text with blanks -> convert to number
df_clean["TotalCharges"] = pd.to_numeric(df_clean["TotalCharges"], errors="coerce")
print("\nMissing TotalCharges:", df_clean["TotalCharges"].isna().sum())
print("Their tenure values:", df_clean.loc[df_clean["TotalCharges"].isna(), "tenure"].unique())

# New customers (tenure 0) have not been charged yet, so 0 is the true value
df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(0)

# Drop the ID column, it has no predictive meaning
df_clean = df_clean.drop(columns=["customerID"])

# Target as 1/0
df_clean["Churn"] = df_clean["Churn"].map({"Yes": 1, "No": 0})

print("\nDuplicate rows:", df_clean.duplicated().sum())
print("\nClass balance:\n", df_clean["Churn"].value_counts(normalize=True).round(3))
print("\nNumeric summary:\n", df_clean.describe().round(2))

# ===================== EDA =====================
os.makedirs("figures", exist_ok=True)
sns.set_theme(style="whitegrid")

# 1. Target distribution
plt.figure(figsize=(5, 4))
sns.countplot(x="Churn", data=df_clean)
plt.title("Churn distribution (0 = stayed, 1 = churned)")
plt.savefig("figures/01_churn_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# 2. Numeric features split by churn
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, num_cols):
    sns.histplot(data=df_clean, x=col, hue="Churn", kde=True, stat="density",
                 common_norm=False, ax=ax)
    ax.set_title(f"{col} by churn")
plt.savefig("figures/02_numeric_by_churn.png", dpi=150, bbox_inches="tight")
plt.close()

# 3. Churn rate for key categorical columns
cat_cols = ["Contract", "InternetService", "PaymentMethod",
            "TechSupport", "OnlineSecurity", "PaperlessBilling"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flat, cat_cols):
    rate = df_clean.groupby(col)["Churn"].mean().sort_values(ascending=False)
    sns.barplot(x=rate.index, y=rate.values, ax=ax)
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("Churn rate")
    ax.tick_params(axis="x", rotation=20)
plt.tight_layout()
plt.savefig("figures/03_churn_rate_by_category.png", dpi=150, bbox_inches="tight")
plt.close()

# 4. Correlation of numeric features
plt.figure(figsize=(6, 5))
sns.heatmap(df_clean[num_cols + ["SeniorCitizen", "Churn"]].corr(),
            annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlation of numeric features")
plt.savefig("figures/04_correlation.png", dpi=150, bbox_inches="tight")
plt.close()

# Numbers to quote in the report
for col in cat_cols:
    print(f"\nChurn rate by {col}:\n",
          df_clean.groupby(col)["Churn"].mean().round(3).sort_values(ascending=False))
print("\nMedian tenure: churned =", df_clean.loc[df_clean.Churn == 1, "tenure"].median(),
      "| stayed =", df_clean.loc[df_clean.Churn == 0, "tenure"].median())

# ===================== PREPROCESSING =====================

X = df_clean.drop(columns=["Churn"])
y = df_clean["Churn"]

numeric_features = num_cols + ["SeniorCitizen"]
categorical_features = [c for c in X.columns if c not in numeric_features]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Churn rate train/test:", round(y_train.mean(), 3), round(y_test.mean(), 3))

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])

def evaluate(name, model):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {"Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred),
            "ROC-AUC": roc_auc_score(y_test, y_prob)}

# ===================== BASELINE MODELS (default settings) =====================
baseline_models = {
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(random_state=42),
}
baseline_results = []
for name, clf in baseline_models.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    baseline_results.append(evaluate(name, pipe))

baseline_df = pd.DataFrame(baseline_results).set_index("Model").round(3)
print("\nBaseline results (test set):\n", baseline_df)