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
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay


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

# ===================== HYPERPARAMETER TUNING =====================


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

param_grids = {
    "KNN": (KNeighborsClassifier(), {
        "model__n_neighbors": [5, 11, 21, 31, 41],
        "model__weights": ["uniform", "distance"],
        "model__p": [1, 2],               # 1 = Manhattan, 2 = Euclidean distance
    }),
    "Logistic Regression": (LogisticRegression(max_iter=1000), {
        "model__C": [0.01, 0.1, 1, 10],   # smaller C = stronger regularisation
        "model__class_weight": [None, "balanced"],
    }),
    "Random Forest": (RandomForestClassifier(random_state=42, n_jobs=-1), {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 8, 12],
        "model__min_samples_leaf": [1, 5],
        "model__class_weight": [None, "balanced"],
    }),
}

tuned_models = {}
tuned_results = []
for name, (clf, grid) in param_grids.items():
    pipe = Pipeline([("prep", preprocessor), ("model", clf)])
    search = GridSearchCV(pipe, grid, scoring="f1", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"\n{name} best params: {search.best_params_}")
    print(f"{name} best CV F1: {search.best_score_:.3f}")
    tuned_models[name] = search.best_estimator_
    tuned_results.append(evaluate(name, search.best_estimator_))

tuned_df = pd.DataFrame(tuned_results).set_index("Model").round(3)
print("\nTuned results (test set):\n", tuned_df)

comparison = pd.concat({"Baseline": baseline_df, "Tuned": tuned_df})
print("\nBaseline vs tuned:\n", comparison)
comparison.to_csv("figures/results_comparison.csv")

# Confusion matrices of the tuned models
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, tuned_models.items()):
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax,
                                          display_labels=["Stay", "Churn"], colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig("figures/05_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close()

# ROC curves of the tuned models on one plot
fig, ax = plt.subplots(figsize=(6, 5))
for name, model in tuned_models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.legend()
ax.set_title("ROC curves (tuned models)")
plt.savefig("figures/06_roc_curves.png", dpi=150, bbox_inches="tight")
plt.close()

# Top 10 features according to the tuned Random Forest
rf = tuned_models["Random Forest"]
feature_names = rf.named_steps["prep"].get_feature_names_out()
importances = pd.Series(rf.named_steps["model"].feature_importances_, index=feature_names)
top10 = importances.sort_values(ascending=False).head(10)
plt.figure(figsize=(7, 5))
sns.barplot(x=top10.values, y=top10.index)
plt.title("Top 10 features (Random Forest)")
plt.savefig("figures/07_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nTop 10 features:\n", top10.round(3))