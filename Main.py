import pandas as pd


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