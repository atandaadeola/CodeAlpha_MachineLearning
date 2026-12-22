"""Task 1: Credit scoring - predict whether a loan is approved."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "loan_data.csv").drop_duplicates()

# Feature engineering
df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
df["LoanToIncome"] = df["LoanAmount"] * 1000 / df["TotalIncome"]   # LoanAmount is in thousands
df["MonthlyPayment"] = df["LoanAmount"] / df["Loan_Amount_Term"]   # ignores interest

X = df.drop(columns=["Loan_ID", "Loan_Status"])
y = (df["Loan_Status"] == "Y").astype(int)

categorical = ["Gender", "Married", "Dependents", "Education", "Self_Employed",
               "Property_Area", "Credit_History"]
numeric = [c for c in X.columns if c not in categorical]

prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric),
    ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")),
                      ("encode", OneHotEncoder(handle_unknown="ignore"))]), categorical),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", prep), ("model", model)])
    cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    rows.append({"Model": name, "CV ROC-AUC": cv_auc,
                 "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "ROC-AUC": roc_auc_score(y_test, prob)})
    fitted[name] = pipe

results = pd.DataFrame(rows).set_index("Model").round(3)
print(results)
results.to_csv(HERE / "results.csv")

best = results["CV ROC-AUC"].idxmax()   # chosen on training data, not the test set
print("\nBest model:", best)
ConfusionMatrixDisplay.from_estimator(fitted[best], X_test, y_test,
                                      display_labels=["Rejected", "Approved"])
plt.title(best)
plt.savefig(HERE / "confusion_matrix.png", bbox_inches="tight")
ax = plt.figure().gca()
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, X_test, y_test, name=name, ax=ax)
plt.savefig(HERE / "roc_curve.png", bbox_inches="tight")
