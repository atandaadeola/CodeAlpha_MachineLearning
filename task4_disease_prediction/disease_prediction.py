"""Task 4: Diabetes prediction from health indicators (BRFSS 2015)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

HERE = Path(__file__).parent
df = pd.read_csv(HERE / "diabetes_binary_health_indicators_BRFSS2015.csv")
df = df.drop_duplicates()   # stops identical rows landing in both train and test

X = df.drop(columns="Diabetes_binary")
y = df["Diabetes_binary"].astype(int)
print(f"Rows: {len(df)}, share with diabetes: {y.mean():.1%}")

# Training / validation / test = 60 / 20 / 20
X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25,
                                                  stratify=y_rest, random_state=42)

ratio = (y_train == 0).sum() / (y_train == 1).sum()   # handles class imbalance
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
                                         LogisticRegression(max_iter=1000, class_weight="balanced")),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                            n_jobs=-1, random_state=42),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             scale_pos_weight=ratio, n_jobs=-1, random_state=42),
}

val_scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    val_scores[name] = roc_auc_score(y_val, model.predict_proba(X_val)[:, 1])

rows = []
for name, model in models.items():
    pred = model.predict(X_test)
    rows.append({"Model": name, "Validation ROC-AUC": val_scores[name],
                 "Accuracy": accuracy_score(y_test, pred),
                 "Precision": precision_score(y_test, pred),
                 "Recall": recall_score(y_test, pred),
                 "F1": f1_score(y_test, pred),
                 "ROC-AUC": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])})

results = pd.DataFrame(rows).set_index("Model").round(3)
print(results)
results.to_csv(HERE / "results.csv")

best = max(val_scores, key=val_scores.get)
print("\nBest model:", best)
ConfusionMatrixDisplay.from_estimator(models[best], X_test, y_test,
                                      display_labels=["No diabetes", "Diabetes"])
plt.title(best)
plt.savefig(HERE / "confusion_matrix.png", bbox_inches="tight")
