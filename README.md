# CodeAlpha Machine Learning Internship

Three machine learning projects by Atanda Adeola.

| Folder | Task | Method 

| `task1_credit_scoring` | Task 1: Credit scoring | Logistic Regression, Decision Tree, Random Forest |
| `task3_handwritten_recognition` | Task 3: Handwritten digit recognition | Convolutional Neural Network |
| `task4_disease_prediction` | Task 4: Diabetes prediction | Logistic Regression, Random Forest, XGBoost |

## Setup
    pip install -r requirements.txt

## Results

### Task 1: Credit scoring
Data: 614 loan applications. The target is `Loan_Status` (approved or not). This records approval,
not repayment, so it is only a proxy for creditworthiness.

All three models reached 86.2% test accuracy (123 test rows). Random Forest was chosen because it had
the best cross-validation ROC-AUC (0.779). Its test scores: precision 0.840, recall 0.988, F1 0.908,
ROC-AUC 0.870.

### Task 3: Handwritten digit recognition
Data: MNIST (60,000 training and 10,000 test images).
Test accuracy: 0.9918

### Task 4: Diabetes prediction
Data: BRFSS 2015 health indicators (253,680 rows, 229,474 after removing duplicate rows).
Only 15.3% of people have diabetes, so class weights were used and accuracy alone is not a good measure.
XGBoost had the best validation ROC-AUC. Full scores are in `task4_disease_prediction/results.csv`.
SVM was left out because it is very slow on a dataset this large.

This is a learning project, not a medical diagnostic tool.
