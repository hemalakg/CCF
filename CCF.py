
# ================================================================
# PROJECT: MASTERCARD CREDIT CARD FRAUD DETECTION SYSTEM
# Using Data Science and Machine Learning
# ================================================================

# 1. IMPORT REQUIRED LIBRARIES

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    RocCurveDisplay
)

import warnings
warnings.filterwarnings("ignore")

sns.set_style("whitegrid")

print("=" * 70)
print("       MASTERCARD CREDIT CARD FRAUD DETECTION SYSTEM")
print("              USING MACHINE LEARNING")
print("=" * 70)


# 2. LOAD DATASET

df = pd.read_csv("creditcard.csv")

print("\nDATASET LOADED SUCCESSFULLY")

print(df.head())

print("\nDATASET INFORMATION")

print(df.info())

print("\nDATASET SHAPE:", df.shape)


# 3. DATA PREPROCESSING

print("\nPERFORMING DATA PREPROCESSING...")

# Check missing values
print("\nMissing Values:")

print(df.isnull().sum().sum())

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Separate features and target
X = df.drop("Class", axis=1)

y = df["Class"]

print("\nDATA PREPROCESSING COMPLETED")

print("\nLegitimate Transactions:", (y == 0).sum())

print("Fraudulent Transactions:", (y == 1).sum())


# 4. DATA VISUALIZATION

plt.figure(figsize=(8, 5))

sns.countplot(
    x=y,
    hue=y,
    palette="Set2",
    legend=False
)

plt.title("Distribution of Credit Card Transactions")
plt.xlabel("Transaction Class (0 = Normal, 1 = Fraud)")
plt.ylabel("Number of Transactions")

plt.tight_layout()
plt.show()


# 5. TRANSACTION AMOUNT ANALYSIS

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Amount",
    bins=50,
    kde=True
)

plt.title("Distribution of Transaction Amounts")
plt.xlabel("Transaction Amount")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()


# 6. FRAUD VS LEGITIMATE TRANSACTION AMOUNT

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="Class",
    y="Amount",
    hue="Class",
    palette="Set1",
    showfliers=False,
    legend=False
)

plt.title("Transaction Amount: Fraud vs Legitimate")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")

plt.tight_layout()
plt.show()


# 7. FEATURE SCALING

print("\nAPPLYING FEATURE SCALING...")

scaler = StandardScaler()

X_scaled = X.copy()

# Scale Time and Amount
X_scaled[["Time", "Amount"]] = scaler.fit_transform(
    X_scaled[["Time", "Amount"]]
)

print("FEATURE SCALING COMPLETED")


# 8. SPLIT DATASET

X_train, X_test, y_train, y_test = train_test_split(

    X_scaled,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y

)

print("\nDATASET SPLIT COMPLETED")

print("Training Records:", X_train.shape[0])

print("Testing Records:", X_test.shape[0])


# 9. LOGISTIC REGRESSION MODEL

print("\nTRAINING LOGISTIC REGRESSION MODEL...")

lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_probabilities = lr_model.predict_proba(X_test)[:, 1]

print("LOGISTIC REGRESSION TRAINING COMPLETED")


# 10. RANDOM FOREST MODEL

print("\nTRAINING RANDOM FOREST MODEL...")

rf_model = RandomForestClassifier(

    n_estimators=100,
    max_depth=12,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=-1

)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_probabilities = rf_model.predict_proba(X_test)[:, 1]

print("RANDOM FOREST TRAINING COMPLETED")


# 11. MODEL EVALUATION FUNCTION

def evaluate_model(name, actual, predicted, probabilities):

    print("\n" + "=" * 60)

    print(name, "MODEL EVALUATION")

    print("=" * 60)

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        zero_division=0
    )

    auc = roc_auc_score(
        actual,
        probabilities
    )

    print("Accuracy :", round(accuracy * 100, 2), "%")

    print("Precision:", round(precision * 100, 2), "%")

    print("Recall   :", round(recall * 100, 2), "%")

    print("F1 Score :", round(f1 * 100, 2), "%")

    print("ROC-AUC  :", round(auc, 4))

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            actual,
            predicted,
            zero_division=0
        )
    )

    return {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    }


# 12. EVALUATE BOTH MODELS

lr_results = evaluate_model(
    "LOGISTIC REGRESSION",
    y_test,
    lr_predictions,
    lr_probabilities
)

rf_results = evaluate_model(
    "RANDOM FOREST",
    y_test,
    rf_predictions,
    rf_probabilities
)


# 13. CONFUSION MATRIX - LOGISTIC REGRESSION

plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix(y_test, lr_predictions),
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.show()


# 14. CONFUSION MATRIX - RANDOM FOREST

plt.figure(figsize=(7, 5))

sns.heatmap(
    confusion_matrix(y_test, rf_predictions),
    annot=True,
    fmt="d",
    cmap="Reds"
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.show()


# 15. MODEL PERFORMANCE COMPARISON

results = pd.DataFrame([
    lr_results,
    rf_results
])

print("\nMODEL PERFORMANCE COMPARISON")

print(results.round(4))


# 16. PERFORMANCE VISUALIZATION

performance = results.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
]

performance.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Machine Learning Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")

plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# 17. ROC CURVE COMPARISON

plt.figure(figsize=(9, 6))

RocCurveDisplay.from_predictions(
    y_test,
    lr_probabilities,
    name="Logistic Regression"
)

RocCurveDisplay.from_predictions(
    y_test,
    rf_probabilities,
    name="Random Forest"
)

plt.title("ROC Curve Comparison")

plt.tight_layout()
plt.show()


# 18. FEATURE IMPORTANCE

feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(12, 7))

feature_importance.head(15).sort_values().plot(
    kind="barh",
    color="teal"
)

plt.title("Top 15 Important Features")
plt.xlabel("Importance Score")

plt.tight_layout()
plt.show()


# 19. PREDICT SAMPLE TRANSACTIONS FROM TEST DATA

print("\nSAMPLE TRANSACTION PREDICTIONS")

sample_data = X_test.iloc[:10]

sample_predictions = rf_model.predict(sample_data)

sample_probabilities = rf_model.predict_proba(
    sample_data
)[:, 1]

sample_results = pd.DataFrame({

    "Actual_Class": y_test.loc[sample_data.index].values,

    "Predicted_Class": sample_predictions,

    "Fraud_Probability": sample_probabilities

})

sample_results["Transaction_Status"] = np.where(
    sample_results["Predicted_Class"] == 1,
    "Fraudulent",
    "Legitimate"
)

print(sample_results)


# 20. FRAUD DETECTION SUMMARY

total_transactions = len(y_test)

detected_fraud = int(
    ((rf_predictions == 1) & (y_test == 1)).sum()
)

false_alerts = int(
    ((rf_predictions == 1) & (y_test == 0)).sum()
)

missed_fraud = int(
    ((rf_predictions == 0) & (y_test == 1)).sum()
)

print("\n" + "=" * 70)

print("              FRAUD DETECTION SUMMARY")

print("=" * 70)

print("Total Test Transactions:", total_transactions)

print("Detected Fraud Transactions:", detected_fraud)

print("False Fraud Alerts:", false_alerts)

print("Missed Fraud Transactions:", missed_fraud)

print(
    "Fraud Detection Recall:",
    round(
        recall_score(y_test, rf_predictions) * 100,
        2
    ),
    "%"
)


# 21. SAVE MODEL RESULTS

results.to_csv(
    "Fraud_Model_Performance.csv",
    index=False
)

sample_results.to_csv(
    "Fraud_Prediction_Results.csv",
    index=False
)

feature_importance.to_csv(
    "Fraud_Feature_Importance.csv"
)


# 22. FINAL OUTPUT

print("\n" + "=" * 70)

print("       CREDIT CARD FRAUD DETECTION COMPLETED")

print("=" * 70)

print("\nGENERATED FILES:")

print("1. Fraud_Model_Performance.csv")

print("2. Fraud_Prediction_Results.csv")

print("3. Fraud_Feature_Importance.csv")

print("\nALL ANALYSIS AND VISUALIZATIONS COMPLETED!")

print("=" * 70)
