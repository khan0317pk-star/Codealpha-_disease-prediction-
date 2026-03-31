# Codealpha-_disease-prediction-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

try:
    from xgboost import XGBClassifier
    xgb_available = True
except ImportError:
    xgb_available = False

bc_data = load_breast_cancer()
X_bc = pd.DataFrame(bc_data.data, columns=bc_data.feature_names)
y_bc = pd.Series(bc_data.target)

try:
    heart = pd.read_csv("heart.csv")
    diabetes = pd.read_csv("diabetes.csv")
    heart_available = True
    diabetes_available = True
except:
    print("Heart and Diabetes CSV not found. Only Breast Cancer will run.")
    heart_available = False
    diabetes_available = False

def preprocess_data(X, y):
    X = X.fillna(X.median())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_evaluate(X_train, X_test, y_train, y_test, feature_names):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "SVM": SVC(probability=True),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }
    if xgb_available:
        models["XGBoost"] = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
    
    results = []
    
    for name, model in models.items():
        print(f"\n===== {name} =====")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:,1]
        
        acc = accuracy_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_prob)
        
        print("Accuracy:", round(acc, 4))
        print("ROC-AUC:", round(roc, 4))
        print("\nClassification Report:\n", classification_report(y_test, y_pred))
        
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()
        
        if name in ["Random Forest", "XGBoost"]:
            importance = model.feature_importances_
            features = pd.DataFrame({"Feature": feature_names, "Importance": importance})
            features = features.sort_values(by="Importance", ascending=False).head(10)
            sns.barplot(x="Importance", y="Feature", data=features)
            plt.title(f"Top 10 Feature Importance ({name})")
            plt.show()
        
        results.append((name, acc, roc))
    
    results_df = pd.DataFrame(results, columns=["Model", "Accuracy", "ROC-AUC"])
    print("\n===== Model Comparison =====")
    print(results_df.sort_values(by="ROC-AUC", ascending=False))
    
    return models, results_df

print("=== Breast Cancer Dataset ===")
X_train_bc, X_test_bc, y_train_bc, y_test_bc, scaler_bc = preprocess_data(X_bc, y_bc)
models_bc, results_bc = train_evaluate(X_train_bc, X_test_bc, y_train_bc, y_test_bc, X_bc.columns)

sample_scaled = X_test_bc[0:1]
best_model = models_bc["Random Forest"]
prediction = best_model.predict(sample_scaled)
probability = best_model.predict_proba(sample_scaled)[0][1]

print("\n===== Sample Prediction =====")
print("Prediction:", "Malignant" if prediction[0]==0 else "Benign")
print("Probability:", round(probability,4))

if heart_available:
    print("\n=== Heart Disease Dataset ===")
    X_h = heart.drop("target", axis=1)
    y_h = heart["target"]
    X_train_h, X_test_h, y_train_h, y_test_h, scaler_h = preprocess_data(X_h, y_h)
    models_h, results_h = train_evaluate(X_train_h, X_test_h, y_train_h, y_test_h, X_h.columns)

if diabetes_available:
    print("\n=== Diabetes Dataset ===")
    X_d = diabetes.drop("Outcome", axis=1)
    y_d = diabetes["Outcome"]
    X_train_d, X_test_d, y_train_d, y_test_d, scaler_d = preprocess_data(X_d, y_d)
    models_d, results_d = train_evaluate(X_train_d, X_test_d, y_train_d, y_test_d, X_d.columns)

print("\n=== Project Complete ===")
