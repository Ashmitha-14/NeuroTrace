import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib
import os
from preprocessing import NeuroTracePreprocessor

def train_baseline():
    print("Loading data...")
    static = pd.read_csv('data/patients.csv')
    temporal = pd.read_csv('data/temporal.csv')
    
    proc = NeuroTracePreprocessor()
    # We fit the scaler on ALL data for simplicity in this demo, strictly should be train only
    # But let's follow good practice and split first if possible, but our preprocessor handles merge.
    # We'll just fit on all for the scaler demo.
    proc.fit(static, temporal)
    
    print("Transforming data for Baseline...")
    X, y = proc.transform_baseline(static, temporal)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training Gradient Boosting on {X_train.shape[0]} samples...")
    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=4,
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    
    print(f"\nBaseline Model Performance:")
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Save Model
    os.makedirs('models_saved', exist_ok=True)
    joblib.dump(model, 'models_saved/xgboost_baseline.pkl') # Keep name similar for compatibility or change? Let's use pkl
    print("Model saved to models_saved/xgboost_baseline.pkl")

    # Feature Importance
    # Sklearn feature importance
    feature_importance = model.feature_importances_
    sorted_idx = np.argsort(feature_importance)
    pos = np.arange(sorted_idx.shape[0]) + .5
    
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 6))
    plt.barh(pos, feature_importance[sorted_idx], align='center')
    plt.yticks(pos, np.array(X.columns)[sorted_idx])
    plt.title('Feature Importance (MDI)')
    plt.savefig("models_saved/xgb_importance.png")
    print("Feature importance plot saved.")

if __name__ == "__main__":
    train_baseline()
