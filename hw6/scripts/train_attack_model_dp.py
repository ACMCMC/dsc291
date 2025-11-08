"""
Train Attack Model on DP Dataset
XGBoost binary classifier for membership inference on DP-SGD models
"""
import os
import pickle
import json
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')


def train_dp_attack_model():
    """Train XGBoost attack model on DP shadow model logits"""
    print("=" * 60)
    print("Training DP Attack Model (XGBoost)")
    print("=" * 60)
    
    # Load DP attack dataset
    print("\nLoading DP attack dataset...")
    with open(os.path.join(DATA_DIR, 'attack_dataset_dp.pkl'), 'rb') as f:
        data = pickle.load(f)
    
    X = data['features']
    y = data['membership_labels']
    
    print(f"Dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
    print(f"Members: {np.sum(y == 1):,}")
    print(f"Non-members: {np.sum(y == 0):,}")
    
    # Train/test split
    print("\nSplitting data...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training: {len(X_train):,} samples")
    print(f"Testing: {len(X_test):,} samples")
    
    # Train XGBoost
    print("\nTraining XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    model.fit(X_train, y_train, verbose=False)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test AUC: {auc:.4f}")
    
    # Feature importance
    print("\nTop 5 Most Important Features (Logit Dimensions):")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:5]
    for i, idx in enumerate(indices, 1):
        print(f"  {i}. Logit {idx}: {importances[idx]:.4f}")
    
    # Save model
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    model_path = os.path.join(CHECKPOINT_DIR, 'attack_model_dp.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\nSaved DP attack model to: {model_path}")
    
    # Save metrics
    metrics = {
        'validation_accuracy': float(accuracy),
        'validation_auc': float(auc),
        'n_estimators': 100,
        'max_depth': 6,
        'learning_rate': 0.1,
        'train_samples': len(X_train),
        'test_samples': len(X_test)
    }
    
    metrics_path = os.path.join(CHECKPOINT_DIR, 'attack_model_dp_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"Saved metrics to: {metrics_path}")
    
    print("\n" + "=" * 60)
    print("DP Attack Model Training Complete!")
    print("=" * 60)
    print("\nNext step: Run evaluate_dp_attack.py")


if __name__ == '__main__':
    train_dp_attack_model()
