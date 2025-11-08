"""
Train XGBoost Attack Model
Trains a binary classifier to predict membership based on logit outputs
"""
import os
import pickle
import json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'checkpoints')


def train_attack_model(test_size=0.2, n_estimators=100, max_depth=6, learning_rate=0.1):
    """Train XGBoost attack model"""
    print("=" * 60)
    print("Training XGBoost Attack Model")
    print("=" * 60)
    
    # Load attack dataset
    print("\nLoading attack dataset...")
    with open(os.path.join(DATA_DIR, 'attack_dataset.pkl'), 'rb') as f:
        attack_data = pickle.load(f)
    
    X = attack_data['features']
    y = attack_data['membership_labels']
    
    print(f"Dataset size: {X.shape[0]:,} samples")
    print(f"Features: {X.shape[1]} (logits)")
    print(f"Positive class (members): {np.sum(y == 1):,} ({np.mean(y == 1) * 100:.1f}%)")
    print(f"Negative class (non-members): {np.sum(y == 0):,} ({np.mean(y == 0) * 100:.1f}%)")
    
    # Split into train and test
    print(f"\nSplitting dataset (test_size={test_size})...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"Training samples: {X_train.shape[0]:,}")
    print(f"Test samples: {X_test.shape[0]:,}")
    
    # Train XGBoost model
    print("\n" + "=" * 60)
    print("Training XGBoost classifier...")
    print("=" * 60)
    print(f"Parameters:")
    print(f"  n_estimators: {n_estimators}")
    print(f"  max_depth: {max_depth}")
    print(f"  learning_rate: {learning_rate}")
    
    model = xgb.XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        objective='binary:logistic',
        random_state=42,
        eval_metric='logloss',
        use_label_encoder=False
    )
    
    # Fit model
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=True
    )
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluation on Test Set")
    print("=" * 60)
    
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"AUC:       {auc:.4f}")
    
    # Feature importance
    print("\n" + "=" * 60)
    print("Feature Importance (Logit Dimensions)")
    print("=" * 60)
    
    importances = model.feature_importances_
    for i, imp in enumerate(importances):
        print(f"Logit {i}: {imp:.4f}")
    
    # Save model
    print("\n" + "=" * 60)
    print("Saving model...")
    print("=" * 60)
    
    model_path = os.path.join(CHECKPOINT_DIR, 'attack_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Saved XGBoost model to: {model_path}")
    
    # Save metrics
    metrics = {
        'test_accuracy': float(accuracy),
        'test_precision': float(precision),
        'test_recall': float(recall),
        'test_f1': float(f1),
        'test_auc': float(auc),
        'training_samples': int(X_train.shape[0]),
        'test_samples': int(X_test.shape[0]),
        'feature_importances': importances.tolist(),
        'hyperparameters': {
            'n_estimators': n_estimators,
            'max_depth': max_depth,
            'learning_rate': learning_rate
        }
    }
    
    metrics_path = os.path.join(CHECKPOINT_DIR, 'attack_model_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to: {metrics_path}")
    
    print("\n" + "=" * 60)
    print("Attack model training completed successfully!")
    print("=" * 60)
    
    return model, metrics


if __name__ == '__main__':
    train_attack_model()
