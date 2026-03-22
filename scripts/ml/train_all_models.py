"""
CardioLex - Train All Models
=============================
Master script to train and evaluate all five ML algorithms.
Generates comparison metrics and saves all models.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import json
import os
from datetime import datetime

from concept_embeddings import generate_synthetic_data
from random_forest_model import CardioRandomForest
from xgboost_model import CardioXGBoost
from neural_network_model import CardioNeuralNetwork
from svm_model import CardioSVM
from logistic_regression_model import CardioLogisticRegression


def train_all_models(output_dir: str = "models"):
    """
    Train all five ML models and generate comparison report.
    
    Args:
        output_dir: Directory to save trained models
    """
    print("=" * 60)
    print("CardioLex - Training All ML Models")
    print("=" * 60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate dataset
    print("Generating cardiovascular dataset...")
    X, y = generate_synthetic_data(n_samples=3000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Positive class ratio: {y.mean():.2%}")
    print()
    
    # Define models
    models = {
        "Random Forest": CardioRandomForest(n_estimators=200, max_depth=15),
        "XGBoost": CardioXGBoost(n_estimators=300, max_depth=6, learning_rate=0.05),
        "Neural Network": CardioNeuralNetwork(hidden_dims=[256, 128, 64], dropout=0.3),
        "SVM": CardioSVM(kernel="rbf", C=1.0),
        "Logistic Regression": CardioLogisticRegression(C=1.0, penalty="l2")
    }
    
    results = {}
    
    for name, model in models.items():
        print("-" * 60)
        print(f"Training: {name}")
        print("-" * 60)
        
        try:
            # Train model
            if name == "Neural Network":
                model.fit(X_train, y_train, use_embeddings=True, epochs=100)
            elif name == "XGBoost":
                model.fit(X_train, y_train, use_embeddings=True, early_stopping=True)
            else:
                model.fit(X_train, y_train, use_embeddings=True)
            
            # Evaluate
            metrics = model.evaluate(X_test, y_test)
            results[name] = metrics
            
            # Print metrics
            print(f"\nResults for {name}:")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
            
            # Save model
            safe_name = name.lower().replace(" ", "_")
            model_path = os.path.join(output_dir, f"{safe_name}.joblib")
            model.save(model_path)
            
        except Exception as e:
            print(f"Error training {name}: {e}")
            results[name] = {"error": str(e)}
        
        print()
    
    # Generate comparison report
    print("=" * 60)
    print("MODEL COMPARISON REPORT")
    print("=" * 60)
    
    # Create comparison DataFrame
    comparison_data = []
    for name, metrics in results.items():
        if "error" not in metrics:
            comparison_data.append({
                "Model": name,
                "Accuracy": metrics.get("accuracy", 0),
                "Precision": metrics.get("precision", 0),
                "Recall": metrics.get("recall", 0),
                "F1 Score": metrics.get("f1_score", 0),
                "ROC AUC": metrics.get("roc_auc", "-")
            })
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values("Accuracy", ascending=False).reset_index(drop=True)
    
    print("\nRanked by Accuracy:")
    print(df.to_string(index=False))
    
    # Find best model
    best_model = df.iloc[0]["Model"]
    best_accuracy = df.iloc[0]["Accuracy"]
    print(f"\nBest Model: {best_model} (Accuracy: {best_accuracy:.4f})")
    
    # Save results
    results_path = os.path.join(output_dir, "model_comparison.json")
    with open(results_path, "w") as f:
        json.dump({
            "timestamp": datetime.now().isoformat(),
            "dataset_size": len(X),
            "train_size": len(X_train),
            "test_size": len(X_test),
            "results": {k: {kk: float(vv) if isinstance(vv, (int, float, np.floating)) else vv 
                          for kk, vv in v.items()} 
                       for k, v in results.items()}
        }, f, indent=2)
    
    print(f"\nResults saved to: {results_path}")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return results, df


if __name__ == "__main__":
    results, comparison_df = train_all_models()
