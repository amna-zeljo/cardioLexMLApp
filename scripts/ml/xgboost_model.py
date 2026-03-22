"""
CardioLex - XGBoost Classifier
===============================
Gradient boosting with regularization for cardiovascular predictions.
Uses concept embeddings for enhanced feature representation.
"""

import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
import joblib
from typing import Dict, Optional

from concept_embeddings import ConceptEmbedder, generate_synthetic_data


class CardioXGBoost:
    """
    XGBoost classifier for cardiovascular disease prediction.
    Leverages gradient boosting with concept embeddings.
    """
    
    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.05,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42
    ):
        self.model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            use_label_encoder=False,
            eval_metric="logloss",
            n_jobs=-1
        )
        self.embedder: Optional[ConceptEmbedder] = None
        self.use_embeddings = True
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_embeddings: bool = True,
        embedding_dim: int = 128,
        early_stopping: bool = True,
        validation_split: float = 0.1
    ) -> "CardioXGBoost":
        """
        Train the XGBoost model.
        
        Args:
            X: Raw feature matrix
            y: Labels
            use_embeddings: Whether to use concept embeddings
            embedding_dim: Dimension of embeddings
            early_stopping: Use early stopping
            validation_split: Validation set ratio
        
        Returns:
            self
        """
        self.use_embeddings = use_embeddings
        
        if use_embeddings:
            print("Training concept embedder...")
            self.embedder = ConceptEmbedder(embedding_dim=embedding_dim)
            X_transformed = self.embedder.fit_transform(X, y, epochs=50)
        else:
            X_transformed = X
        
        print("Training XGBoost classifier...")
        
        if early_stopping:
            X_train, X_val, y_train, y_val = train_test_split(
                X_transformed, y, 
                test_size=validation_split, 
                random_state=42,
                stratify=y
            )
            self.model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
        else:
            self.model.fit(X_transformed, y)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        return self.model.predict(X_transformed)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        return self.model.predict_proba(X_transformed)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        y_pred = self.predict(X)
        y_proba = self.predict_proba(X)[:, 1]
        
        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted"),
            "recall": recall_score(y, y_pred, average="weighted"),
            "f1_score": f1_score(y, y_pred, average="weighted"),
            "roc_auc": roc_auc_score(y, y_proba)
        }
    
    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Get feature importances."""
        return self.model.feature_importances_
    
    def hyperparameter_search(
        self,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Optional[Dict] = None
    ) -> Dict:
        """
        Perform hyperparameter search.
        
        Returns:
            Best parameters and score
        """
        if param_grid is None:
            param_grid = {
                "max_depth": [4, 6, 8],
                "learning_rate": [0.01, 0.05, 0.1],
                "n_estimators": [100, 200, 300],
                "subsample": [0.7, 0.8, 0.9]
            }
        
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        grid_search = GridSearchCV(
            self.model, param_grid,
            cv=5, scoring="f1_weighted",
            n_jobs=-1, verbose=1
        )
        grid_search.fit(X_transformed, y)
        
        return {
            "best_params": grid_search.best_params_,
            "best_score": grid_search.best_score_
        }
    
    def save(self, path: str):
        """Save model to disk."""
        state = {
            "model": self.model,
            "embedder": self.embedder,
            "use_embeddings": self.use_embeddings
        }
        joblib.dump(state, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str) -> "CardioXGBoost":
        """Load model from disk."""
        state = joblib.load(path)
        self.model = state["model"]
        self.embedder = state["embedder"]
        self.use_embeddings = state["use_embeddings"]
        return self


def train_and_evaluate():
    """Main training pipeline."""
    print("CardioLex - XGBoost Classifier")
    print("=" * 45)
    
    # Generate data
    X, y = generate_synthetic_data(n_samples=2000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    
    # Train model
    model = CardioXGBoost(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05
    )
    model.fit(X_train, y_train, use_embeddings=True, early_stopping=True)
    
    # Evaluate
    print("\n" + "=" * 45)
    print("EVALUATION RESULTS")
    print("=" * 45)
    
    metrics = model.evaluate(X_test, y_test)
    for metric, value in metrics.items():
        print(f"{metric.upper():15} : {value:.4f}")
    
    # Feature importance
    print("\nTop Feature Importances (in embedding space):")
    importances = model.get_feature_importance()
    top_indices = np.argsort(importances)[-5:][::-1]
    for idx in top_indices:
        print(f"  Embedding dim {idx}: {importances[idx]:.4f}")
    
    # Save model
    model.save("cardio_xgboost.joblib")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = train_and_evaluate()
