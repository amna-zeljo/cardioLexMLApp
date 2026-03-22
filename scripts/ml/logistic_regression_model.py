"""
CardioLex - Logistic Regression Classifier
============================================
Interpretable baseline model for cardiovascular predictions.
L2 regularization with concept embeddings.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix
)
import joblib
from typing import Dict, Optional

from concept_embeddings import ConceptEmbedder, generate_synthetic_data


class CardioLogisticRegression:
    """
    Logistic Regression classifier for cardiovascular disease prediction.
    Interpretable baseline with L2 regularization and concept embeddings.
    """
    
    def __init__(
        self,
        C: float = 1.0,
        penalty: str = "l2",
        solver: str = "lbfgs",
        max_iter: int = 1000,
        random_state: int = 42
    ):
        self.model = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1
        )
        self.scaler = StandardScaler()
        self.embedder: Optional[ConceptEmbedder] = None
        self.use_embeddings = True
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_embeddings: bool = True,
        embedding_dim: int = 128
    ) -> "CardioLogisticRegression":
        """
        Train the Logistic Regression model.
        
        Args:
            X: Raw feature matrix
            y: Labels
            use_embeddings: Whether to use concept embeddings
            embedding_dim: Dimension of embeddings
        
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
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_transformed)
        
        print("Training Logistic Regression classifier...")
        self.model.fit(X_scaled, y)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        X_scaled = self.scaler.transform(X_transformed)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        X_scaled = self.scaler.transform(X_transformed)
        return self.model.predict_proba(X_scaled)
    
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
    
    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        cv: int = 5
    ) -> Dict[str, float]:
        """Perform cross-validation."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        X_scaled = self.scaler.transform(X_transformed)
        scores = cross_val_score(self.model, X_scaled, y, cv=cv, scoring="accuracy")
        
        return {
            "cv_mean": scores.mean(),
            "cv_std": scores.std()
        }
    
    def get_coefficients(self) -> np.ndarray:
        """Get model coefficients for interpretability."""
        return self.model.coef_[0]
    
    def get_feature_importance(self) -> np.ndarray:
        """Get absolute feature importances."""
        return np.abs(self.model.coef_[0])
    
    def get_top_features(self, n: int = 10) -> Dict[str, float]:
        """Get top n most important embedding dimensions."""
        importances = self.get_feature_importance()
        top_indices = np.argsort(importances)[-n:][::-1]
        
        return {
            f"dim_{idx}": importances[idx]
            for idx in top_indices
        }
    
    def get_odds_ratios(self) -> np.ndarray:
        """Calculate odds ratios from coefficients."""
        return np.exp(self.model.coef_[0])
    
    def save(self, path: str):
        """Save model to disk."""
        state = {
            "model": self.model,
            "scaler": self.scaler,
            "embedder": self.embedder,
            "use_embeddings": self.use_embeddings
        }
        joblib.dump(state, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str) -> "CardioLogisticRegression":
        """Load model from disk."""
        state = joblib.load(path)
        self.model = state["model"]
        self.scaler = state["scaler"]
        self.embedder = state["embedder"]
        self.use_embeddings = state["use_embeddings"]
        return self


def train_and_evaluate():
    """Main training pipeline."""
    print("CardioLex - Logistic Regression Classifier")
    print("=" * 50)
    
    # Generate data
    X, y = generate_synthetic_data(n_samples=2000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print()
    
    # Train model
    model = CardioLogisticRegression(
        C=1.0,
        penalty="l2"
    )
    model.fit(X_train, y_train, use_embeddings=True)
    
    # Evaluate
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    
    metrics = model.evaluate(X_test, y_test)
    for metric, value in metrics.items():
        print(f"{metric.upper():15} : {value:.4f}")
    
    # Cross-validation
    cv_results = model.cross_validate(X_train, y_train)
    print(f"\nCross-validation: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std']:.4f})")
    
    # Top features
    print("\nTop Embedding Dimensions by Importance:")
    top_features = model.get_top_features(5)
    for dim, importance in top_features.items():
        print(f"  {dim}: {importance:.4f}")
    
    # Confusion matrix
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"  TN: {cm[0,0]:4d}  FP: {cm[0,1]:4d}")
    print(f"  FN: {cm[1,0]:4d}  TP: {cm[1,1]:4d}")
    
    # Save model
    model.save("cardio_logistic_regression.joblib")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = train_and_evaluate()
