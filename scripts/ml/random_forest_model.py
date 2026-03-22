"""
CardioLex - Random Forest Classifier
=====================================
Ensemble learning with decision trees for cardiovascular predictions.
Uses concept embeddings as input features.
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report, confusion_matrix
)
import joblib
from typing import Dict, Tuple, Optional

from concept_embeddings import ConceptEmbedder, generate_synthetic_data


class CardioRandomForest:
    """
    Random Forest classifier for cardiovascular disease prediction.
    Works with concept embeddings for enhanced feature representation.
    """
    
    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: Optional[int] = 15,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_state: int = 42
    ):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced"
        )
        self.embedder: Optional[ConceptEmbedder] = None
        self.use_embeddings = True
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray,
        use_embeddings: bool = True,
        embedding_dim: int = 128
    ) -> "CardioRandomForest":
        """
        Train the Random Forest model.
        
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
        
        print("Training Random Forest classifier...")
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
        """
        Evaluate model performance.
        
        Returns:
            Dictionary with accuracy, precision, recall, f1
        """
        y_pred = self.predict(X)
        
        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted"),
            "recall": recall_score(y, y_pred, average="weighted"),
            "f1_score": f1_score(y, y_pred, average="weighted")
        }
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importances from the forest."""
        return self.model.feature_importances_
    
    def cross_validate(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        cv: int = 5
    ) -> Dict[str, float]:
        """
        Perform cross-validation.
        
        Returns:
            Mean and std of CV scores
        """
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        scores = cross_val_score(self.model, X_transformed, y, cv=cv, scoring="accuracy")
        
        return {
            "cv_mean": scores.mean(),
            "cv_std": scores.std()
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
    
    def load(self, path: str) -> "CardioRandomForest":
        """Load model from disk."""
        state = joblib.load(path)
        self.model = state["model"]
        self.embedder = state["embedder"]
        self.use_embeddings = state["use_embeddings"]
        return self


def train_and_evaluate():
    """Main training pipeline."""
    print("CardioLex - Random Forest Classifier")
    print("=" * 45)
    
    # Generate data
    X, y = generate_synthetic_data(n_samples=2000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Class distribution: {np.bincount(y)}")
    print()
    
    # Train model
    model = CardioRandomForest(
        n_estimators=200,
        max_depth=15
    )
    model.fit(X_train, y_train, use_embeddings=True)
    
    # Evaluate
    print("\n" + "=" * 45)
    print("EVALUATION RESULTS")
    print("=" * 45)
    
    metrics = model.evaluate(X_test, y_test)
    for metric, value in metrics.items():
        print(f"{metric.capitalize():15} : {value:.4f}")
    
    # Cross-validation
    cv_results = model.cross_validate(X_train, y_train)
    print(f"\nCross-validation: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std']:.4f})")
    
    # Feature importance
    print("\nTop Feature Importances (in embedding space):")
    importances = model.get_feature_importance()
    top_indices = np.argsort(importances)[-5:][::-1]
    for idx in top_indices:
        print(f"  Embedding dim {idx}: {importances[idx]:.4f}")
    
    # Save model
    model.save("cardio_random_forest.joblib")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = train_and_evaluate()
