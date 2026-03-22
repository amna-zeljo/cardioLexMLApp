"""
CardioLex - Support Vector Machine Classifier
===============================================
Kernel-based classification for cardiovascular predictions.
Uses RBF kernel with concept embeddings.
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, classification_report
)
from sklearn.calibration import CalibratedClassifierCV
import joblib
from typing import Dict, Optional

from concept_embeddings import ConceptEmbedder, generate_synthetic_data


class CardioSVM:
    """
    Support Vector Machine classifier for cardiovascular disease prediction.
    Uses RBF kernel with concept embedding features.
    """
    
    def __init__(
        self,
        kernel: str = "rbf",
        C: float = 1.0,
        gamma: str = "scale",
        random_state: int = 42
    ):
        # Use calibrated classifier for probability estimates
        base_svm = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            random_state=random_state,
            class_weight="balanced"
        )
        self.model = CalibratedClassifierCV(base_svm, cv=5)
        self.scaler = StandardScaler()
        self.embedder: Optional[ConceptEmbedder] = None
        self.use_embeddings = True
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_embeddings: bool = True,
        embedding_dim: int = 128
    ) -> "CardioSVM":
        """
        Train the SVM model.
        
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
        
        # Scale features for SVM
        X_scaled = self.scaler.fit_transform(X_transformed)
        
        print("Training SVM classifier...")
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
        
        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted"),
            "recall": recall_score(y, y_pred, average="weighted"),
            "f1_score": f1_score(y, y_pred, average="weighted")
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
        
        # Use base SVM for CV (calibrated doesn't support nested CV well)
        base_svm = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced")
        scores = cross_val_score(base_svm, X_scaled, y, cv=cv, scoring="accuracy")
        
        return {
            "cv_mean": scores.mean(),
            "cv_std": scores.std()
        }
    
    def get_support_vectors_info(self) -> Dict[str, int]:
        """Get information about support vectors."""
        # Access base estimator from calibrated classifier
        base_estimator = self.model.calibrated_classifiers_[0].estimator
        return {
            "n_support_vectors": sum(base_estimator.n_support_),
            "n_support_per_class": base_estimator.n_support_.tolist()
        }
    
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
    
    def load(self, path: str) -> "CardioSVM":
        """Load model from disk."""
        state = joblib.load(path)
        self.model = state["model"]
        self.scaler = state["scaler"]
        self.embedder = state["embedder"]
        self.use_embeddings = state["use_embeddings"]
        return self


def train_and_evaluate():
    """Main training pipeline."""
    print("CardioLex - SVM Classifier")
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
    model = CardioSVM(
        kernel="rbf",
        C=1.0,
        gamma="scale"
    )
    model.fit(X_train, y_train, use_embeddings=True)
    
    # Evaluate
    print("\n" + "=" * 45)
    print("EVALUATION RESULTS")
    print("=" * 45)
    
    metrics = model.evaluate(X_test, y_test)
    for metric, value in metrics.items():
        print(f"{metric.upper():15} : {value:.4f}")
    
    # Cross-validation
    cv_results = model.cross_validate(X_train, y_train)
    print(f"\nCross-validation: {cv_results['cv_mean']:.4f} (+/- {cv_results['cv_std']:.4f})")
    
    # Support vector info
    sv_info = model.get_support_vectors_info()
    print(f"\nSupport Vectors: {sv_info['n_support_vectors']}")
    print(f"Per class: {sv_info['n_support_per_class']}")
    
    # Save model
    model.save("cardio_svm.joblib")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = train_and_evaluate()
