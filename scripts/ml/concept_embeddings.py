"""
CardioLex - Concept Embedding Module
=====================================
Creates semantic embeddings from cardiovascular health features.
Transforms raw patient data into learned vector representations.
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional
import joblib


class ConceptEmbeddingNetwork(nn.Module):
    """
    Neural network for learning concept embeddings from health features.
    Maps raw cardiovascular features to a dense embedding space.
    """
    
    def __init__(
        self, 
        input_dim: int = 13, 
        embedding_dim: int = 128, 
        hidden_dims: list = [256, 128]
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.embedding_dim = embedding_dim
        
        # Build encoder layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # Final embedding layer
        layers.append(nn.Linear(prev_dim, embedding_dim))
        
        self.encoder = nn.Sequential(*layers)
        
        # Projection head for contrastive learning
        self.projection = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Generate concept embeddings."""
        return self.encoder(x)
    
    def project(self, x: torch.Tensor) -> torch.Tensor:
        """Project embeddings for contrastive loss."""
        embeddings = self.forward(x)
        return self.projection(embeddings)


class ConceptEmbedder:
    """
    High-level interface for creating and using concept embeddings.
    """
    
    def __init__(self, embedding_dim: int = 128):
        self.embedding_dim = embedding_dim
        self.model: Optional[ConceptEmbeddingNetwork] = None
        self.feature_means: Optional[np.ndarray] = None
        self.feature_stds: Optional[np.ndarray] = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def fit(
        self, 
        X: np.ndarray, 
        y: np.ndarray, 
        epochs: int = 100,
        batch_size: int = 32,
        lr: float = 0.001
    ) -> "ConceptEmbedder":
        """
        Train the concept embedding model.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Labels for supervised contrastive learning
            epochs: Training epochs
            batch_size: Batch size
            lr: Learning rate
        
        Returns:
            self
        """
        # Normalize features
        self.feature_means = X.mean(axis=0)
        self.feature_stds = X.std(axis=0) + 1e-8
        X_normalized = (X - self.feature_means) / self.feature_stds
        
        # Initialize model
        input_dim = X.shape[1]
        self.model = ConceptEmbeddingNetwork(
            input_dim=input_dim,
            embedding_dim=self.embedding_dim
        ).to(self.device)
        
        # Convert to tensors
        X_tensor = torch.FloatTensor(X_normalized).to(self.device)
        y_tensor = torch.LongTensor(y).to(self.device)
        
        # Training setup
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        # Classification head for training
        classifier = nn.Linear(self.embedding_dim, 2).to(self.device)
        
        self.model.train()
        for epoch in range(epochs):
            # Mini-batch training
            permutation = torch.randperm(X_tensor.size(0))
            epoch_loss = 0.0
            
            for i in range(0, X_tensor.size(0), batch_size):
                indices = permutation[i:i + batch_size]
                batch_x = X_tensor[indices]
                batch_y = y_tensor[indices]
                
                optimizer.zero_grad()
                
                # Forward pass
                embeddings = self.model(batch_x)
                logits = classifier(embeddings)
                
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features to concept embeddings.
        
        Args:
            X: Feature matrix (n_samples, n_features)
        
        Returns:
            Embeddings matrix (n_samples, embedding_dim)
        """
        if self.model is None:
            raise ValueError("Model not trained. Call fit() first.")
        
        # Normalize
        X_normalized = (X - self.feature_means) / self.feature_stds
        X_tensor = torch.FloatTensor(X_normalized).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            embeddings = self.model(X_tensor)
        
        return embeddings.cpu().numpy()
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray, **kwargs) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(X, y, **kwargs)
        return self.transform(X)
    
    def save(self, path: str):
        """Save model to disk."""
        state = {
            "model_state": self.model.state_dict() if self.model else None,
            "embedding_dim": self.embedding_dim,
            "feature_means": self.feature_means,
            "feature_stds": self.feature_stds,
        }
        joblib.dump(state, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str) -> "ConceptEmbedder":
        """Load model from disk."""
        state = joblib.load(path)
        self.embedding_dim = state["embedding_dim"]
        self.feature_means = state["feature_means"]
        self.feature_stds = state["feature_stds"]
        
        if state["model_state"]:
            input_dim = len(self.feature_means)
            self.model = ConceptEmbeddingNetwork(
                input_dim=input_dim,
                embedding_dim=self.embedding_dim
            ).to(self.device)
            self.model.load_state_dict(state["model_state"])
        
        return self


def generate_synthetic_data(n_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic cardiovascular health data for demonstration.
    
    Features:
        - age, sex, chest_pain_type, resting_bp, cholesterol
        - fasting_blood_sugar, resting_ecg, max_heart_rate
        - exercise_angina, st_depression, st_slope, vessels, thal
    
    Returns:
        X: Feature matrix
        y: Labels (0: healthy, 1: at risk)
    """
    np.random.seed(42)
    
    # Generate features
    age = np.random.normal(55, 12, n_samples).clip(25, 85)
    sex = np.random.binomial(1, 0.68, n_samples)
    chest_pain = np.random.randint(0, 4, n_samples)
    resting_bp = np.random.normal(130, 18, n_samples).clip(90, 200)
    cholesterol = np.random.normal(240, 50, n_samples).clip(100, 400)
    fasting_bs = np.random.binomial(1, 0.15, n_samples)
    resting_ecg = np.random.randint(0, 3, n_samples)
    max_hr = np.random.normal(150, 25, n_samples).clip(70, 210)
    exercise_angina = np.random.binomial(1, 0.32, n_samples)
    st_depression = np.random.exponential(1, n_samples).clip(0, 6)
    st_slope = np.random.randint(0, 3, n_samples)
    vessels = np.random.randint(0, 4, n_samples)
    thal = np.random.randint(0, 3, n_samples)
    
    X = np.column_stack([
        age, sex, chest_pain, resting_bp, cholesterol,
        fasting_bs, resting_ecg, max_hr, exercise_angina,
        st_depression, st_slope, vessels, thal
    ])
    
    # Generate labels based on risk factors
    risk_score = (
        (age > 55) * 0.3 +
        (cholesterol > 250) * 0.25 +
        (resting_bp > 140) * 0.2 +
        (exercise_angina) * 0.15 +
        (vessels > 1) * 0.1
    )
    y = (risk_score > 0.4 + np.random.normal(0, 0.1, n_samples)).astype(int)
    
    return X, y


if __name__ == "__main__":
    print("CardioLex - Concept Embedding Module")
    print("=" * 40)
    
    # Generate sample data
    X, y = generate_synthetic_data(1000)
    print(f"Generated {len(X)} samples with {X.shape[1]} features")
    
    # Create embeddings
    embedder = ConceptEmbedder(embedding_dim=128)
    embeddings = embedder.fit_transform(X, y, epochs=50)
    
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Sample embedding: {embeddings[0][:5]}...")
    
    # Save model
    embedder.save("concept_embedder.joblib")
