"""
CardioLex - Neural Network Classifier
=======================================
Deep learning model with concept embedding integration.
Multi-layer perceptron for cardiovascular predictions.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
import joblib
from typing import Dict, Optional, List

from concept_embeddings import ConceptEmbedder, generate_synthetic_data


class CardioNet(nn.Module):
    """
    Deep neural network for cardiovascular disease classification.
    """
    
    def __init__(
        self,
        input_dim: int = 128,
        hidden_dims: List[int] = [256, 128, 64],
        dropout: float = 0.3,
        num_classes: int = 2
    ):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class CardioNeuralNetwork:
    """
    Neural network classifier for cardiovascular disease prediction.
    Integrates with concept embeddings for enhanced representations.
    """
    
    def __init__(
        self,
        hidden_dims: List[int] = [256, 128, 64],
        dropout: float = 0.3,
        learning_rate: float = 0.001,
        random_state: int = 42
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.random_state = random_state
        
        self.model: Optional[CardioNet] = None
        self.embedder: Optional[ConceptEmbedder] = None
        self.use_embeddings = True
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "val_acc": []}
        
        torch.manual_seed(random_state)
        np.random.seed(random_state)
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        use_embeddings: bool = True,
        embedding_dim: int = 128,
        epochs: int = 100,
        batch_size: int = 32,
        validation_split: float = 0.1
    ) -> "CardioNeuralNetwork":
        """
        Train the neural network model.
        
        Args:
            X: Raw feature matrix
            y: Labels
            use_embeddings: Whether to use concept embeddings
            embedding_dim: Dimension of embeddings
            epochs: Training epochs
            batch_size: Batch size
            validation_split: Validation set ratio
        
        Returns:
            self
        """
        self.use_embeddings = use_embeddings
        
        if use_embeddings:
            print("Training concept embedder...")
            self.embedder = ConceptEmbedder(embedding_dim=embedding_dim)
            X_transformed = self.embedder.fit_transform(X, y, epochs=50)
            input_dim = embedding_dim
        else:
            X_transformed = X
            input_dim = X.shape[1]
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X_transformed, y,
            test_size=validation_split,
            random_state=self.random_state,
            stratify=y
        )
        
        # Create data loaders
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        val_dataset = TensorDataset(
            torch.FloatTensor(X_val),
            torch.LongTensor(y_val)
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        
        # Initialize model
        self.model = CardioNet(
            input_dim=input_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout
        ).to(self.device)
        
        # Training setup
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=10, factor=0.5
        )
        criterion = nn.CrossEntropyLoss()
        
        print("Training Neural Network classifier...")
        best_val_loss = float("inf")
        best_model_state = None
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_preds = []
            val_labels = []
            
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x = batch_x.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    val_loss += loss.item()
                    
                    preds = outputs.argmax(dim=1)
                    val_preds.extend(preds.cpu().numpy())
                    val_labels.extend(batch_y.cpu().numpy())
            
            val_loss /= len(val_loader)
            val_acc = accuracy_score(val_labels, val_preds)
            
            # Learning rate scheduling
            scheduler.step(val_loss)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = self.model.state_dict().copy()
            
            # Record history
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            
            if (epoch + 1) % 20 == 0:
                print(f"Epoch {epoch + 1}/{epochs} - "
                      f"Train Loss: {train_loss:.4f} - "
                      f"Val Loss: {val_loss:.4f} - "
                      f"Val Acc: {val_acc:.4f}")
        
        # Load best model
        if best_model_state:
            self.model.load_state_dict(best_model_state)
        
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X_transformed).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            predictions = outputs.argmax(dim=1)
        
        return predictions.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Get prediction probabilities."""
        if self.use_embeddings and self.embedder:
            X_transformed = self.embedder.transform(X)
        else:
            X_transformed = X
        
        self.model.eval()
        X_tensor = torch.FloatTensor(X_transformed).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probas = torch.softmax(outputs, dim=1)
        
        return probas.cpu().numpy()
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        y_pred = self.predict(X)
        
        return {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted"),
            "recall": recall_score(y, y_pred, average="weighted"),
            "f1_score": f1_score(y, y_pred, average="weighted")
        }
    
    def save(self, path: str):
        """Save model to disk."""
        state = {
            "model_state": self.model.state_dict() if self.model else None,
            "hidden_dims": self.hidden_dims,
            "dropout": self.dropout,
            "embedder": self.embedder,
            "use_embeddings": self.use_embeddings,
            "history": self.history
        }
        joblib.dump(state, path)
        print(f"Model saved to {path}")
    
    def load(self, path: str) -> "CardioNeuralNetwork":
        """Load model from disk."""
        state = joblib.load(path)
        self.hidden_dims = state["hidden_dims"]
        self.dropout = state["dropout"]
        self.embedder = state["embedder"]
        self.use_embeddings = state["use_embeddings"]
        self.history = state["history"]
        
        if state["model_state"]:
            input_dim = 128 if self.use_embeddings else 13
            self.model = CardioNet(
                input_dim=input_dim,
                hidden_dims=self.hidden_dims,
                dropout=self.dropout
            ).to(self.device)
            self.model.load_state_dict(state["model_state"])
        
        return self


def train_and_evaluate():
    """Main training pipeline."""
    print("CardioLex - Neural Network Classifier")
    print("=" * 45)
    
    # Generate data
    X, y = generate_synthetic_data(n_samples=2000)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print()
    
    # Train model
    model = CardioNeuralNetwork(
        hidden_dims=[256, 128, 64],
        dropout=0.3,
        learning_rate=0.001
    )
    model.fit(
        X_train, y_train,
        use_embeddings=True,
        epochs=100,
        batch_size=32
    )
    
    # Evaluate
    print("\n" + "=" * 45)
    print("EVALUATION RESULTS")
    print("=" * 45)
    
    metrics = model.evaluate(X_test, y_test)
    for metric, value in metrics.items():
        print(f"{metric.upper():15} : {value:.4f}")
    
    # Save model
    model.save("cardio_neural_network.joblib")
    
    return model, metrics


if __name__ == "__main__":
    model, metrics = train_and_evaluate()
