"""
LSTM Fare Price Forecaster — Phase 3
======================================
LSTM = Long Short-Term Memory network.

What it does differently from XGBoost:
- XGBoost looks at ONE data point and predicts
- LSTM looks at a SEQUENCE of past prices and
  learns the TREND — is the price going up or down?

Think of it like this:
- XGBoost: "This route in July = expensive"
- LSTM: "Prices for this route went up 3 days in
          a row, so tomorrow will likely be higher"

We use PyTorch to build and train the LSTM.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from database.operations import get_connection
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────
LSTM_MODEL_PATH  = "tools/lstm_model.pt"
SCALER_PATH      = "tools/lstm_scaler.joblib"
PLOT_PATH        = "tools/lstm_training_plot.png"

# ── Hyperparameters ────────────────────────────────────────────
SEQUENCE_LENGTH = 14    # Look at 14 days of history
HIDDEN_SIZE     = 64    # Neurons in LSTM layer
NUM_LAYERS      = 2     # Stack 2 LSTM layers
EPOCHS          = 50    # Training iterations
BATCH_SIZE      = 32    # Samples per training step
LEARNING_RATE   = 0.001


# ── Dataset class ──────────────────────────────────────────────
class FareDataset(Dataset):
    """
    Converts price time series into (sequence, target) pairs.
    
    Example with SEQUENCE_LENGTH=3:
    prices = [100, 105, 98, 110, 108]
    
    Creates:
    ([100, 105, 98],  target=110)  ← predict day 4 from days 1-3
    ([105, 98, 110],  target=108)  ← predict day 5 from days 2-4
    """
    def __init__(self, sequences, targets):
        self.sequences = torch.FloatTensor(sequences)
        self.targets   = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


# ── LSTM Model ─────────────────────────────────────────────────
class FareLSTM(nn.Module):
    """
    Our neural network architecture:
    
    Input (14 days of prices)
        ↓
    LSTM Layer 1 (64 neurons) ← learns short patterns
        ↓
    LSTM Layer 2 (64 neurons) ← learns longer patterns
        ↓
    Dropout (20%) ← prevents overfitting
        ↓
    Fully Connected Layer ← outputs final prediction
        ↓
    Output (next day price)
    """
    def __init__(self):
        super(FareLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=1,           # one price value per timestep
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            batch_first=True,       # input shape: (batch, seq, features)
            dropout=0.2
        )
        
        self.dropout = nn.Dropout(0.2)
        
        # Final layer: hidden size → 1 output
        self.fc = nn.Linear(HIDDEN_SIZE, 1)
    
    def forward(self, x):
        # x shape: (batch_size, sequence_length, 1)
        lstm_out, _ = self.lstm(x)
        
        # Take only the last timestep's output
        last_output = lstm_out[:, -1, :]
        
        out = self.dropout(last_output)
        out = self.fc(out)
        return out


def load_route_prices(origin: str, destination: str) -> np.ndarray:
    """Load price time series for one route from database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT price_estimate, search_date
        FROM fare_history
        WHERE origin = %s AND destination = %s
        AND price_estimate > 0
        ORDER BY search_date ASC
    """, (origin, destination))
    
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    
    if not rows:
        return np.array([])
    
    prices = np.array([float(row[0]) for row in rows])
    return prices


def create_sequences(prices: np.ndarray) -> tuple:
    """
    Converts a flat array of prices into
    (sequences, targets) pairs for training.
    """
    sequences, targets = [], []
    
    for i in range(len(prices) - SEQUENCE_LENGTH):
        seq    = prices[i : i + SEQUENCE_LENGTH]
        target = prices[i + SEQUENCE_LENGTH]
        sequences.append(seq)
        targets.append(target)
    
    return np.array(sequences), np.array(targets)


def train_route_model(origin: str, destination: str) -> dict:
    """Train LSTM for one specific route."""
    print(f"\n  Training: {origin} → {destination}")
    
    # Load prices
    prices = load_route_prices(origin, destination)
    
    if len(prices) < SEQUENCE_LENGTH + 10:
        print(f"    Not enough data ({len(prices)} points), skipping")
        return None
    
    print(f"    Data points: {len(prices)}")
    
    # Normalise prices to 0-1 range
    # LSTM trains better on small numbers
    scaler = MinMaxScaler()
    prices_scaled = scaler.fit_transform(
        prices.reshape(-1, 1)
    ).flatten()
    
    # Create sequences
    sequences, targets = create_sequences(prices_scaled)
    sequences = sequences.reshape(sequences.shape[0], sequences.shape[1], 1)
    
    # Split 80/20
    split     = int(len(sequences) * 0.8)
    X_train   = sequences[:split]
    y_train   = targets[:split]
    X_test    = sequences[split:]
    y_test    = targets[split:]
    
    # DataLoaders
    train_ds     = FareDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    
    # Model, loss, optimiser
    model     = FareLSTM()
    criterion = nn.MSELoss()   # Mean Squared Error for regression
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    train_losses = []
    
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for batch_seq, batch_target in train_loader:
            optimiser.zero_grad()
            
            output = model(batch_seq).squeeze()
            loss   = criterion(output, batch_target)
            
            loss.backward()
            optimiser.step()
            
            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch+1}/{EPOCHS} — Loss: {avg_loss:.6f}")
    
    # Evaluate on test set
    model.eval()
    with torch.no_grad():
        test_seq    = torch.FloatTensor(X_test)
        predictions = model(test_seq).squeeze().numpy()
        
        # Convert back to actual prices
        pred_prices = scaler.inverse_transform(
            predictions.reshape(-1, 1)
        ).flatten()
        true_prices = scaler.inverse_transform(
            y_test.reshape(-1, 1)
        ).flatten()
        
        # Mean Absolute Error
        mae = np.mean(np.abs(pred_prices - true_prices))
        print(f"    MAE: ₹{mae:,.0f} (avg prediction error)")
    
    return {
        "model":        model,
        "scaler":       scaler,
        "train_losses": train_losses,
        "mae":          mae,
        "route":        f"{origin}_{destination}"
    }


def save_plot(all_losses: dict):
    """Save training loss curves for all routes."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    for route, losses in all_losses.items():
        ax.plot(losses, label=route, linewidth=1.5)
    
    ax.set_title("LSTM Training Loss by Route", fontsize=14)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=100)
    plt.close()
    print(f"\nTraining plot saved: {PLOT_PATH}")


def main():
    print("=" * 50)
    print("LSTM Fare Forecaster — Training")
    print("=" * 50)
    
    routes = [
        ("BOM", "NRT"),
        ("DEL", "NRT"),
        ("BOM", "CDG"),
        ("BOM", "DXB"),
        ("BOM", "DPS"),
        ("BOM", "BKK"),
    ]
    
    trained_models = {}
    trained_scalers = {}
    all_losses = {}
    
    for origin, dest in routes:
        result = train_route_model(origin, dest)
        
        if result:
            key = f"{origin}_{dest}"
            trained_models[key]  = result["model"].state_dict()
            trained_scalers[key] = result["scaler"]
            all_losses[key]      = result["train_losses"]
    
    if not trained_models:
        print("\nNo models trained. Run simulate_fare_data.py first.")
        return
    
    # Save everything
    print(f"\nSaving {len(trained_models)} route models...")
    torch.save(trained_models,  LSTM_MODEL_PATH)
    joblib.dump(trained_scalers, SCALER_PATH)
    
    # Save training plot
    save_plot(all_losses)
    
    print(f"\nModels saved to: {LSTM_MODEL_PATH}")
    print(f"Scalers saved to: {SCALER_PATH}")
    print(f"\nTrained routes: {list(trained_models.keys())}")
    print("\nDone! LSTM is ready to forecast fare trends.")


if __name__ == "__main__":
    main()