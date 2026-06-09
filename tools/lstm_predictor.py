"""
LSTM Predictor — loads trained model and forecasts
the next 7 days of fare prices for a route.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
torch.set_num_threads(1)
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import torch.nn as nn
import joblib
from database.operations import get_connection
from dotenv import load_dotenv

load_dotenv()

LSTM_MODEL_PATH = "tools/lstm_model.pt"
SCALER_PATH     = "tools/lstm_scaler.joblib"
SEQUENCE_LENGTH = 14
HIDDEN_SIZE     = 64
NUM_LAYERS      = 2


class FareLSTM(nn.Module):
    """Same architecture as training — must match exactly."""
    def __init__(self):
        super(FareLSTM, self).__init__()
        self.lstm    = nn.LSTM(1, HIDDEN_SIZE, NUM_LAYERS,
                               batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(0.2)
        self.fc      = nn.Linear(HIDDEN_SIZE, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)
        out    = self.dropout(out[:, -1, :])
        return self.fc(out)


def lstm_available(origin: str, destination: str) -> bool:
    """Check if a trained model exists for this route."""
    if not (os.path.exists(LSTM_MODEL_PATH) and
            os.path.exists(SCALER_PATH)):
        return False
    scalers = joblib.load(SCALER_PATH)
    return f"{origin}_{destination}" in scalers


def forecast_fare(
    origin: str,
    destination: str,
    days_ahead: int = 7
) -> dict:
    """
    Forecasts the next `days_ahead` prices for a route.
    Returns trend direction and forecast prices.
    """
    route_key = f"{origin}_{destination}"
    
    if not lstm_available(origin, destination):
        return {"available": False}
    
    try:
        # Load model and scaler
        all_states = torch.load(LSTM_MODEL_PATH, weights_only=True)
        scalers    = joblib.load(SCALER_PATH)
        
        model = FareLSTM()
        model.load_state_dict(all_states[route_key])
        model.eval()
        
        scaler = scalers[route_key]
        
        # Load last 14 days of real prices as seed sequence
        conn   = get_connection()
        cursor = conn.cursor()
        cursor.execute("""
            SELECT price_estimate FROM fare_history
            WHERE origin=%s AND destination=%s
            AND price_estimate > 0
            ORDER BY search_date DESC
            LIMIT %s
        """, (origin, destination, SEQUENCE_LENGTH))
        rows = cursor.fetchall()
        cursor.close()
        conn.close()
        
        if len(rows) < SEQUENCE_LENGTH:
            return {"available": False, "reason": "Not enough history"}
        
        # Reverse so oldest first
        prices = np.array([float(r[0]) for r in reversed(rows)])
        
        # Scale
        prices_scaled = scaler.transform(
            prices.reshape(-1, 1)
        ).flatten()
        
        # Forecast next N days autoregressively
        # (feed each prediction back as next input)
        sequence     = list(prices_scaled)
        forecast_raw = []
        
        with torch.no_grad():
            for _ in range(days_ahead):
                seq_tensor = torch.FloatTensor(
                    sequence[-SEQUENCE_LENGTH:]
                ).reshape(1, SEQUENCE_LENGTH, 1)
                
                pred = model(seq_tensor).item()
                forecast_raw.append(pred)
                sequence.append(pred)
        
        # Unscale back to real prices
        forecast_prices = scaler.inverse_transform(
            np.array(forecast_raw).reshape(-1, 1)
        ).flatten()
        
        current_price = prices[-1]
        future_price  = forecast_prices[-1]
        change_pct    = ((future_price - current_price) / current_price) * 100
        
        # Determine trend
        if change_pct > 5:
            trend   = "rising"
            emoji   = "📈"
            color   = "#ef4444"
            advice  = f"Prices forecast to rise {change_pct:.1f}% — book soon!"
        elif change_pct < -5:
            trend   = "falling"
            emoji   = "📉"
            color   = "#10b981"
            advice  = f"Prices forecast to drop {abs(change_pct):.1f}% — wait a few days."
        else:
            trend   = "stable"
            emoji   = "➡️"
            color   = "#f59e0b"
            advice  = "Prices forecast to stay stable — book when ready."
        
        return {
            "available":      True,
            "trend":          trend,
            "emoji":          emoji,
            "color":          color,
            "advice":         advice,
            "current_price":  int(current_price),
            "forecast_7day":  int(future_price),
            "change_pct":     round(change_pct, 1),
            "forecast_prices": [int(p) for p in forecast_prices],
        }
    
    except Exception as e:
        return {"available": False, "reason": str(e)}