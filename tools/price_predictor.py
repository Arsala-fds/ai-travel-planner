"""
Price Predictor — loads saved model and makes predictions.
This is what runs in real time when a user searches for a trip.
"""

import joblib
import numpy as np
import os
from datetime import datetime

MODEL_PATH   = "tools/price_model.joblib"
ENCODER_PATH = "tools/label_encoders.joblib"


def model_exists() -> bool:
    """Check if a trained model exists on disk."""
    return (os.path.exists(MODEL_PATH) and 
            os.path.exists(ENCODER_PATH))


def predict_price(
    origin: str,
    destination: str,
    currency: str = "INR",
    trip_type: str = "leisure"
) -> dict:
    """
    Predicts whether a fare is likely to be expensive or normal.
    Returns a dict with prediction and confidence score.
    """
    if not model_exists():
        return {
            "available": False,
            "message": "Model not trained yet"
        }
    
    try:
        # Load model and encoders
        model    = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODER_PATH)
        
        now = datetime.now()
        
        # Encode inputs — same way we did during training
        def safe_encode(encoder, value):
            """Handle unseen labels gracefully."""
            if value in encoder.classes_:
                return encoder.transform([value])[0]
            return 0  # unknown category
        
        features = np.array([[
            safe_encode(encoders["origin"],      origin),
            safe_encode(encoders["destination"], destination),
            safe_encode(encoders["currency"],    currency),
            safe_encode(encoders["trip_type"],   trip_type),
            now.month,
            now.weekday(),
        ]])
        
        # Get prediction and probability
        prediction   = model.predict(features)[0]
        # probability gives us confidence: [prob_normal, prob_expensive]
        probability  = model.predict_proba(features)[0]
        confidence   = round(max(probability) * 100)
        
        if prediction == 1:
            return {
                "available":   True,
                "prediction":  "expensive",
                "confidence":  confidence,
                "emoji":       "📈",
                "color":       "#ef4444",
                "message":     f"Prices look HIGH right now ({confidence}% confidence)",
                "advice":      "Consider booking soon or checking alternative dates.",
            }
        else:
            return {
                "available":   True,
                "prediction":  "normal",
                "confidence":  confidence,
                "emoji":       "📉",
                "color":       "#10b981",
                "message":     f"Prices look NORMAL right now ({confidence}% confidence)",
                "advice":      "Good time to book — prices are within normal range.",
            }
    
    except Exception as e:
        return {
            "available": False,
            "message":   f"Prediction error: {str(e)}"
        }