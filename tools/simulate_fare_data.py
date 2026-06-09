"""
Fare Data Simulator
====================
Generates realistic fake fare history so our LSTM
has enough data to learn patterns from.

Real patterns we simulate:
- Prices rise in summer (Jun-Aug) and December
- Prices drop on Tuesdays and Wednesdays
- Long-haul routes cost more than short-haul
- Prices fluctuate randomly day to day
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from database.operations import get_connection
from dotenv import load_dotenv

load_dotenv()

# ── Route definitions ──────────────────────────────────────────
ROUTES = [
    # (origin, destination, base_price, currency)
    ("BOM", "NRT", 45000,  "INR"),   # Mumbai → Tokyo
    ("DEL", "NRT", 42000,  "INR"),   # Delhi → Tokyo
    ("BOM", "CDG", 55000,  "INR"),   # Mumbai → Paris
    ("DEL", "CDG", 52000,  "INR"),   # Delhi → Paris
    ("BOM", "DXB", 15000,  "INR"),   # Mumbai → Dubai
    ("DEL", "DXB", 14000,  "INR"),   # Delhi → Dubai
    ("BOM", "DPS", 28000,  "INR"),   # Mumbai → Bali
    ("DEL", "SIN", 22000,  "INR"),   # Delhi → Singapore
    ("BOM", "BKK", 20000,  "INR"),   # Mumbai → Bangkok
    ("DEL", "LHR", 58000,  "INR"),   # Delhi → London
]

# ── Seasonal price multipliers ─────────────────────────────────
# Month 1-12, multiplier applied to base price
SEASONAL = {
    1:  1.05,   # January   — slightly busy
    2:  0.90,   # February  — cheap
    3:  0.95,   # March     — normal
    4:  1.00,   # April     — normal
    5:  1.05,   # May       — picking up
    6:  1.25,   # June      — summer peak
    7:  1.35,   # July      — highest
    8:  1.30,   # August    — still high
    9:  1.00,   # September — normal
    10: 0.90,   # October   — cheap
    11: 0.95,   # November  — normal
    12: 1.20,   # December  — holiday peak
}

# ── Day of week multipliers ────────────────────────────────────
# 0=Monday, 6=Sunday
DOW = {
    0: 1.05,   # Monday
    1: 0.90,   # Tuesday   — cheapest
    2: 0.88,   # Wednesday — cheapest
    3: 0.95,   # Thursday
    4: 1.10,   # Friday    — expensive
    5: 1.15,   # Saturday  — expensive
    6: 1.08,   # Sunday
}


def simulate_price(base: int, month: int, dow: int) -> int:
    """
    Calculates a realistic price using:
    base price × seasonal factor × day factor × random noise
    """
    seasonal_factor = SEASONAL.get(month, 1.0)
    dow_factor      = DOW.get(dow, 1.0)
    # Random noise ±10%
    noise           = np.random.uniform(0.90, 1.10)
    
    price = int(base * seasonal_factor * dow_factor * noise)
    return price


def generate_data(days_back: int = 365) -> pd.DataFrame:
    """
    Generates one fare data point per route per day
    going back `days_back` days.
    
    365 days × 10 routes = 3,650 data points
    Plenty for the LSTM to learn from.
    """
    records = []
    today   = datetime.now()
    
    for day_offset in range(days_back):
        date = today - timedelta(days=day_offset)
        month = date.month
        dow   = date.weekday()
        
        for origin, dest, base_price, currency in ROUTES:
            price = simulate_price(base_price, month, dow)
            
            records.append({
                "origin":         origin,
                "destination":    dest,
                "price_estimate": price,
                "currency":       currency,
                "trip_type":      "leisure",
                "search_date":    date.date(),
                "month":          month,
                "day_of_week":    dow,
            })
    
    df = pd.DataFrame(records)
    print(f"Generated {len(df):,} simulated fare records")
    print(f"Date range: {df['search_date'].min()} to {df['search_date'].max()}")
    return df


def save_to_database(df: pd.DataFrame):
    """Saves the simulated data to fare_history table."""
    conn   = get_connection()
    cursor = conn.cursor()
    
    print(f"Saving {len(df):,} records to database...")
    
    saved = 0
    for _, row in df.iterrows():
        try:
            cursor.execute("""
                INSERT INTO fare_history
                (origin, destination, price_estimate, currency, 
                 trip_type, search_date, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (
                row["origin"],
                row["destination"],
                row["price_estimate"],
                row["currency"],
                row["trip_type"],
                row["search_date"],
                row["search_date"],
            ))
            saved += 1
        except Exception as e:
            pass
    
    conn.commit()
    cursor.close()
    conn.close()
    print(f"Saved {saved:,} records successfully")


def main():
    print("=" * 50)
    print("Fare Data Simulator")
    print("=" * 50)
    
    print("\nGenerating 1 year of simulated fare data...")
    df = generate_data(days_back=365)
    
    print("\nSample data:")
    print(df.head(10).to_string(index=False))
    
    print("\nPrice statistics by route:")
    stats = df.groupby(["origin","destination"])["price_estimate"].agg(
        ["mean","min","max"]
    ).round(0)
    print(stats.to_string())
    
    save_to_database(df)
    
    print("\nDone! Now run:")
    print("  python tools/train_price_model.py   (retrain XGBoost)")
    print("  python tools/train_lstm.py          (train LSTM)")


if __name__ == "__main__":
    main()