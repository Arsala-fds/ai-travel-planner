import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import joblib
from dotenv import load_dotenv
from database.operations import get_connection

load_dotenv()

# ── Where to save the trained model ───────────────────────────
MODEL_PATH   = "tools/price_model.joblib"
ENCODER_PATH = "tools/label_encoders.joblib"


def load_fare_data() -> pd.DataFrame:
    """
    Loads all fare history from PostgreSQL into a pandas DataFrame.
    """
    conn = get_connection()

    query = """
        SELECT
            origin,
            destination,
            price_estimate,
            currency,
            trip_type,
            EXTRACT(MONTH FROM created_at) as month,
            EXTRACT(DOW FROM created_at) as day_of_week,
            created_at
        FROM fare_history
        WHERE price_estimate > 0
        ORDER BY created_at
    """

    cursor = conn.cursor()
    cursor.execute(query)
    rows = cursor.fetchall()
    cols = [desc[0] for desc in cursor.description]
    df = pd.DataFrame(rows, columns=cols)
    cursor.close()
    conn.close()

    # Force numeric types
    df["month"]          = pd.to_numeric(df["month"],          errors="coerce").fillna(0).astype(int)
    df["day_of_week"]    = pd.to_numeric(df["day_of_week"],    errors="coerce").fillna(0).astype(int)
    df["price_estimate"] = pd.to_numeric(df["price_estimate"], errors="coerce").fillna(0).astype(int)

    print(f"Loaded {len(df)} fare records from database")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates the label we want to predict.
    We split at median price — above = expensive (1), below = normal (0).
    This guarantees a mix of both labels even with small datasets.
    """
    df = df.copy()

    # Sort by price and manually assign labels
    # Top half = expensive (1), bottom half = normal (0)
    df = df.sort_values("price_estimate").reset_index(drop=True)
    half = max(1, len(df) // 2)
    df["is_expensive"] = 0
    df.loc[df.index >= half, "is_expensive"] = 1

    print(f"Label distribution:")
    print(f"  Normal price (0): {(df['is_expensive']==0).sum()}")
    print(f"  Expensive   (1): {(df['is_expensive']==1).sum()}")

    return df


def encode_categories(df: pd.DataFrame) -> tuple:
    """
    ML models only understand numbers, not text.
    LabelEncoder converts 'BOM' -> 0, 'DEL' -> 1, etc.
    """
    encoders = {}

    for col in ["origin", "destination", "currency", "trip_type"]:
        le = LabelEncoder()
        df[col + "_encoded"] = le.fit_transform(df[col].fillna("unknown").astype(str))
        encoders[col] = le
        print(f"  Encoded {col}: {list(le.classes_)}")

    return df, encoders


def train_model(df: pd.DataFrame):
    """
    Trains the XGBoost model.
    Handles small datasets gracefully.
    """
    feature_cols = [
        "origin_encoded",
        "destination_encoded",
        "currency_encoded",
        "trip_type_encoded",
        "month",
        "day_of_week",
    ]

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)
    y = df["is_expensive"].astype(int)

    print(f"\nTraining with {len(X)} samples, {len(feature_cols)} features")

    # With very small datasets, skip train/test split
    # and train on everything — we just want the model working
    if len(X) < 10:
        print("  Small dataset — training on all data (no test split)")
        X_train, y_train = X, y
        X_test,  y_test  = X, y
        skip_report = True
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        print(f"  Train set: {len(X_train)} samples")
        print(f"  Test set:  {len(X_test)} samples")
        skip_report = False

    # Train XGBoost
    model = XGBClassifier(
        n_estimators=50,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        eval_metric="logloss",
        verbosity=0
    )

    print("\nTraining XGBoost model...")
    model.fit(X_train, y_train)

    # Evaluate
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel accuracy: {accuracy:.1%}")

    # Safe classification report — only show labels that exist
    if not skip_report:
        unique_labels = sorted(y_test.unique())
        label_names   = []
        if 0 in unique_labels:
            label_names.append("Normal price")
        if 1 in unique_labels:
            label_names.append("Expensive")

        print("\nDetailed report:")
        print(classification_report(
            y_test, y_pred,
            labels=unique_labels,
            target_names=label_names,
            zero_division=0
        ))

    # Feature importance
    importance = dict(zip(feature_cols, model.feature_importances_))
    print("\nFeature importance (what matters most):")
    for feat, score in sorted(importance.items(), key=lambda x: x[1], reverse=True):
        bar = "█" * max(1, int(score * 40))
        print(f"  {feat:<28} {bar} {score:.3f}")

    return model


def save_model(model, encoders: dict):
    """Save model and encoders to disk."""
    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoders, ENCODER_PATH)
    print(f"\nModel saved to:    {MODEL_PATH}")
    print(f"Encoders saved to: {ENCODER_PATH}")


def main():
    print("=" * 50)
    print("Flight Price Predictor — Training")
    print("=" * 50)

    # Step 1: Load data
    df = load_fare_data()

    if len(df) < 5:
        print("\nNeed at least 5 fare records to train.")
        print("Generate more trips first, then run again.")
        return

    # Step 2: Engineer features
    print("\nEngineering features...")
    df = engineer_features(df)

    # Step 3: Encode categories
    print("\nEncoding categories...")
    df, encoders = encode_categories(df)

    # Step 4: Train
    model = train_model(df)

    # Step 5: Save
    save_model(model, encoders)

    print("\nDone! Model is ready to use.")
    print("Run your Streamlit app to see price predictions.")


if __name__ == "__main__":
    main()