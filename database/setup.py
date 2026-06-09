import psycopg2
import os
from dotenv import load_dotenv

load_dotenv()

def get_connection():
    """Returns a connection to the PostgreSQL database."""
    return psycopg2.connect(os.getenv("DATABASE_URL"))


def setup_database():
    """
    Creates all tables if they don't exist.
    Run this once when the app starts.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            user_id VARCHAR(100) UNIQUE NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            total_trips INTEGER DEFAULT 0
        )
    """)

    # Trip plans table — stores every generated plan
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS trip_plans (
            id SERIAL PRIMARY KEY,
            user_id VARCHAR(100) NOT NULL,
            query TEXT NOT NULL,
            destination VARCHAR(200),
            duration_days INTEGER,
            budget VARCHAR(100),
            flight_results TEXT,
            hotel_results TEXT,
            itinerary_results TEXT,
            final_plan TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Search history table — logs every search
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS search_history (
            id SERIAL PRIMARY KEY,
            user_id VARCHAR(100) NOT NULL,
            query TEXT NOT NULL,
            destination VARCHAR(200),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Fare history table — this is our ML training data
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS fare_history (
            id SERIAL PRIMARY KEY,
            origin VARCHAR(10),
            destination VARCHAR(10),
            search_date DATE DEFAULT CURRENT_DATE,
            price_estimate INTEGER,
            currency VARCHAR(10),
            airline VARCHAR(100),
            trip_type VARCHAR(50),
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    cursor.close()
    conn.close()
    print("Database tables created successfully.")


if __name__ == "__main__":
    setup_database()