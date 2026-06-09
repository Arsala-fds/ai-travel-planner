import psycopg2
import os
from dotenv import load_dotenv
from datetime import datetime

load_dotenv()

def get_connection():
    return psycopg2.connect(os.getenv("DATABASE_URL"))


def save_trip_plan(
    user_id: str,
    query: str,
    destination: str,
    flight_results: str,
    hotel_results: str,
    itinerary_results: str,
    final_plan: str
) -> int:
    """
    Saves a completed trip plan to the database.
    Returns the trip ID.
    """
    conn = get_connection()
    cursor = conn.cursor()

    try:
        # Insert the trip plan
        cursor.execute("""
            INSERT INTO trip_plans 
            (user_id, query, destination, flight_results, 
             hotel_results, itinerary_results, final_plan)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """, (
            user_id, query, destination,
            flight_results, hotel_results,
            itinerary_results, final_plan
        ))

        trip_id = cursor.fetchone()[0]

        # Upsert user record and increment trip count
        cursor.execute("""
            INSERT INTO users (user_id, total_trips)
            VALUES (%s, 1)
            ON CONFLICT (user_id)
            DO UPDATE SET total_trips = users.total_trips + 1
        """, (user_id,))

        # Log the search
        cursor.execute("""
            INSERT INTO search_history (user_id, query, destination)
            VALUES (%s, %s, %s)
        """, (user_id, query, destination))

        conn.commit()
        print(f"  Trip saved to database with ID: {trip_id}")
        return trip_id

    except Exception as e:
        conn.rollback()
        print(f"  Database save error: {str(e)}")
        return -1

    finally:
        cursor.close()
        conn.close()


def get_user_trips(user_id: str) -> list:
    """
    Returns all past trip plans for a user,
    most recent first.
    """
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("""
            SELECT id, query, destination, final_plan, created_at
            FROM trip_plans
            WHERE user_id = %s
            ORDER BY created_at DESC
            LIMIT 20
        """, (user_id,))

        rows = cursor.fetchall()
        trips = []
        for row in rows:
            trips.append({
                "id":          row[0],
                "query":       row[1],
                "destination": row[2],
                "final_plan":  row[3],
                "created_at":  row[4].strftime("%d %b %Y, %I:%M %p")
            })
        return trips

    except Exception as e:
        print(f"Database fetch error: {str(e)}")
        return []

    finally:
        cursor.close()
        conn.close()


def get_user_stats(user_id: str) -> dict:
    """Returns stats for a user — total trips and destinations visited."""
    conn = get_connection()
    cursor = conn.cursor()

    try:
        cursor.execute("""
            SELECT total_trips FROM users WHERE user_id = %s
        """, (user_id,))
        row = cursor.fetchone()
        total_trips = row[0] if row else 0

        cursor.execute("""
            SELECT DISTINCT destination FROM trip_plans
            WHERE user_id = %s AND destination IS NOT NULL
        """, (user_id,))
        destinations = [r[0] for r in cursor.fetchall()]

        return {
            "total_trips":  total_trips,
            "destinations": destinations
        }

    except Exception as e:
        print(f"Stats fetch error: {str(e)}")
        return {"total_trips": 0, "destinations": []}

    finally:
        cursor.close()
        conn.close()

def log_fare(
    origin: str,
    destination: str,
    price_estimate: int,
    currency: str,
    airline: str = "Unknown",
    trip_type: str = "leisure"
):
    """
    Saves a fare data point to the database.
    Every search we do builds our training dataset.
    """
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO fare_history
            (origin, destination, price_estimate, currency, airline, trip_type)
            VALUES (%s, %s, %s, %s, %s, %s)
        """, (origin, destination, price_estimate, currency, airline, trip_type))
        conn.commit()
        print(f"  [Fare Logger] Saved: {origin}→{destination} {price_estimate} {currency}")
    except Exception as e:
        print(f"  [Fare Logger] Error: {str(e)}")
        conn.rollback()
    finally:
        cursor.close()
        conn.close()