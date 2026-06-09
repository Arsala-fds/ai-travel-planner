from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import TravelState
from tools.flight_tool import search_flights, get_airport_code
from database.operations import log_fare
import re

load_dotenv()

FLIGHT_SYSTEM_PROMPT = """You are a flight search specialist.

You will be given REAL flight route data from a live API.
Using this real data plus your knowledge, provide:
1. Analysis of the real routes found
2. 3 flight options with estimated prices based on the route
3. Best time to book and which airline to prefer
4. Estimated total flight cost for the trip (return journey)

Always base your response on the real data provided.
Be specific with numbers. Format clearly with headers.
"""

def extract_cities(query: str) -> tuple[str, str]:
    """
    Simple extraction of origin and destination from query.
    Returns (origin_code, destination_code).
    """
    query_lower = query.lower()
    
    # Common origin keywords
    origin = "DEL"  # default to Delhi
    destination = "NRT"  # default to Tokyo
    
    # Check for Indian cities as origin
    origin_map = {
        "mumbai": "BOM", "delhi": "DEL", "bangalore": "BLR",
        "chennai": "MAA", "hyderabad": "HYD", "kolkata": "CCU",
        "pune": "PNQ", "ahmedabad": "AMD"
    }
    
    dest_map = {
        "japan": "NRT", "tokyo": "NRT", "osaka": "KIX",
        "paris": "CDG", "france": "CDG",
        "dubai": "DXB", "uae": "DXB",
        "bali": "DPS", "indonesia": "DPS",
        "bangkok": "BKK", "thailand": "BKK",
        "singapore": "SIN",
        "london": "LHR", "uk": "LHR",
        "new york": "JFK", "usa": "JFK",
        "rome": "FCO", "italy": "FCO",
        "barcelona": "BCN", "spain": "BCN",
    }
    
    # Find origin
    for city, code in origin_map.items():
        if city in query_lower:
            origin = code
            break
    
    # Find destination
    for place, code in dest_map.items():
        if place in query_lower:
            destination = code
            break
    
    return origin, destination


def flight_agent(state: TravelState) -> TravelState:
    llm = ChatGroq(model="llama-3.3-70b-versatile")
    
    print("  [Flight Agent] Searching for real flights...")
    
    # Extract cities from the user query
    origin_code, dest_code = extract_cities(state["user_query"])
    
    # Call the real API
    real_flight_data = search_flights(origin_code, dest_code)
    
    # Now ask the LLM to interpret and enhance the real data
    messages = [
        SystemMessage(content=FLIGHT_SYSTEM_PROMPT),
        HumanMessage(content=f"""
        User's trip request:
        {state['user_query']}
        
        Real flight data from API:
        {real_flight_data}
        
        Based on this real data, provide a complete flight analysis
        with pricing estimates and recommendations.
        """)
    ]
    
    response = llm.invoke(messages)
    state["flight_results"] = response.content
    
    # Log the fare data for ML training
    try:
        log_fare(
            origin=origin_code,
            destination=dest_code,
            price_estimate=_extract_price(response.content),
            currency=_guess_currency(state["user_query"]),
            trip_type="leisure"
        )
    except:
        pass  # Never break the agent just because logging failed
    
    print("  [Flight Agent] Done.")
    return state
def _extract_price(text: str) -> int:
    """
    Pulls the first number that looks like a price from the AI response.
    E.g. "flights cost around 45,000 rupees" → 45000
    """
    import re
    # Remove commas from numbers like 45,000
    text = text.replace(",", "")
    # Find all numbers
    numbers = re.findall(r'\b(\d{4,7})\b', text)
    if numbers:
        return int(numbers[0])
    return 0


def _guess_currency(query: str) -> str:
    """Guess the currency from the user's query."""
    query = query.lower()
    if "₹" in query or "inr" in query or "lakh" in query or "rupee" in query:
        return "INR"
    elif "aed" in query or "dirham" in query:
        return "AED"
    elif "£" in query or "gbp" in query:
        return "GBP"
    elif "€" in query or "eur" in query:
        return "EUR"
    return "USD"