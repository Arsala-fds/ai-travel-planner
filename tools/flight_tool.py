import requests
import os
from dotenv import load_dotenv

load_dotenv()

def search_flights(origin: str, destination: str) -> str:
    """
    Calls AviationStack API to get real flight routes.
    Returns a formatted string of results for the agent to use.
    """
    api_key = os.getenv("AVIATIONSTACK_API_KEY")
    
    print(f"    Calling AviationStack for {origin} → {destination}...")
    
    try:
        # AviationStack routes endpoint
        url = "http://api.aviationstack.com/v1/routes"
        params = {
            "access_key": api_key,
            "dep_iata": origin.upper(),    # e.g. "BOM" for Mumbai
            "arr_iata": destination.upper() # e.g. "NRT" for Tokyo
        }
        
        response = requests.get(url, params=params, timeout=10)
        data = response.json()
        
        # Check for API errors
        if "error" in data:
            return f"API error: {data['error']['info']}"
        
        routes = data.get("data", [])
        
        if not routes:
            return f"No direct routes found for {origin} → {destination}. AI will suggest based on knowledge."
        
        # Format the results nicely for the agent
        result = f"REAL FLIGHT DATA for {origin} → {destination}:\n\n"
        
        for i, route in enumerate(routes[:5], 1):  # top 5 routes
            airline = route.get("airline", {}).get("name", "Unknown Airline")
            flight_num = route.get("flight", {}).get("iata", "N/A")
            dep_time = route.get("departure", {}).get("scheduled", "N/A")
            arr_time = route.get("arrival", {}).get("scheduled", "N/A")
            
            result += f"Option {i}:\n"
            result += f"  Airline: {airline}\n"
            result += f"  Flight: {flight_num}\n"
            result += f"  Departs: {dep_time}\n"
            result += f"  Arrives: {arr_time}\n\n"
        
        return result
        
    except requests.exceptions.Timeout:
        return "Flight API timed out. AI will suggest based on knowledge."
    except Exception as e:
        return f"Flight search error: {str(e)}. AI will suggest based on knowledge."


def get_airport_code(city: str) -> str:
    """
    Maps common city names to IATA airport codes.
    We'll expand this as needed.
    """
    city_codes = {
        # India
        "mumbai": "BOM",
        "delhi": "DEL",
        "bangalore": "BLR",
        "chennai": "MAA",
        "hyderabad": "HYD",
        "kolkata": "CCU",
        "ahmedabad": "AMD",
        "pune": "PNQ",
        # Asia
        "tokyo": "NRT",
        "osaka": "KIX",
        "bangkok": "BKK",
        "singapore": "SIN",
        "dubai": "DXB",
        "bali": "DPS",
        "kuala lumpur": "KUL",
        "hong kong": "HKG",
        "seoul": "ICN",
        "beijing": "PEK",
        "shanghai": "PVG",
        # Europe
        "paris": "CDG",
        "london": "LHR",
        "rome": "FCO",
        "barcelona": "BCN",
        "amsterdam": "AMS",
        "berlin": "BER",
        "zurich": "ZRH",
        "vienna": "VIE",
        # Americas
        "new york": "JFK",
        "los angeles": "LAX",
        "chicago": "ORD",
        "toronto": "YYZ",
        "cancun": "CUN",
        # Australia
        "sydney": "SYD",
        "melbourne": "MEL",
    }
    
    return city_codes.get(city.lower().strip(), city.upper()[:3])