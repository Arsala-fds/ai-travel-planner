from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import TravelState
from tools.search_tool import search_hotels, search_restaurants
import re

load_dotenv()

HOTEL_SYSTEM_PROMPT = """You are a hotel recommendation specialist.

You will be given REAL hotel search results from the web.
Using this real data, provide:
1. 3 specific hotel recommendations (budget / mid-range / luxury)
2. For each hotel: name, location, price range, pros and cons
3. Best neighbourhood to stay in for this type of trip
4. Total accommodation cost for the full stay
5. Real restaurant recommendations based on the search data

Always reference the real search results provided.
"""

def extract_destination(query: str) -> str:
    """Extract the destination city/country from the query."""
    destinations = [
        "Japan", "Tokyo", "Osaka", "Paris", "France", "Dubai",
        "Bali", "Indonesia", "Bangkok", "Thailand", "Singapore",
        "London", "UK", "New York", "USA", "Rome", "Italy",
        "Barcelona", "Spain", "Maldives", "Sri Lanka", "Nepal",
        "Vietnam", "Cambodia", "Malaysia", "Australia", "Sydney"
    ]
    
    for dest in destinations:
        if dest.lower() in query.lower():
            return dest
    
    # Fallback: return last word before "trip" or "travel"
    words = query.split()
    for i, word in enumerate(words):
        if word.lower() in ["trip", "travel", "visit"] and i > 0:
            return words[i-1]
    
    return "the destination"


def hotel_agent(state: TravelState) -> TravelState:
    llm = ChatGroq(model="llama-3.3-70b-versatile")
    
    print("  [Hotel Agent] Searching for real hotels...")
    
    # Extract destination and budget from query
    destination = extract_destination(state["user_query"])
    
    # Pull budget from query (rough extraction)
    budget_keywords = "budget mid-range"
    if any(word in state["user_query"].lower() for word in ["luxury", "5 star", "premium"]):
        budget_keywords = "luxury"
    elif any(word in state["user_query"].lower() for word in ["cheap", "budget", "backpack"]):
        budget_keywords = "budget cheap"
    
    # Call real search APIs
    hotel_data = search_hotels(destination, budget_keywords, "per night")
    restaurant_data = search_restaurants(destination)
    
    messages = [
        SystemMessage(content=HOTEL_SYSTEM_PROMPT),
        HumanMessage(content=f"""
        User's trip request:
        {state['user_query']}
        
        Flight costs already found:
        {state['flight_results']}
        
        Real hotel search results:
        {hotel_data}
        
        Real restaurant search results:
        {restaurant_data}
        
        Based on this real data, provide hotel recommendations
        that fit the remaining budget after flights.
        """)
    ]
    
    response = llm.invoke(messages)
    state["hotel_results"] = response.content
    
    print("  [Hotel Agent] Done.")
    return state