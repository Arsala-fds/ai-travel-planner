from typing import TypedDict, Optional

class TravelState(TypedDict):
    """
    This is the shared memory all 4 agents read from and write to.
    Think of it as a baton passed between agents in a relay race.
    """
    # What the user originally typed
    user_query: str
    
    # Extracted trip details (filled in by Flight Agent first)
    destination: str
    duration_days: int
    budget: str
    travel_dates: str
    
    # Each agent writes its results here
    flight_results: str
    hotel_results: str
    itinerary_results: str
    
    # Final Agent assembles everything into this
    final_plan: str