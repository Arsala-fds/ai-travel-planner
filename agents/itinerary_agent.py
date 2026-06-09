from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import TravelState
from tools.search_tool import search_attractions

load_dotenv()

ITINERARY_SYSTEM_PROMPT = """You are an expert travel itinerary planner.

You will be given REAL attraction data from web searches.
Using this real data, create:
1. A detailed day-by-day itinerary using REAL places from the search results
2. Morning / Afternoon / Evening structure for each day
3. Realistic travel times between locations
4. Meal spots at each location
5. Entry fees and opening hours where known
6. One highlight experience per day

Only recommend real places found in the search data.
Make it practical — don't cram too many places into one day.
"""

def itinerary_agent(state: TravelState) -> TravelState:
    llm = ChatGroq(model="llama-3.3-70b-versatile")
    
    print("  [Itinerary Agent] Finding real attractions...")
    
    # Reuse hotel agent's destination extraction
    from agents.hotel_agent import extract_destination
    destination = extract_destination(state["user_query"])
    
    # Search for real attractions
    attractions_data = search_attractions(destination)
    
    messages = [
        SystemMessage(content=ITINERARY_SYSTEM_PROMPT),
        HumanMessage(content=f"""
        User's trip request:
        {state['user_query']}
        
        Hotel information:
        {state['hotel_results']}
        
        Real attractions from web search:
        {attractions_data}
        
        Build a complete day-by-day itinerary using
        these real attractions as the basis.
        """)
    ]
    
    response = llm.invoke(messages)
    state["itinerary_results"] = response.content
    
    print("  [Itinerary Agent] Done.")
    return state