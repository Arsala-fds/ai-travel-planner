from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from agents.state import TravelState

load_dotenv()

FINAL_SYSTEM_PROMPT = """You are a travel plan editor and presenter.

You will receive outputs from 3 specialist agents (flights, hotels, itinerary).
Your job is to:
1. Combine everything into one beautiful, easy-to-read travel plan
2. Add a BUDGET SUMMARY table showing:
   - Flights total
   - Hotels total  
   - Food & activities estimate
   - Contingency (10%)
   - Grand total vs original budget
3. Add 5 PRACTICAL TIPS specific to the destination
4. Add a PACKING LIST of 10 essential items for this trip

Make the final output feel like a professional travel document.
Use clear sections, bullet points, and be encouraging in tone.
"""

def final_agent(state: TravelState) -> TravelState:
    llm = ChatGroq(model="llama-3.3-70b-versatile")
    """
    Reads all three agent results and assembles
    the final polished travel plan.
    """
    print("  [Final Agent] Assembling your complete travel plan...")
    
    messages = [
        SystemMessage(content=FINAL_SYSTEM_PROMPT),
        HumanMessage(content=f"""
        Combine these three specialist reports into one complete travel plan:
        
        ORIGINAL REQUEST:
        {state['user_query']}
        
        === FLIGHT REPORT ===
        {state['flight_results']}
        
        === HOTEL REPORT ===
        {state['hotel_results']}
        
        === ITINERARY REPORT ===
        {state['itinerary_results']}
        
        Now produce the final polished travel plan.
        """)
    ]
    
    response = llm.invoke(messages)
    state["final_plan"] = response.content
    
    print("  [Final Agent] Complete!")
    return state