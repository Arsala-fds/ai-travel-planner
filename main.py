from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from agents.state import TravelState
from agents.flight_agent import flight_agent
from agents.hotel_agent import hotel_agent
from agents.itinerary_agent import itinerary_agent
from agents.final_agent import final_agent
from tools.nlu_processor import parse_trip_query, format_enriched_query
from tools.budget_solver import solve_budget, format_budget_for_agent
from database.setup import setup_database

load_dotenv()

# Set up database tables on startup
setup_database()


def build_travel_graph():
    graph = StateGraph(TravelState)
    graph.add_node("flight_agent",    flight_agent)
    graph.add_node("hotel_agent",     hotel_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("final_agent",     final_agent)
    graph.set_entry_point("flight_agent")
    graph.add_edge("flight_agent",    "hotel_agent")
    graph.add_edge("hotel_agent",     "itinerary_agent")
    graph.add_edge("itinerary_agent", "final_agent")
    graph.add_edge("final_agent",     END)
    return graph.compile()


def plan_trip(user_query: str) -> str:
    print("\nStarting agent pipeline...\n")

    # Step 1: NLU — parse the query into structured data
    print("  [NLU] Parsing your trip request...")
    parsed = parse_trip_query(user_query)

    # Step 2: Budget solver — split budget across categories
    budget_breakdown = {}
    if parsed["budget_amount"] > 0:
        print("  [Budget] Calculating budget allocation...")
        budget_breakdown = solve_budget(
            total_budget=parsed["budget_amount"],
            currency=parsed["budget_currency"],
            duration_days=parsed["duration_days"],
            trip_type=parsed["trip_type"]
        )
        budget_context = format_budget_for_agent(budget_breakdown)
    else:
        budget_context = "No specific budget mentioned — suggest reasonable options."

    # Step 3: Build enriched query for agents
    enriched_query = format_enriched_query(user_query, parsed) + "\n" + budget_context

    # Step 4: Run the agent pipeline
    app = build_travel_graph()
    initial_state: TravelState = {
        "user_query":        enriched_query,
        "destination":       parsed["destination"],
        "duration_days":     parsed["duration_days"],
        "budget":            parsed["budget_display"],
        "travel_dates":      "",
        "flight_results":    "",
        "hotel_results":     "",
        "itinerary_results": "",
        "final_plan":        ""
    }

    final_state = app.invoke(initial_state)
    return final_state["final_plan"]


def main():
    print("=" * 55)
    print("   AI Travel Planner — Multi-Agent System")
    print("=" * 55)
    print("Type your trip and all 4 agents will work on it.")
    print("Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break
        if not user_input:
            continue
        plan = plan_trip(user_input)
        print("\n" + "=" * 55)
        print(plan)
        print("=" * 55 + "\n")


if __name__ == "__main__":
    main()