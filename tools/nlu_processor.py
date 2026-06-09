from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
import json
import re

load_dotenv()

NLU_PROMPT = """You are a travel query parser.

Extract structured information from the user's travel query and return ONLY a JSON object.
No explanation, no markdown, no backticks. Just raw JSON.

Extract these fields:
- destination: main destination city or country (string)
- origin: departure city (string, "Unknown" if not mentioned)
- duration_days: number of days as integer (default 7 if not mentioned)
- budget_amount: numeric budget in the base unit (integer):
    * "₹2 lakhs" or "2L" = 200000
    * "₹80k" = 80000
    * "$1500" = 1500
    * "AED 3000" = 3000
    * If no budget mentioned, use 150000
- budget_currency: INR for ₹/rupees/lakhs, USD for $, AED for dirhams (string)
- budget_display: budget as user wrote it, e.g. "₹2 lakhs", "$1500" (string)
- trip_type: one of "leisure","backpacking","luxury","family","business" (string)
- interests: list like ["food","culture","adventure"] (array)

Examples:
"7 day Japan under ₹2L" -> budget_amount: 200000, budget_currency: "INR"
"Paris trip $1500" -> budget_amount: 1500, budget_currency: "USD"
"Bali backpacking ₹80k" -> budget_amount: 80000, budget_currency: "INR"
"plan a 7 days trip of japan" -> budget_amount: 150000, budget_currency: "USD"

Return ONLY the JSON object, nothing else.
"""

def parse_trip_query(user_query: str) -> dict:
    """
    Uses LLaMA to extract structured data from a natural language trip query.
    Returns a dictionary of trip parameters.
    Falls back to defaults if parsing fails.
    """
    llm = ChatGroq(model="llama-3.3-70b-versatile")

    try:
        messages = [
            SystemMessage(content=NLU_PROMPT),
            HumanMessage(content=user_query)
        ]

        response = llm.invoke(messages)
        raw = response.content.strip()

        # Strip markdown code blocks if present
        raw = re.sub(r"```json|```", "", raw).strip()

        parsed = json.loads(raw)
        print(f"  [NLU] Parsed: {parsed['destination']}, "
              f"{parsed['duration_days']} days, "
              f"{parsed['budget_display']}")
        return parsed

    except Exception as e:
        print(f"  [NLU] Parsing failed, using defaults: {str(e)}")
        return {
            "destination":      "Unknown",
            "origin":           "Unknown",
            "duration_days":    7,
            "budget_amount":    0,
            "budget_currency":  "USD",
            "budget_display":   "Not specified",
            "trip_type":        "leisure",
            "interests":        ["sightseeing", "food", "culture"]
        }


def format_enriched_query(user_query: str, parsed: dict) -> str:
    """
    Takes the original query and parsed data and returns
    a clean, structured prompt for the agents to work from.
    """
    return f"""
TRIP REQUEST:
Original query: {user_query}

PARSED DETAILS:
- Destination: {parsed['destination']}
- Departing from: {parsed['origin']}
- Duration: {parsed['duration_days']} days
- Budget: {parsed['budget_display']} ({parsed['budget_currency']})
- Trip type: {parsed['trip_type']}
- Interests: {', '.join(parsed['interests'])}

Use these structured details to plan the trip accurately.
Stay within the budget of {parsed['budget_display']}.
"""