def solve_budget(
    total_budget: int,
    currency: str,
    duration_days: int,
    trip_type: str
) -> dict:
    """
    Splits the total budget across flights, hotels,
    food, activities, and contingency.

    Uses learned ratios based on trip type.
    Returns a budget breakdown dictionary.
    """

    # Budget split ratios by trip type
    ratios = {
        "backpacking": {
            "flights":     0.40,
            "hotels":      0.25,
            "food":        0.20,
            "activities":  0.10,
            "contingency": 0.05
        },
        "luxury": {
            "flights":     0.30,
            "hotels":      0.40,
            "food":        0.15,
            "activities":  0.10,
            "contingency": 0.05
        },
        "family": {
            "flights":     0.35,
            "hotels":      0.30,
            "food":        0.20,
            "activities":  0.10,
            "contingency": 0.05
        },
        "leisure": {
            "flights":     0.35,
            "hotels":      0.30,
            "food":        0.20,
            "activities":  0.10,
            "contingency": 0.05
        },
        "business": {
            "flights":     0.40,
            "hotels":      0.40,
            "food":        0.10,
            "activities":  0.05,
            "contingency": 0.05
        }
    }

    # Default to leisure if type not found
    ratio = ratios.get(trip_type, ratios["leisure"])

    breakdown = {
        "total":           total_budget,
        "currency":        currency,
        "duration_days":   duration_days,
        "flights":         int(total_budget * ratio["flights"]),
        "hotels":          int(total_budget * ratio["hotels"]),
        "hotels_per_night": int((total_budget * ratio["hotels"]) / max(duration_days, 1)),
        "food":            int(total_budget * ratio["food"]),
        "food_per_day":    int((total_budget * ratio["food"]) / max(duration_days, 1)),
        "activities":      int(total_budget * ratio["activities"]),
        "contingency":     int(total_budget * ratio["contingency"]),
    }

    return breakdown


def format_budget_for_agent(breakdown: dict) -> str:
    """Formats the budget breakdown into a string for agents to use."""
    c = breakdown["currency"]
    return f"""
BUDGET CONSTRAINTS (must not exceed):
- Total budget: {breakdown['total']:,} {c}
- Flights budget: {breakdown['flights']:,} {c} (both ways)
- Hotels budget: {breakdown['hotels']:,} {c} total 
  ({breakdown['hotels_per_night']:,} {c} per night for {breakdown['duration_days']} nights)
- Food budget: {breakdown['food']:,} {c} total
  ({breakdown['food_per_day']:,} {c} per day)
- Activities budget: {breakdown['activities']:,} {c}
- Contingency: {breakdown['contingency']:,} {c}

IMPORTANT: Keep all recommendations strictly within these amounts.
"""