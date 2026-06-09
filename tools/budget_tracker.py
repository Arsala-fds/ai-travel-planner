def check_budget_status(
    spent: int,
    total_budget: int,
    currency: str,
    category: str
) -> dict:
    """
    Checks if spending is within budget.
    Returns a status dict with alert level and message.

    Think of this like a traffic light:
    GREEN  = under 75% of budget used
    YELLOW = 75-95% used — warning
    RED    = over 95% — alert
    """
    if total_budget == 0:
        return {"status": "unknown", "color": "gray", "message": "No budget set"}

    pct = (spent / total_budget) * 100

    if pct <= 75:
        return {
            "status":  "green",
            "color":   "#10b981",
            "pct":     round(pct),
            "message": f"{category} is within budget ({round(pct)}% used)"
        }
    elif pct <= 95:
        return {
            "status":  "yellow",
            "color":   "#f59e0b",
            "pct":     round(pct),
            "message": f"Warning: {category} is using {round(pct)}% of budget"
        }
    else:
        return {
            "status":  "red",
            "color":   "#ef4444",
            "pct":     round(pct),
            "message": f"Alert: {category} exceeds budget by {round(pct - 100)}%"
        }


def track_full_trip(breakdown: dict, final_plan: str) -> list:
    """
    Runs budget checks across all spending categories.
    Returns a list of alerts to display in the UI.

    breakdown = the dict from budget_solver.py
    final_plan = the AI's text output (we scan it for price mentions)
    """
    import re

    alerts = []
    total = breakdown.get("total", 0)
    currency = breakdown.get("currency", "USD")

    if total == 0:
        return alerts

    categories = [
        ("Flights",    "flights",    breakdown.get("flights", 0)),
        ("Hotels",     "hotels",     breakdown.get("hotels", 0)),
        ("Food",       "food",       breakdown.get("food", 0)),
        ("Activities", "activities", breakdown.get("activities", 0)),
    ]

    for label, key, budget_amount in categories:
        if budget_amount > 0:
            result = check_budget_status(
                spent=budget_amount,
                total_budget=total,
                currency=currency,
                category=label
            )
            alerts.append({
                "category": label,
                "budget":   budget_amount,
                "currency": currency,
                "color":    result["color"],
                "pct":      result["pct"],
                "message":  result["message"],
                "status":   result["status"]
            })

    return alerts