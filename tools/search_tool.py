import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

def search_hotels(destination: str, budget: str, duration: str) -> str:
    """
    Uses Tavily to search for real hotels at the destination.
    """
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    print(f"    Searching hotels in {destination}...")
    
    query = f"best hotels in {destination} for tourists {budget} budget {duration} per night reviews 2024"
    
    try:
        results = client.search(
            query=query,
            max_results=5,
            search_depth="basic"
        )
        
        formatted = f"REAL HOTEL SEARCH RESULTS for {destination}:\n\n"
        
        for i, result in enumerate(results.get("results", []), 1):
            formatted += f"Source {i}: {result.get('title', 'N/A')}\n"
            formatted += f"URL: {result.get('url', 'N/A')}\n"
            formatted += f"Info: {result.get('content', 'N/A')[:300]}...\n\n"
        
        return formatted
        
    except Exception as e:
        return f"Hotel search error: {str(e)}. AI will suggest based on knowledge."


def search_attractions(destination: str, interests: str = "sightseeing food culture") -> str:
    """
    Uses Tavily to search for real attractions and restaurants.
    """
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    print(f"    Searching attractions in {destination}...")
    
    query = f"top tourist attractions things to do in {destination} {interests} must visit 2024"
    
    try:
        results = client.search(
            query=query,
            max_results=5,
            search_depth="basic"
        )
        
        formatted = f"REAL ATTRACTIONS DATA for {destination}:\n\n"
        
        for i, result in enumerate(results.get("results", []), 1):
            formatted += f"Source {i}: {result.get('title', 'N/A')}\n"
            formatted += f"Info: {result.get('content', 'N/A')[:300]}...\n\n"
        
        return formatted
        
    except Exception as e:
        return f"Attractions search error: {str(e)}. AI will suggest based on knowledge."


def search_restaurants(destination: str) -> str:
    """
    Uses Tavily to find real restaurant recommendations.
    """
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    
    print(f"    Searching restaurants in {destination}...")
    
    query = f"best local restaurants to eat in {destination} tourists authentic food 2024"
    
    try:
        results = client.search(
            query=query,
            max_results=3,
            search_depth="basic"
        )
        
        formatted = f"REAL RESTAURANT DATA for {destination}:\n\n"
        
        for i, result in enumerate(results.get("results", []), 1):
            formatted += f"Source {i}: {result.get('title', 'N/A')}\n"
            formatted += f"Info: {result.get('content', 'N/A')[:200]}...\n\n"
        
        return formatted
        
    except Exception as e:
        return f"Restaurant search error: {str(e)}. AI will suggest based on knowledge."