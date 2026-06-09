cat > README.md << 'EOF'

# AI Travel Planner 🌍✈️

A multi-agent AI system that plans complete trips end-to-end using 4 specialised AI agents.

## Demo

Type: "Plan a 7-day Japan trip under ₹2 lakhs from Mumbai"
Watch 4 agents work together to deliver flights, hotels, itinerary and budget breakdown.

## Features

- 4-agent LangGraph pipeline (Flight, Hotel, Itinerary, Final)
- Real flight data via AviationStack
- Real hotel & attraction search via Tavily
- NLU parser understands natural language budgets
- XGBoost ML price predictor
- LSTM neural network fare forecaster
- Budget constraint solver & health tracker
- PostgreSQL trip history
- Premium Streamlit UI with weather & maps

## Tech Stack

Python · LangGraph · Groq (LLaMA 3.3 70B) · XGBoost · PyTorch · PostgreSQL · Streamlit · Tavily · AviationStack

## Setup

### 1. Clone the repo

git clone https://github.com/YOUR_USERNAME/ai-travel-planner.git
cd ai-travel-planner

### 2. Create virtual environment

python -m venv venv
source venv/bin/activate

### 3. Install dependencies

pip install -r requirements.txt

### 4. Add API keys

Create a .env file:
GROQ_API_KEY=your_key
TAVILY_API_KEY=your_key
AVIATIONSTACK_API_KEY=your_key
DATABASE_URL=postgresql://travel_user:travel123@localhost:5432/travel_planner

### 5. Setup database

python database/setup.py

### 6. Run the app

python -m streamlit run ui/app.py

## ML Pipeline

Rule-based classifier → XGBoost (gradient boosting) → LSTM (sequence neural network)
EOF
