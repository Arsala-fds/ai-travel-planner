import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Set these BEFORE any other imports to prevent segfault
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import streamlit as st
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from agents.state import TravelState
from agents.flight_agent import flight_agent
from agents.hotel_agent import hotel_agent
from agents.itinerary_agent import itinerary_agent
from agents.final_agent import final_agent
from database.operations import save_trip_plan, get_user_trips, get_user_stats
from database.setup import setup_database
from tools.nlu_processor import parse_trip_query, format_enriched_query
from tools.budget_solver import solve_budget, format_budget_for_agent
from tools.budget_tracker import track_full_trip
import requests

load_dotenv()
setup_database()

# ─── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="AI Travel Planner",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Session state ─────────────────────────────────────────────
for key, default in [
    ("trip_input", ""),
    ("auto_generate", False),
    ("last_plan", None),
    ("last_parsed", None),
    ("last_breakdown", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─── CSS ───────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif !important; }

.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0f1629 50%, #0a0e1a 100%);
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1117 0%, #161b2e 100%) !important;
    border-right: 1px solid rgba(99,102,241,0.2) !important;
}
.hero-banner {
    background: linear-gradient(135deg, #1a1d3a 0%, #2d1f5e 40%, #1a2a4a 100%);
    border-radius: 20px; padding: 48px 40px; margin-bottom: 28px;
    border: 1px solid rgba(139,92,246,0.3); text-align: center;
}
.hero-tag {
    display: inline-block; background: rgba(139,92,246,0.15);
    border: 1px solid rgba(139,92,246,0.4); color: #a78bfa;
    font-size: 11px; font-weight: 600; letter-spacing: 2.5px;
    text-transform: uppercase; padding: 6px 16px; border-radius: 20px; margin-bottom: 16px;
}
.hero-title { font-size: 2.8rem; font-weight: 800; color: white; margin: 0 0 12px; }
.hero-title span { color: #a78bfa; }
.hero-subtitle { color: rgba(160,163,177,0.85); font-size: 0.95rem; max-width: 500px; margin: 0 auto; line-height: 1.65; }
.section-label {
    color: #6366f1; font-size: 11px; font-weight: 700; letter-spacing: 2px;
    text-transform: uppercase; margin: 20px 0 12px;
    display: flex; align-items: center; gap: 8px;
}
.section-label::after { content: ''; flex: 1; height: 1px; background: linear-gradient(90deg, rgba(99,102,241,0.3), transparent); }
.dest-card {
    background: linear-gradient(135deg, #1a1d2e, #252840);
    border: 1px solid rgba(99,102,241,0.15); border-radius: 14px;
    padding: 16px 10px; text-align: center; margin-bottom: 6px;
}
.dest-card .flag { font-size: 1.8rem; margin-bottom: 6px; }
.dest-card .city { color: white; font-weight: 600; font-size: 13px; }
.dest-card .country { color: rgba(160,163,177,0.6); font-size: 11px; margin-top: 2px; }
.stButton > button {
    background: linear-gradient(135deg, #1a2744, #1e2d5a) !important;
    color: #93c5fd !important; border: 1px solid rgba(59,130,246,0.3) !important;
    border-radius: 10px !important; font-size: 13px !important;
    font-weight: 500 !important; padding: 10px 16px !important; width: 100% !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1e3a6e, #2563eb) !important;
    color: white !important; border-color: rgba(99,102,241,0.5) !important;
}
[data-testid="stTextArea"] textarea {
    background: rgba(26,29,46,0.9) !important;
    border: 1px solid rgba(99,102,241,0.25) !important;
    border-radius: 14px !important; color: white !important;
    font-size: 14px !important; padding: 16px !important;
}
[data-testid="stTextArea"] textarea::placeholder { color: rgba(160,163,177,0.4) !important; }
.gen-btn > button {
    background: linear-gradient(135deg, #4f46e5, #7c3aed) !important;
    color: white !important; border: none !important; border-radius: 14px !important;
    font-size: 16px !important; font-weight: 700 !important; padding: 16px !important;
    width: 100% !important; box-shadow: 0 8px 32px rgba(99,102,241,0.35) !important;
}
.agent-step {
    background: rgba(20,23,38,0.7); border: 1px solid rgba(45,47,62,0.8);
    border-radius: 12px; padding: 11px 14px; margin: 5px 0;
    display: flex; align-items: center; gap: 10px; font-size: 13px;
    color: rgba(160,163,177,0.75); transition: all 0.35s ease;
}
.agent-step.active { border-color: rgba(99,102,241,0.55); background: rgba(99,102,241,0.08); color: white; }
.agent-step.done { border-color: rgba(16,185,129,0.45); background: rgba(16,185,129,0.07); color: #34d399; }
.agent-dot { width: 7px; height: 7px; border-radius: 50%; background: rgba(99,102,241,0.25); flex-shrink: 0; }
.agent-step.active .agent-dot { background: #6366f1; box-shadow: 0 0 6px rgba(99,102,241,0.8); animation: blink 1s ease-in-out infinite; }
.agent-step.done .agent-dot { background: #10b981; }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:0.3;} }
.tech-badge { background: rgba(30,33,50,0.7); border: 1px solid rgba(55,58,75,0.8); border-radius: 10px; padding: 9px 14px; margin: 4px 0; font-size: 12px; color: #9ca3af; display: flex; align-items: center; gap: 10px; }
.budget-card { background: rgba(22,26,42,0.9); border: 1px solid rgba(45,47,62,0.8); border-radius: 14px; padding: 20px 16px; text-align: center; }
.budget-amount { font-size: 1.3rem; font-weight: 700; color: white; }
.budget-label { font-size: 11px; color: rgba(160,163,177,0.65); margin-top: 3px; text-transform: uppercase; letter-spacing: 0.8px; }
.progress-container { background: rgba(45,47,62,0.5); border-radius: 10px; height: 5px; margin: 10px 0 4px; overflow: hidden; }
.progress-fill { height: 100%; border-radius: 10px; }
.weather-widget { background: linear-gradient(135deg, #1a2a4a, #1a3560); border: 1px solid rgba(59,130,246,0.25); border-radius: 14px; padding: 24px; text-align: center; color: white; }
.stat-card { background: rgba(22,26,42,0.8); border: 1px solid rgba(45,47,62,0.6); border-radius: 12px; padding: 16px; text-align: center; }
.stat-number { font-size: 1.8rem; font-weight: 800; color: #a78bfa; }
.stat-label { font-size: 11px; color: rgba(160,163,177,0.6); margin-top: 3px; }
.map-container { border-radius: 14px; overflow: hidden; border: 1px solid rgba(45,47,62,0.8); }
.stTabs [data-baseweb="tab-list"] { background: rgba(22,26,42,0.7) !important; border-radius: 12px !important; padding: 4px !important; border: 1px solid rgba(45,47,62,0.8) !important; gap: 2px !important; }
.stTabs [data-baseweb="tab"] { border-radius: 8px !important; color: rgba(160,163,177,0.75) !important; font-size: 13px !important; font-weight: 500 !important; padding: 8px 16px !important; }
.stTabs [aria-selected="true"] { background: rgba(99,102,241,0.18) !important; color: white !important; }
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ─── Weather helper ────────────────────────────────────────────
def get_weather(destination: str) -> dict:
    coords = {
        "japan": (35.6762, 139.6503), "tokyo": (35.6762, 139.6503),
        "paris": (48.8566, 2.3522),   "france": (48.8566, 2.3522),
        "dubai": (25.2048, 55.2708),  "uae": (25.2048, 55.2708),
        "bali": (-8.3405, 115.0919),  "indonesia": (-8.3405, 115.0919),
        "bangkok": (13.7563, 100.5018),"thailand": (13.7563, 100.5018),
        "singapore": (1.3521, 103.8198),
        "london": (51.5074, -0.1278), "rome": (41.9028, 12.4964),
        "italy": (41.9028, 12.4964),  "mumbai": (19.0760, 72.8777),
        "delhi": (28.6139, 77.2090),
    }
    lat, lon = coords.get(destination.lower().strip(), (28.6139, 77.2090))
    try:
        url = (f"https://api.open-meteo.com/v1/forecast"
               f"?latitude={lat}&longitude={lon}"
               f"&current=temperature_2m,weathercode,windspeed_10m,relative_humidity_2m"
               f"&timezone=auto")
        r = requests.get(url, timeout=5)
        curr = r.json().get("current", {})
        code = curr.get("weathercode", 0)
        emoji_map = {0:"☀️",1:"🌤️",2:"⛅",3:"☁️",45:"🌫️",51:"🌦️",61:"🌧️",71:"❄️",80:"🌧️",95:"⛈️"}
        return {"temp": round(curr.get("temperature_2m", 0)), "wind": round(curr.get("windspeed_10m", 0)), "humidity": curr.get("relative_humidity_2m", 0), "emoji": emoji_map.get(code, "🌡️"), "ok": True}
    except:
        return {"ok": False}


def get_map_embed(destination: str) -> str:
    encoded = destination.replace(" ", "+")
    return (f'<div class="map-container"><iframe width="100%" height="280" frameborder="0" style="border:0" '
            f'src="https://maps.google.com/maps?q={encoded}&output=embed&z=10" allowfullscreen></iframe></div>')


def get_price_prediction(user_input: str, parsed: dict) -> dict:
    """
    Safely loads XGBoost prediction in a try/except
    so any crash here never kills Streamlit.
    """
    try:
        from tools.price_predictor import predict_price, model_exists
        from agents.flight_agent import extract_cities
        if not model_exists():
            return {"available": False}
        origin_code, dest_code = extract_cities(user_input)
        return predict_price(
            origin=origin_code,
            destination=dest_code,
            currency=parsed.get("budget_currency", "INR"),
            trip_type=parsed.get("trip_type", "leisure")
        )
    except Exception as e:
        return {"available": False}


# ─── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:10px 0 18px;">
        <div style="font-size:2rem; margin-bottom:6px;">🌍</div>
        <div style="font-weight:700; font-size:15px; color:white;">AI Travel Planner</div>
        <div style="font-size:11px; color:rgba(160,163,177,0.5); margin-top:2px; letter-spacing:1px; text-transform:uppercase;">Multi-Agent System</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()
    st.markdown('<div style="font-size:11px;font-weight:600;color:rgba(160,163,177,0.55);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px;">User ID</div>', unsafe_allow_html=True)
    user_id = st.text_input("", value="traveller_user", label_visibility="collapsed")
    st.divider()
    st.markdown('<div style="font-size:11px;font-weight:600;color:rgba(160,163,177,0.55);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px;">Powered by</div>', unsafe_allow_html=True)
    for icon, name in [("🔗","LangGraph"),("⚡","Groq · LLaMA 3.3 70B"),("🐘","PostgreSQL"),("🔍","Tavily Search"),("✈️","AviationStack")]:
        st.markdown(f'<div class="tech-badge"><span style="font-size:15px">{icon}</span><span style="color:#d1d5db;font-weight:500">{name}</span></div>', unsafe_allow_html=True)
    st.divider()
    st.markdown('<div style="font-size:11px;font-weight:600;color:rgba(160,163,177,0.55);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px;">Agent Pipeline</div>', unsafe_allow_html=True)

    agents_info = [
        ("flight",    "Flight Agent",    "✈️"),
        ("hotel",     "Hotel Agent",     "🏨"),
        ("itinerary", "Itinerary Agent", "🗺️"),
        ("final",     "Final Agent",     "📋"),
    ]
    pipeline_placeholders = {}
    for key, label, icon in agents_info:
        pipeline_placeholders[key] = st.empty()
        pipeline_placeholders[key].markdown(f'<div class="agent-step"><div class="agent-dot"></div>{icon} {label}</div>', unsafe_allow_html=True)

    stats = get_user_stats(user_id)
    if stats["total_trips"] > 0:
        st.divider()
        st.markdown('<div style="font-size:11px;font-weight:600;color:rgba(160,163,177,0.55);letter-spacing:1.5px;text-transform:uppercase;margin-bottom:8px;">Your Stats</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{stats["total_trips"]}</div><div class="stat-label">Trips</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="stat-card"><div class="stat-number">{len(stats["destinations"])}</div><div class="stat-label">Places</div></div>', unsafe_allow_html=True)


# ─── Agent status ──────────────────────────────────────────────
def set_agent_status(key, label, icon, status):
    css = "active" if status == "active" else "done" if status == "done" else ""
    pipeline_placeholders[key].markdown(f'<div class="agent-step {css}"><div class="agent-dot"></div>{icon} {label}</div>', unsafe_allow_html=True)


# ─── LangGraph ─────────────────────────────────────────────────
def build_graph_with_updates():
    def flight_with_status(state):
        set_agent_status("flight","Flight Agent","✈️","active")
        result = flight_agent(state)
        set_agent_status("flight","Flight Agent","✈️","done")
        return result
    def hotel_with_status(state):
        set_agent_status("hotel","Hotel Agent","🏨","active")
        result = hotel_agent(state)
        set_agent_status("hotel","Hotel Agent","🏨","done")
        return result
    def itinerary_with_status(state):
        set_agent_status("itinerary","Itinerary Agent","🗺️","active")
        result = itinerary_agent(state)
        set_agent_status("itinerary","Itinerary Agent","🗺️","done")
        return result
    def final_with_status(state):
        set_agent_status("final","Final Agent","📋","active")
        result = final_agent(state)
        set_agent_status("final","Final Agent","📋","done")
        return result

    graph = StateGraph(TravelState)
    graph.add_node("flight_agent",    flight_with_status)
    graph.add_node("hotel_agent",     hotel_with_status)
    graph.add_node("itinerary_agent", itinerary_with_status)
    graph.add_node("final_agent",     final_with_status)
    graph.set_entry_point("flight_agent")
    graph.add_edge("flight_agent","hotel_agent")
    graph.add_edge("hotel_agent","itinerary_agent")
    graph.add_edge("itinerary_agent","final_agent")
    graph.add_edge("final_agent",END)
    return graph.compile()


def run_pipeline(user_query: str, user_id: str):
    parsed = parse_trip_query(user_query)
    breakdown = {}
    if parsed["budget_amount"] > 0:
        breakdown = solve_budget(
            total_budget=parsed["budget_amount"],
            currency=parsed["budget_currency"],
            duration_days=parsed["duration_days"],
            trip_type=parsed["trip_type"]
        )
        budget_context = format_budget_for_agent(breakdown)
    else:
        budget_context = "No specific budget — suggest reasonable options."

    enriched_query = format_enriched_query(user_query, parsed) + "\n" + budget_context
    app = build_graph_with_updates()
    initial_state: TravelState = {
        "user_query": enriched_query, "destination": parsed["destination"],
        "duration_days": parsed["duration_days"], "budget": parsed["budget_display"],
        "travel_dates": "", "flight_results": "", "hotel_results": "",
        "itinerary_results": "", "final_plan": ""
    }
    final_state = app.invoke(initial_state)
    plan = final_state["final_plan"]
    save_trip_plan(user_id=user_id, query=user_query, destination=parsed["destination"],
                   flight_results=final_state["flight_results"], hotel_results=final_state["hotel_results"],
                   itinerary_results=final_state["itinerary_results"], final_plan=plan)
    return plan, parsed, breakdown


# ═══════════════════════════════════════════════════════════════
# MAIN UI
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero-banner">
    <div class="hero-tag">✦ Multi-Agent AI System</div>
    <div class="hero-title">✈️ AI <span>Travel</span> Booking System</div>
    <div class="hero-subtitle">Four specialised agents work together — searching real flights, finding hotels, crafting your itinerary, and delivering the perfect trip plan.</div>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="section-label">🌏 Popular Destinations</div>', unsafe_allow_html=True)
destinations = [("🇯🇵","Tokyo","Japan"),("🇫🇷","Paris","France"),("🇹🇭","Bangkok","Thailand"),("🇮🇹","Rome","Italy"),("🇦🇪","Dubai","UAE")]
d_cols = st.columns(5)
for i, (flag, city, country) in enumerate(destinations):
    with d_cols[i]:
        st.markdown(f'<div class="dest-card"><div class="flag">{flag}</div><div class="city">{city}</div><div class="country">{country}</div></div>', unsafe_allow_html=True)
        if st.button("Plan trip", key=f"dest_{city}", use_container_width=True):
            st.session_state["trip_input"]    = f"Plan a 7 day trip to {city}, {country} under $2000"
            st.session_state["auto_generate"] = True

st.markdown('<div class="section-label">⚡ Quick Trips</div>', unsafe_allow_html=True)
quick_trips = [("🗾","7-day Japan under ₹2L from Mumbai"),("🗼","Paris trip for 5 days under $1500"),("🏙️","Dubai weekend trip under AED 3000"),("🌴","Bali backpacking 10 days under ₹80k")]
q_cols = st.columns(4)
for i, (emoji, trip) in enumerate(quick_trips):
    with q_cols[i]:
        if st.button(f"{emoji}  {trip}", key=f"quick_{i}", use_container_width=True):
            st.session_state["trip_input"]    = f"Plan a {trip}"
            st.session_state["auto_generate"] = True

st.markdown("<br>", unsafe_allow_html=True)
st.markdown('<div class="section-label">✍️ Describe Your Trip</div>', unsafe_allow_html=True)

user_input = st.text_area("", value=st.session_state.get("trip_input",""),
    placeholder="e.g. Plan a complete 7-day Japan trip including flights, hotels and sightseeing under ₹2 lakhs from Mumbai",
    height=110, label_visibility="collapsed", key="main_input")

st.markdown('<div class="gen-btn">', unsafe_allow_html=True)
generate = st.button("🚀  Generate My Travel Plan", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

if st.session_state.get("auto_generate") and st.session_state.get("trip_input"):
    generate   = True
    user_input = st.session_state["trip_input"]
    st.session_state["auto_generate"] = False

if generate and user_input.strip():
    for key, label, icon in agents_info:
        set_agent_status(key, label, icon, "pending")

    st.markdown("---")
    loader = st.empty()
    loader.markdown("""
    <div style="text-align:center; padding:28px; background:rgba(22,26,42,0.7);
         border-radius:16px; border:1px solid rgba(99,102,241,0.15); margin-bottom:16px;">
        <div style="font-size:2.2rem; margin-bottom:10px;">🤖</div>
        <div style="color:white; font-size:17px; font-weight:600; margin-bottom:6px;">Agents are working on your trip...</div>
        <div style="color:rgba(160,163,177,0.6); font-size:13px;">Searching flights &nbsp;·&nbsp; Finding hotels &nbsp;·&nbsp; Building itinerary</div>
    </div>""", unsafe_allow_html=True)

    plan, parsed, breakdown = None, {}, {}
    try:
        with st.spinner(""):
            plan, parsed, breakdown = run_pipeline(user_input.strip(), user_id)
        st.session_state["last_plan"]      = plan
        st.session_state["last_parsed"]    = parsed
        st.session_state["last_breakdown"] = breakdown
    except Exception as e:
        st.error(f"Something went wrong: {str(e)}")

    loader.empty()

    if st.session_state.get("last_plan"):
        plan      = st.session_state["last_plan"]
        parsed    = st.session_state["last_parsed"]
        breakdown = st.session_state.get("last_breakdown", {})
        dest      = parsed.get("destination", "your destination")
        days      = parsed.get("duration_days", 7)

        st.markdown(f"""
        <div style="background:rgba(16,185,129,0.1); border:1px solid rgba(16,185,129,0.3);
             border-radius:14px; padding:18px 22px; margin-bottom:20px;
             display:flex; align-items:center; gap:14px;">
            <div style="font-size:1.8rem;">✅</div>
            <div>
                <div style="color:#34d399; font-weight:700; font-size:15px;">Your {days}-day {dest} plan is ready!</div>
                <div style="color:rgba(160,163,177,0.75); font-size:12px; margin-top:3px;">
                    Budget: {parsed.get('budget_display','N/A')} &nbsp;·&nbsp;
                    Type: {parsed.get('trip_type','leisure').title()} &nbsp;·&nbsp;
                    From: {parsed.get('origin','N/A')}
                </div>
            </div>
        </div>""", unsafe_allow_html=True)

        tab1, tab2, tab3, tab4 = st.tabs(["📋  Full Plan","💰  Budget Breakdown","🌤️  Weather & Map","⬇️  Download"])

        # ── Tab 1: Full Plan ──────────────────────────────────
        with tab1:
            # XGBoost price prediction — safely wrapped
            prediction = get_price_prediction(user_input, parsed)
            if prediction.get("available"):
                st.markdown(f"""
                <div style="background:rgba(22,26,42,0.8);
                     border:1px solid {prediction['color']}40;
                     border-left:4px solid {prediction['color']};
                     border-radius:12px; padding:16px 20px; margin-bottom:16px;
                     display:flex; align-items:center; gap:16px;">
                    <div style="font-size:2rem;">{prediction['emoji']}</div>
                    <div>
                        <div style="color:white; font-weight:700; font-size:14px;">ML Price Prediction</div>
                        <div style="color:{prediction['color']}; font-size:13px; margin-top:3px;">{prediction['message']}</div>
                        <div style="color:rgba(160,163,177,0.7); font-size:12px; margin-top:4px;">{prediction['advice']}</div>
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown(plan)

        # ── Tab 2: Budget Breakdown ───────────────────────────
        with tab2:
            if breakdown and breakdown.get("total", 0) > 0:
                c  = breakdown.get("currency","")
                total = breakdown.get("total", 0)
                st.markdown(f"""
                <div style="text-align:center; margin-bottom:24px; padding:20px;
                     background:rgba(22,26,42,0.6); border-radius:14px; border:1px solid rgba(45,47,62,0.8);">
                    <div style="font-size:2rem; font-weight:800; color:white;">{total:,} {c}</div>
                    <div style="color:rgba(160,163,177,0.65); font-size:13px; margin-top:4px;">Total budget · {days} days</div>
                </div>""", unsafe_allow_html=True)

                items = [
                    ("✈️","Flights",    breakdown.get("flights",0),    "#6366f1","#4338ca"),
                    ("🏨","Hotels",     breakdown.get("hotels",0),     "#3b82f6","#1d4ed8"),
                    ("🍜","Food",       breakdown.get("food",0),       "#10b981","#047857"),
                    ("🎯","Activities", breakdown.get("activities",0), "#f59e0b","#b45309"),
                    ("🛡️","Contingency",breakdown.get("contingency",0),"#ec4899","#be185d"),
                ]
                b_cols = st.columns(5)
                for i, (icon, label, amount, color, dark) in enumerate(items):
                    pct = round(amount / total * 100) if total > 0 else 0
                    with b_cols[i]:
                        st.markdown(f"""
                        <div class="budget-card">
                            <div style="font-size:1.5rem; margin-bottom:8px;">{icon}</div>
                            <div class="budget-amount">{amount:,}</div>
                            <div style="font-size:11px;color:rgba(160,163,177,0.55);margin:2px 0;">{c}</div>
                            <div class="budget-label">{label}</div>
                            <div class="progress-container"><div class="progress-fill" style="width:{pct}%;background:linear-gradient(90deg,{dark},{color});"></div></div>
                            <div style="font-size:12px;color:{color};font-weight:600;">{pct}%</div>
                        </div>""", unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-label">📅 Daily Estimates</div>', unsafe_allow_html=True)
                e1, e2 = st.columns(2)
                with e1:
                    st.markdown(f"""
                    <div class="budget-card" style="padding:22px;">
                        <div style="color:rgba(160,163,177,0.6);font-size:12px;margin-bottom:8px;">🏨 Hotel per night</div>
                        <div style="font-size:1.6rem;font-weight:700;color:white;">{breakdown.get('hotels_per_night',0):,} {c}</div>
                    </div>""", unsafe_allow_html=True)
                with e2:
                    st.markdown(f"""
                    <div class="budget-card" style="padding:22px;">
                        <div style="color:rgba(160,163,177,0.6);font-size:12px;margin-bottom:8px;">🍜 Food per day</div>
                        <div style="font-size:1.6rem;font-weight:700;color:white;">{breakdown.get('food_per_day',0):,} {c}</div>
                    </div>""", unsafe_allow_html=True)

                # Budget health tracker
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-label">🚦 Budget Health</div>', unsafe_allow_html=True)
                alerts = track_full_trip(breakdown, plan)
                for alert in alerts:
                    color  = alert["color"]
                    pct    = alert["pct"]
                    label  = alert["category"]
                    amount = alert["budget"]
                    curr   = alert["currency"]
                    msg    = alert["message"]
                    st.markdown(f"""
                    <div style="background:rgba(22,26,42,0.8); border:1px solid {color}40;
                         border-left:3px solid {color}; border-radius:10px;
                         padding:14px 18px; margin-bottom:8px;">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                            <span style="color:white; font-weight:600; font-size:13px;">{label}</span>
                            <span style="color:{color}; font-weight:700; font-size:13px;">{pct}% used</span>
                        </div>
                        <div style="background:rgba(45,47,62,0.6); border-radius:6px; height:6px; overflow:hidden; margin-bottom:8px;">
                            <div style="width:{min(pct,100)}%; height:100%; background:{color}; border-radius:6px;"></div>
                        </div>
                        <div style="color:rgba(160,163,177,0.7); font-size:12px;">{msg} &nbsp;·&nbsp; {amount:,} {curr} allocated</div>
                    </div>""", unsafe_allow_html=True)
            else:
                st.info("No budget data — try a query with a specific budget like 'under ₹2 lakhs'.")

        # ── Tab 3: Weather & Map ──────────────────────────────
        with tab3:
            w_col, m_col = st.columns([1, 2])
            with w_col:
                st.markdown('<div class="section-label">🌤️ Current Weather</div>', unsafe_allow_html=True)
                weather = get_weather(dest.lower())
                if weather.get("ok"):
                    st.markdown(f"""
                    <div class="weather-widget">
                        <div style="font-size:3rem; margin-bottom:8px;">{weather['emoji']}</div>
                        <div style="font-size:2.4rem; font-weight:800; color:white;">{weather['temp']}°C</div>
                        <div style="color:rgba(160,163,177,0.75); font-size:13px; margin-top:4px;">{dest}</div>
                        <div style="margin-top:18px; display:flex; justify-content:space-around; gap:10px;">
                            <div style="text-align:center;">
                                <div style="color:rgba(160,163,177,0.55);font-size:10px;letter-spacing:1px;">WIND</div>
                                <div style="color:white;font-weight:600;font-size:14px;">{weather['wind']} km/h</div>
                            </div>
                            <div style="text-align:center;">
                                <div style="color:rgba(160,163,177,0.55);font-size:10px;letter-spacing:1px;">HUMIDITY</div>
                                <div style="color:white;font-weight:600;font-size:14px;">{weather['humidity']}%</div>
                            </div>
                        </div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.info("Weather unavailable.")
            with m_col:
                st.markdown('<div class="section-label">🗺️ Destination Map</div>', unsafe_allow_html=True)
                st.markdown(get_map_embed(dest), unsafe_allow_html=True)

        # ── Tab 4: Download ───────────────────────────────────
        with tab4:
            st.markdown("""
            <div style="text-align:center; padding:28px 0 16px;">
                <div style="font-size:2.5rem; margin-bottom:10px;">📄</div>
                <div style="color:white; font-size:17px; font-weight:600; margin-bottom:6px;">Download your travel plan</div>
                <div style="color:rgba(160,163,177,0.6); font-size:13px;">Save as a text file to read offline</div>
            </div>""", unsafe_allow_html=True)
            dl1, dl2, dl3 = st.columns([1,2,1])
            with dl2:
                st.download_button(
                    label="⬇️  Download Travel Plan (.txt)",
                    data=plan,
                    file_name=f"{dest.lower().replace(' ','_')}_travel_plan.txt",
                    mime="text/plain", use_container_width=True)

elif generate and not user_input.strip():
    st.warning("Please describe your trip first.")


# ── Trip History ───────────────────────────────────────────────
st.markdown("---")
st.markdown('<div class="section-label">📚 Your Trip History</div>', unsafe_allow_html=True)
trips = get_user_trips(user_id)

if not trips:
    st.markdown("""
    <div style="text-align:center; padding:36px; background:rgba(20,23,38,0.5);
         border-radius:16px; border:1px dashed rgba(99,102,241,0.2);">
        <div style="font-size:2.2rem; margin-bottom:10px;">🗺️</div>
        <div style="color:rgba(160,163,177,0.75); font-size:14px; font-weight:500;">No trips yet</div>
        <div style="color:rgba(160,163,177,0.45); font-size:12px; margin-top:4px;">Generate your first travel plan above</div>
    </div>""", unsafe_allow_html=True)
else:
    for trip in trips:
        st.markdown(f"""
        <div style="background:rgba(20,23,38,0.7); border:1px solid rgba(45,47,62,0.7);
             border-radius:12px; padding:16px 20px; margin-bottom:8px;">
            <div style="color:white; font-weight:600; font-size:14px;">{trip['destination']}</div>
            <div style="color:rgba(160,163,177,0.55); font-size:12px; margin-top:3px;">
                {trip['created_at']} &nbsp;·&nbsp; {trip['query']}
            </div>
        </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns([3,1])
        with col1:
            show_key = f"show_{trip['id']}"
            if show_key not in st.session_state:
                st.session_state[show_key] = False
            if st.button("View Plan", key=f"view_{trip['id']}"):
                st.session_state[show_key] = not st.session_state[show_key]
        with col2:
            st.download_button(
                label="Download",
                data=trip["final_plan"],
                file_name=f"trip_{trip['id']}_{trip['destination'].lower().replace(' ','_')}.txt",
                mime="text/plain", key=f"dl_{trip['id']}")

        if st.session_state.get(f"show_{trip['id']}"):
            st.markdown(trip["final_plan"])
            st.markdown("---")
