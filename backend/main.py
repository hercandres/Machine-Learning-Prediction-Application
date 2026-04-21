from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from model import (
    main,
    predict_match,
    predict_team_strength,
    get_all_teams,
    get_h2h_summary,
    extract_teams,
    conversation_memory,
)
 
app = FastAPI()
 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
 
 
@app.on_event("startup")
def startup():
    main()
 
 
class ChatRequest(BaseModel):
    message: str
 
 
# =========================
# BASIC ENDPOINTS
# =========================
 
@app.get("/")
def root():
    return {"status": "AI Football Assistant Running"}
 
 
@app.get("/teams")
def teams():
    return get_all_teams()
 
 
@app.get("/predict")
def predict(home: str, away: str):
    return predict_match(home, away)
 
 
@app.get("/team")
def team(team: str):
    return predict_team_strength(team)
 
 
@app.get("/h2h")
def h2h(home: str, away: str, window: int = 5):
    """Return head-to-head history for two teams."""
    return get_h2h_summary(home, away, window=window)
 
 
# =========================
# CONVERSATIONAL CHAT
# =========================
 
@app.post("/chat")
def chat(req: ChatRequest):
    msg        = req.message.lower()
    all_teams  = get_all_teams()
    found      = extract_teams(msg, all_teams)
 
    # ── Match prediction ───────────────────────────────────────────────────────
    if any(w in msg for w in ["predict", "vs", "against", "who wins", "match"]):
        if len(found) >= 2:
            home, away = found[0], found[1]
            result = predict_match(home, away)
            conversation_memory["last_match"] = (home, away)
            return {
                "type":  "prediction",
                "reply": f"{home} vs {away}",
                "data":  result,
            }
        return {"reply": "I couldn't find two teams in your message."}
 
    # ── Head-to-head ───────────────────────────────────────────────────────────
    if any(w in msg for w in ["h2h", "head to head", "history", "record", "last meetings"]):
        if len(found) >= 2:
            home, away = found[0], found[1]
            result = get_h2h_summary(home, away, window=5)
            conversation_memory["last_match"] = (home, away)
            return {
                "type":  "h2h",
                "reply": f"Head-to-head: {home} vs {away}",
                "data":  result,
                "home":  home,
                "away":  away,
            }
        return {"reply": "I need two team names for a head-to-head lookup."}
 
    # ── Team strength ──────────────────────────────────────────────────────────
    if any(w in msg for w in ["strength", "good", "form", "rating", "stats"]):
        if len(found) >= 1:
            result = predict_team_strength(found[0])
            return {
                "type":  "team_strength",
                "reply": f"Analysis for {found[0]}",
                "data":  result,
            }
 
    # ── Follow-up / repeat ─────────────────────────────────────────────────────
    if "again" in msg or "repeat" in msg:
        if "last_match" in conversation_memory:
            home, away = conversation_memory["last_match"]
            result = predict_match(home, away)
            return {
                "type":  "repeat",
                "reply": f"Again: {home} vs {away}",
                "data":  result,
            }
        return {"reply": "No previous match found."}
 
    # ── Default ────────────────────────────────────────────────────────────────
    return {
        "type":  "chat",
        "reply": (
            "I can help you with:\n"
            "- Match predictions (e.g. 'Arsenal vs Chelsea')\n"
            "- Head-to-head history (e.g. 'Arsenal vs Chelsea h2h')\n"
            "- Team strength (e.g. 'How good is Liverpool?')"
        ),
    }