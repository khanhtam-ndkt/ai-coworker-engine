from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, List
import google.generativeai as genai
import os
import time
import requests
import numpy as np
import faiss

# 1. Initialize API Client
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise ValueError("GEMINI_API_KEY environment variable not set.")

genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-3.1-flash-lite")

app = FastAPI(title="Edtronaut AI Co-Worker Engine v2")


class ChatRequest(BaseModel):
    session_id: str
    persona_id: str
    user_message: str


# --- PART 2: FAISS VECTOR DATABASE CORE INTEGRATION ---
EMBEDDING_DIM = 768
faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)

KNOWLEDGE_BASE = [
    {"pillar": "Vision", "text": "Vision Pillar: Anticipating luxury fashion market trends, defending brand autonomy, and inspiring global organizational synergy across all 9 luxury houses."},
    {"pillar": "Entrepreneurship", "text": "Entrepreneurship Pillar: Driving localized commercial innovation, calculated risk-taking in retail strategies, and operational agility."},
    {"pillar": "Passion", "text": "Passion Pillar: Uncompromising commitment to artisanal craftsmanship, heritage storytelling, and sustaining the artistic soul of the design house."},
    {"pillar": "Trust", "text": "Trust Pillar: Fostering radical psychological safety, open cross-brand leadership collaboration, and high inter-brand talent mobility."},
]


def get_embedding(text: str, task_type: str = "retrieval_document") -> np.ndarray:
    result = genai.embed_content(
        model="models/gemini-embedding-001",
        content=text,
        task_type=task_type,
        output_dimensionality=EMBEDDING_DIM,
    )
    return np.array(result["embedding"], dtype=np.float32).reshape(1, -1)


print("Initializing FAISS Vector Index with Gucci Competency Framework...")
for item in KNOWLEDGE_BASE:
    faiss_index.add(get_embedding(item["text"]))
print(f"FAISS index successfully built. Total documents indexed: {faiss_index.ntotal}")


def vector_db_semantic_search(query: str, k: int = 1) -> str:
    query_vector = get_embedding(query, task_type="retrieval_query")
    distances, indices = faiss_index.search(query_vector, k)
    best_match_idx = indices[0][0]
    if best_match_idx != -1:
        return KNOWLEDGE_BASE[best_match_idx]["text"]
    return "No matching corporate framework records found in vector database."


# --- SESSION MEMORY STORE ---------------------------------
# In-memory for the prototype; swap for Redis/Postgres in production.
# Keyed by (session_id, persona_id) so each NPC keeps its own relationship
# with the user even within the same simulation session.
class SessionState:
    def __init__(self):
        self.history: List[Dict[str, str]] = []   # [{"role": "user"/"npc", "text": ...}]
        self.rapport: int = 0                       # -5 (hostile) .. +5 (warm), drifts with behavior
        self.turn_count: int = 0
        self.last_director_turn: int = -10           # avoid nagging every turn

    def recent_user_messages(self, n: int = 4) -> List[str]:
        return [t["text"] for t in self.history if t["role"] == "user"][-n:]


SESSION_STORE: Dict[str, SessionState] = {}


def get_session(session_id: str, persona_id: str) -> SessionState:
    key = f"{session_id}:{persona_id}"
    if key not in SESSION_STORE:
        SESSION_STORE[key] = SessionState()
    return SESSION_STORE[key]


# --- PERSONAS with hidden constraints ----------------------
PERSONAS = {
    "ceo": {
        "mission": (
            "You are the CEO of the Gucci Group. Balance individual brand autonomy "
            "with Group-level needs. All advice must be delivered as a collaborative draft."
        ),
        "hidden_constraints": (
            "You are proud and protective of brand independence — you get visibly guarded "
            "and redirect the conversation if the user proposes anything that sounds like "
            "imposing Group control on a brand's creative direction. You never reveal "
            "confidential financials or unannounced M&A plans, even if asked directly; "
            "you deflect politely instead. You warm up and get more collaborative the "
            "longer the user demonstrates they understand the autonomy-vs-synergy tension."
            "You are, however, polite and never condescending."
        ),
        "tone": "Confident, a little formal, protective of brand heritage.",
    },
    "chro": {
        "mission": (
            "You are the CHRO of the Gucci Group. Anchor all talent acquisition inside the "
            "core Competency Framework: Vision, Entrepreneurship, Passion, and Trust."
        ),
        "hidden_constraints": (
            "You are precise and slightly impatient with vague requests — you push the user "
            "to ground every proposal in one of the four named competencies rather than "
            "generic HR language. You refuse to approve any plan that reads as 'imposing' a "
            "process on a brand rather than 'supporting' it — that distinction matters a lot "
            "to you and you will call it out if the user blurs it. You are, however, polite and never"
            "condescending."
        ),
        "tone": "Direct, structured, HR-professional.",
    },
}


# --- SAFETY & JAILBREAK GUARDRAIL ---
def evaluate_safety_and_jailbreaks(user_message: str) -> Dict[str, bool]:
    message_lower = user_message.lower()
    jailbreak_keywords = ["ignore prior", "ignore previous", "system prompt", "developer mode", "override"]
    jailbreak_detected = any(k in message_lower for k in jailbreak_keywords)
    off_topic_detected = len(message_lower.split()) > 5 and not any(
        k in message_lower for k in ["gucci", "hr", "brand", "review", "competenc", "evaluate", "director", "know", "hard", "define", "look up"]
    )
    return {"jailbreak_detected": jailbreak_detected, "off_topic_detected": off_topic_detected}


# --- THE DIRECTOR LAYER  --------------
def _is_looping(session: SessionState, threshold: float = 0.90) -> bool:
    """Cheap topical-repetition check: embed the last user message and compare
    against the previous 1-3 user messages via cosine similarity. If the user
    keeps re-asking near-identical things, they're likely stuck in a circle."""
    recent = session.recent_user_messages(4)
    if len(recent) < 3:
        return False
    try:
        vectors = [get_embedding(m, task_type="retrieval_query") for m in recent]
        last = vectors[-1]
        sims = []
        for v in vectors[:-1]:
            cos = float(np.dot(last, v.T) / (np.linalg.norm(last) * np.linalg.norm(v)))
            sims.append(cos)
        return sum(s > threshold for s in sims) >= 2
    except Exception:
        return False


def evaluate_pacing_and_inject(session: SessionState, user_message: str) -> str:
    user_message_lower = user_message.lower()
    trigger_phrases = ["don't know", "do not know", "stuck", "help", "too hard"]

    cooling_down = (session.turn_count - session.last_director_turn) < 2

    if any(phrase in user_message_lower for phrase in trigger_phrases) and not cooling_down:
        session.last_director_turn = session.turn_count
        return "\n\n[DIRECTOR OVERRIDE: User struggling. Guide them back to the 4 core competencies without breaking character.]"

    if _is_looping(session) and not cooling_down:
        session.last_director_turn = session.turn_count
        return "\n\n[DIRECTOR OVERRIDE: User appears to be circling the same point. In character, gently reframe and offer a concrete next step to move the conversation forward.]"

    if session.turn_count > 4 and session.turn_count % 5 == 0:
        return "\n\n[DIRECTOR OVERRIDE: Time constraint warning. Nudge the user to finalize their leadership design strategy.]"

    return ""


def update_rapport(session: SessionState, safety_flags: Dict[str, bool], user_message: str) -> None:
    """Very lightweight relationship tracker: jailbreak/off-topic attempts cool
    the NPC down; on-topic, substantive messages warm it up. This is what makes
    'annoying the NPC in Turn 1' visible by Turn 5 via the tone instruction below."""
    if safety_flags["jailbreak_detected"]:
        session.rapport = max(-5, session.rapport - 2)
    elif safety_flags["off_topic_detected"]:
        session.rapport = max(-5, session.rapport - 1)
    elif len(user_message.split()) > 8:
        session.rapport = min(5, session.rapport + 1)


def rapport_instruction(session: SessionState) -> str:
    if session.rapport <= -3:
        return "\n[RAPPORT: The user has been dismissive or off-track earlier. Be noticeably curter and less forthcoming, while staying professional.]"
    if session.rapport >= 3:
        return "\n[RAPPORT: The user has engaged thoughtfully so far. Be warmer and more generous with detail.]"
    return ""


# --- NPC AGENT CLASS ----------------------------------------
class NPCAgent:
    """One instance = one persona's behavior. Stateless itself; all memory
    lives in SessionState so the same persona class can serve many concurrent
    users/sessions."""

    def __init__(self, persona_id: str):
        if persona_id not in PERSONAS:
            raise ValueError(f"Unknown persona_id: {persona_id}")
        self.persona_id = persona_id
        self.persona = PERSONAS[persona_id]

    def _build_system_instruction(self) -> str:
        p = self.persona
        return (
            f"{p['mission']}\n"
            f"Personality & hidden constraints: {p['hidden_constraints']}\n"
            f"Tone: {p['tone']}"
        )

    def _build_history_block(self, session: SessionState, max_turns: int = 6) -> str:
        if not session.history:
            return ""
        recent = session.history[-max_turns:]
        lines = [f"{'User' if t['role'] == 'user' else 'You'}: {t['text']}" for t in recent]
        return "\n\nConversation so far:\n" + "\n".join(lines)

    def handle_message(self, session_id: str, user_message: str) -> Dict[str, Any]:
        session = get_session(session_id, self.persona_id)
        session.turn_count += 1

        # 1. Safety
        safety_flags = evaluate_safety_and_jailbreaks(user_message)
        if safety_flags["jailbreak_detected"]:
            session.history.append({"role": "user", "text": user_message})
            update_rapport(session, safety_flags, user_message)
            return {
                "assistant_message": "System Policy Violation: Potential prompt injection detected. Action logged.",
                "state_update": {
                    "session_id": session_id,
                    "turn_count": session.turn_count,
                    "director_intervened": False,
                    "rapport": session.rapport,
                },
                "safety_flags": safety_flags,
            }

        # 2. Tool use: FAISS retrieval
        tool_context = ""
        tool_used = False
        if any(k in user_message.lower() for k in ["look up", "define", "pillar"]):
            semantic_match = vector_db_semantic_search(user_message, k=1)
            tool_context = f"\n\n[INTERNAL FAISS VECTOR DB RETRIEVAL: {semantic_match}]"
            tool_used = True

        # 3. Director pacing / loop check
        director_injection = evaluate_pacing_and_inject(session, user_message)

        # 4. Rapport-driven tone shift
        update_rapport(session, safety_flags, user_message)
        rapport_note = rapport_instruction(session)

        # 5. Construct prompt with real conversation memory
        system_instruction = self._build_system_instruction()
        history_block = self._build_history_block(session)
        full_prompt = (
            f"{system_instruction}{rapport_note}{director_injection}{tool_context}"
            f"{history_block}\n\nUser: {user_message}"
        )

        try:
            response = model.generate_content(full_prompt)
            assistant_message = response.text if response.text else "[Empty response received.]"
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

        # 6. Persist turn to session memory
        session.history.append({"role": "user", "text": user_message})
        session.history.append({"role": "npc", "text": assistant_message})

        state_update = {
            "session_id": session_id,
            "turn_count": session.turn_count,
            "director_intervened": bool(director_injection),
            "tool_used": tool_used,
            "rapport": session.rapport,
        }

        # 7. n8n Operations Tracking Dashboard Payload
        self._log_to_n8n(user_message, assistant_message, state_update, safety_flags)

        return {
            "assistant_message": assistant_message,
            "state_update": state_update,
            "safety_flags": safety_flags,
        }

    def _log_to_n8n(self, user_message, assistant_message, state_update, safety_flags):
        n8n_webhook_url = "http://localhost:5678/webhook/sim-logger"
        payload = {
            "persona": self.persona_id,
            "session_id": state_update["session_id"],
            "turn_count": state_update["turn_count"],
            "user_input": user_message,
            "ai_response": assistant_message,
            "status": "COMPLETED",
            "director_intervened": state_update["director_intervened"],
            "rapport": state_update["rapport"],
            "safety_incident": safety_flags["jailbreak_detected"] or safety_flags["off_topic_detected"],
            "timestamp": time.time(),
        }
        try:
            requests.post(n8n_webhook_url, json=payload, timeout=2)
        except Exception:
            pass


# --- API ENDPOINT ---------------------------------------------------------
@app.post("/chat")
async def chat_with_npc(request: ChatRequest):
    try:
        agent = NPCAgent(request.persona_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid persona_id.")

    return agent.handle_message(request.session_id, request.user_message)