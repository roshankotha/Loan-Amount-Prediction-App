from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Any, Dict, Optional
import sys, os, json, uuid, datetime

from sqlalchemy import create_engine, text

sys.path.append(os.path.dirname(__file__))
from backend.orchestrator import chat_turn
from backend.es_client import get_es

app = FastAPI(title="IIT Chatbot API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── PostgreSQL feedback store ──
DATABASE_URL = os.getenv("DATABASE_URL", "")
_engine = None

def get_engine():
    global _engine
    if _engine is None and DATABASE_URL:
        # Render provides postgres:// URLs; SQLAlchemy 2.x needs postgresql://
        url = DATABASE_URL.replace("postgres://", "postgresql://", 1)
        _engine = create_engine(url, pool_pre_ping=True)
        with _engine.connect() as conn:
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS feedback (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL,
                    conversation_id TEXT NOT NULL,
                    message_id TEXT NOT NULL,
                    vote TEXT NOT NULL,
                    comment TEXT DEFAULT ''
                )
            """))
            conn.commit()
    return _engine


# ─────────────────────────────────────────
# Schemas
# ─────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str
    memory: Optional[Dict[str, Any]] = {}
    conversation_id: Optional[str] = None

class FeedbackRequest(BaseModel):
    conversation_id: str
    message_id: str
    vote: str          # "up" or "down"
    comment: Optional[str] = ""


# ─────────────────────────────────────────
# POST /chat  — main chat endpoint
# ─────────────────────────────────────────

@app.post("/api/chat")
def chat(req: ChatRequest):
    conversation_id = req.conversation_id or str(uuid.uuid4())
    result = chat_turn(req.query, memory=req.memory)
    return {
        **result,
        "conversation_id": conversation_id,
    }


# ─────────────────────────────────────────
# POST /chat/stream  — SSE streaming (typing effect)
# ─────────────────────────────────────────

@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    """
    Streams the answer word by word so the UI shows
    a ChatGPT-like typing effect.
    """
    conversation_id = req.conversation_id or str(uuid.uuid4())
    result = chat_turn(req.query, memory=req.memory)
    answer = result.get("answer_markdown", "")

    def event_stream():
        # Stream word by word
        words = answer.split(" ")
        for i, word in enumerate(words):
            chunk = word + (" " if i < len(words) - 1 else "")
            data = json.dumps({"token": chunk})
            yield f"data: {data}\n\n"

        # Send final metadata after streaming
        meta = json.dumps({
            "done": True,
            "conversation_id": conversation_id,
            "mode": result.get("mode"),
            "topic": result.get("topic"),
            "memory": result.get("memory", {}),
        })
        yield f"data: {meta}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ─────────────────────────────────────────
# POST /feedback  — save 👍/👎 votes
# ─────────────────────────────────────────

@app.post("/api/feedback")
def feedback(req: FeedbackRequest):
    if req.vote not in {"up", "down"}:
        return {"error": "vote must be 'up' or 'down'"}

    entry = {
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "conversation_id": req.conversation_id,
        "message_id": req.message_id,
        "vote": req.vote,
        "comment": req.comment or "",
    }

    engine = get_engine()
    if engine:
        try:
            with engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO feedback (timestamp, conversation_id, message_id, vote, comment)
                    VALUES (:timestamp, :conversation_id, :message_id, :vote, :comment)
                """), entry)
                conn.commit()
        except Exception as e:
            print(f"Warning: could not write feedback to DB: {e}")
    else:
        print("Warning: DATABASE_URL not set — feedback not persisted")

    return {"status": "ok", "saved": entry}


# ─────────────────────────────────────────
# GET /feedback  — view all feedback
# ─────────────────────────────────────────

@app.get("/api/feedback")
def get_feedback():
    engine = get_engine()
    if not engine:
        return []
    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT timestamp, conversation_id, message_id, vote, comment FROM feedback ORDER BY timestamp DESC"
        )).mappings().all()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────
# GET /health  — check API + Elasticsearch
# ─────────────────────────────────────────

@app.get("/api/health")
def health():
    es_status = "unknown"
    index_status = "unknown"
    doc_count = 0

    try:
        es = get_es()
        if es.ping():
            es_status = "ok"
            index_name = os.getenv("ES_INDEX", "iit_policy_chunks")
            if es.indices.exists(index=index_name):
                index_status = "ok"
                count = es.count(index=index_name)
                doc_count = count.get("count", 0)
            else:
                index_status = "missing"
        else:
            es_status = "unreachable"
    except Exception as e:
        es_status = f"error: {str(e)}"

    all_ok = es_status == "ok" and index_status == "ok" and doc_count > 0

    return {
        "status": "ok" if all_ok else "degraded",
        "elasticsearch": es_status,
        "index": index_status,
        "document_count": doc_count,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }


# ─────────────────────────────────────────
# GET /  — root info
# ─────────────────────────────────────────

@app.get("/")
def root():
    return {
        "name": "IIT International Student Chatbot API",
        "version": "1.0.0",
        "endpoints": [
            "POST /api/chat",
            "POST /api/chat/stream",
            "POST /api/feedback",
            "GET  /api/feedback",
            "GET  /api/health",
        ],
    }
