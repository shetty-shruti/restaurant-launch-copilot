"""FastAPI entry point. Run with: make api  (or: uvicorn app.main:app --reload)"""

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.schemas import AskRequest, AskResponse
from rag import chain

app = FastAPI(title="Restaurant Launch Copilot", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    """The agent (agent/api.py) or the plain retrieve-then-answer chain (rag/chain.py):
    the request's `mode`, else ANSWER_MODE in .env. Both return the same AskResponse."""
    mode = req.mode or get_settings().answer_mode
    if mode not in ("agent", "rag"):
        raise HTTPException(
            status_code=500, detail=f"ANSWER_MODE must be agent or rag, not {mode!r}"
        )
    try:
        if mode == "agent":
            from agent import api as agent_api  # LangGraph loads only when the agent is used

            return agent_api.answer(req)
        response = chain.answer(req)
        response.mode = "rag"
        return response
    except RuntimeError as exc:  # e.g. the model declined, or a missing API key
        raise HTTPException(status_code=502, detail=str(exc)) from exc
