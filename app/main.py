"""FastAPI entry point. Run with: make api  (or: uvicorn app.main:app --reload)"""

from fastapi import FastAPI, HTTPException

from app.schemas import AskRequest, AskResponse
from rag import chain

app = FastAPI(title="Restaurant Launch Copilot", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    # Week 1: the retrieve-then-answer chain. Week 4 swaps in agent.graph.run().
    try:
        return chain.answer(req)
    except RuntimeError as exc:  # e.g. the model declined, or a missing API key
        raise HTTPException(status_code=502, detail=str(exc)) from exc
