"""
app.py - Phase 8: the pre-task warning as a small web service (FastAPI).

Runs fully on our own server: the search models are open-weight and run on CPU, and the
labels come from the saved file data/llm_predictions.csv, so no GPU is needed.

Run:   uvicorn app:app --port 8000
Open:  http://localhost:8000        the demo page (frontend/index.html)
       http://localhost:8000/docs   the API, with a "Try it out" button

Endpoints:
  POST /warn                 {"query": "planned work in one sentence"} -> 3 past accidents + controls
  GET  /record/{record_id}   one full report with its labels
  GET  /examples             example searches shown on the demo page
  GET  /health               is the service ready
"""

import os
import threading
from contextlib import asynccontextmanager

os.environ.setdefault("USE_TF", "0")   # PyTorch only (see retrieve.py)

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from retrieve import EMBED_MODEL, RERANK_MODEL, Retriever, find_similar, load_records

# Example searches for the demo page. Picked from typical road, bridge and building work, and
# checked to have close matches (re-ranker score above 0.6 for the closest report).
EXAMPLES = [
    "Working in a trench to connect a sewer pipe",
    "Lifting steel beams with a mobile crane",
    "Road crew working behind a reversing dump truck",
    "Erecting and dismantling a steel scaffold on a building facade",
    "Working from a ladder to fix gutters",
    "Replacing an electrical panel in a building",
]

state = {}
answers = {}   # search -> warning. A search takes about 5 s on CPU, so each one is done only once.


def answer(query):
    key = " ".join(query.lower().split())
    if key not in answers:
        answers[key] = find_similar(query, state["retriever"])
    return answers[key]


def prepare_examples():
    for query in EXAMPLES:
        answer(query)


@asynccontextmanager
async def lifespan(app):
    # Load the records and the models once, at start-up (about 30 seconds on CPU), then work out
    # the example searches in the background so clicking one answers at once.
    state["retriever"] = Retriever(load_records())
    threading.Thread(target=prepare_examples, daemon=True).start()
    yield
    state.clear()


app = FastAPI(
    title="Pre-task warning from past accident reports",
    description="Type tomorrow's planned work; get the 3 most similar past accidents (OSHA 2015-2017), "
                "quoted with record IDs, and the controls those reports say were missing.",
    lifespan=lifespan,
)


class WarnRequest(BaseModel):
    query: str = Field(..., min_length=5, max_length=300,
                       examples=["Working in a trench to connect a sewer pipe"])


@app.get("/health")
def health():
    retriever = state.get("retriever")
    return {
        "status": "ok" if retriever else "loading",
        "records": len(retriever.ids) if retriever else 0,
        "embedding_model": EMBED_MODEL,
        "reranker": RERANK_MODEL,
    }


@app.post("/warn")
def warn(request: WarnRequest):
    query = request.query.strip()
    if len(query.split()) < 2:
        raise HTTPException(status_code=422, detail="Describe the planned work in a few words.")
    return answer(query)


@app.get("/examples")
def examples():
    return EXAMPLES


@app.get("/record/{record_id}")
def record(record_id: str):
    retriever = state["retriever"]
    record_id = record_id.strip().upper()
    if record_id not in retriever.ids:
        raise HTTPException(status_code=404, detail=f"No record {record_id}")
    r = retriever.records.loc[retriever.ids.index(record_id)]
    return {key: str(r[key]) for key in ["record_id", "narrative", "cause", "activity", "equipment",
                                          "missing_control", "control_evidence"]}


FRONTEND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend", "index.html")


@app.get("/", response_class=HTMLResponse)
def page():
    with open(FRONTEND, encoding="utf-8") as f:
        return f.read()
