from fastapi import FastAPI
from pydantic import BaseModel

from otel import setup_tracing, setup_metrics, get_tracer
from agent import answer_with_agent
from schemas import QAResponse


class QARequest(BaseModel):
    query: str


app = FastAPI(title="agentic-doc-qa-automation", version="0.1.0")
tracer = None


@app.on_event("startup")
def startup():
    global tracer
    setup_tracing()
    setup_metrics()
    tracer = get_tracer()
    

@app.get("/health")
def health():
    return {"ok": True}


@app.post("/qa", response_model=QAResponse)
def qa(body: QARequest):
    with tracer.start_as_current_span("qa"):
        resp = answer_with_agent(body.query)
    return resp
