from typing import Dict, Any, List

import requests

from config import LLM_API_BASE, LLM_API_KEY, LLM_MODEL_NAME, log
from schemas import QAResponse, SourceHit, ToolCall
from retrieval import bm25_search, dense_search, embed_query, bge_rerank
from tools import extract_tables_from_pdf, ocr_fallback


def call_llm(system_prompt: str, user_prompt: str) -> str:
    if not (LLM_API_BASE and LLM_MODEL_NAME):
        return "llm backend not configured"
    url = LLM_API_BASE.rstrip("/") + "/v1/chat/completions"
    headers = {
        "Content-Type": "application/json",
    }
    if LLM_API_KEY:
        headers["Authorization"] = f"Bearer {LLM_API_KEY}"
    body = {
        "model": LLM_MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
    }
    r = requests.post(url, headers=headers, json=body, timeout=40)
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"]


def build_system_prompt() -> str:
    return (
        "you are a strict json agent for document qa. "
        "you only answer using provided context chunks and tool outputs. "
        "always answer as compact json matching schema."
    )


def answer_with_agent(query: str) -> QAResponse:
    tool_calls: List[ToolCall] = []

    q_vec = embed_query(query)

    bm25_hits = bm25_search(query, k=8)
    dense_hits = dense_search(q_vec, k=8)

    merged = bm25_hits + dense_hits
    reranked = bge_rerank(query, merged, top_k=8)

    # tool use heuristics: if query mentions "table" or "sum" etc
    table_context = ""
    if any(x in query.lower() for x in ["table", "summary", "total", "amount"]):
        # here we would fetch raw pdf bytes from storage, for now placeholder
        # tool_calls shows you tried
        tc = ToolCall(name="extract_tables_from_pdf", args={"source": "not-wired"})
        tool_calls.append(tc)
        # no actual tables wired without storage hook

    # build context
    context_texts = []
    sources = []
    for h in reranked:
        context_texts.append(h["text"])
        sources.append(
            SourceHit(
                doc_id=str(h["doc_id"]),
                score=h.get("rerank_score") or h.get("score", 0.0),
                uri=h.get("uri"),
                page=h.get("page"),
                snippet=h["text"][:280],
            )
        )

    context_block = "\n\n".join(context_texts)

    sys_prompt = build_system_prompt()

    user_prompt = (
        f"query: {query}\n"
        f"context:\n{context_block}\n"
        "respond with json: "
        '{"
answer": "...",
"sources": [{"doc_id": "...","score": 0.0,"uri": null,"page": null,"snippet": "..."}],
"tool_calls": []}'
    )

    raw = call_llm(sys_prompt, user_prompt)

    # try to parse, if fails, wrap
    import json
    try:
        data = json.loads(raw)
    except Exception:
        log("llm returned non json, wrapping")
        data = {
            "answer": str(raw),
            "sources": [s.dict() for s in sources[:3]],
            "tool_calls": [t.dict() for t in tool_calls],
        }

    # pydantic validation
    resp = QAResponse(
        answer=data.get("answer", ""),
        sources=[SourceHit(**s) for s in data.get("sources", [])] or sources[:3],
        tool_calls=[ToolCall(**t) for t in data.get("tool_calls", [])] or tool_calls,
        reasoning=data.get("reasoning"),
    )
    return resp
