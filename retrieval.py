from typing import List, Dict, Any, Optional

from opensearchpy import OpenSearch
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

from config import (
    OPENSEARCH_HOST,
    OPENSEARCH_USER,
    OPENSEARCH_PASS,
    OPENSEARCH_INDEX,
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION,
    BGE_MODEL_NAME,
    log,
)


_os_client: Optional[OpenSearch] = None
_qdrant: Optional[QdrantClient] = None
_rerank_model: Optional[SentenceTransformer] = None


def get_os() -> OpenSearch:
    global _os_client
    if _os_client is None:
        auth = (OPENSEARCH_USER, OPENSEARCH_PASS) if OPENSEARCH_USER else None
        _os_client = OpenSearch(
            hosts=[OPENSEARCH_HOST],
            http_auth=auth,
            timeout=20,
            use_ssl=OPENSEARCH_HOST.startswith("https"),
            verify_certs=False,
        )
        log("opensearch client ready")
    return _os_client


def get_qdrant() -> QdrantClient:
    global _qdrant
    if _qdrant is None:
        _qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        log("qdrant client ready")
    return _qdrant


def get_reranker() -> SentenceTransformer:
    global _rerank_model
    if _rerank_model is None:
        log(f"loading reranker: {BGE_MODEL_NAME}")
        _rerank_model = SentenceTransformer(BGE_MODEL_NAME)
        _rerank_model.eval()
    return _rerank_model


def bm25_search(query: str, k: int = 8) -> List[Dict[str, Any]]:
    os_client = get_os()
    body = {
        "size": k,
        "query": {
            "match": {
                "content": {
                    "query": query,
                }
            }
        },
    }
    res = os_client.search(index=OPENSEARCH_INDEX, body=body)
    hits = []
    for h in res.get("hits", {}).get("hits", []):
        src = h.get("_source", {})
        hits.append(
            {
                "doc_id": h.get("_id"),
                "score": float(h.get("_score", 0.0)),
                "text": src.get("content", ""),
                "page": src.get("page"),
                "uri": src.get("uri"),
            }
        )
    return hits


def dense_search(query_vec: List[float], k: int = 8) -> List[Dict[str, Any]]:
    client = get_qdrant()
    res = client.search(
        collection_name=QDRANT_COLLECTION,
        query_vector=query_vec,
        limit=k,
        with_payload=True,
    )
    out = []
    for r in res:
        p = r.payload or {}
        out.append(
            {
                "doc_id": p.get("doc_id") or r.id,
                "score": float(r.score),
                "text": p.get("text", ""),
                "page": p.get("page"),
                "uri": p.get("uri"),
            }
        )
    return out


def embed_query(query: str) -> List[float]:
    model = get_reranker()
    v = model.encode([query], normalize_embeddings=True)[0]
    return v.tolist()


def bge_rerank(query: str, candidates: List[Dict[str, Any]], top_k: int = 8) -> List[Dict[str, Any]]:
    if not candidates:
        return []
    model = get_reranker()
    texts = [c["text"] for c in candidates]
    scores = model.encode(
        [query] + texts,
        convert_to_tensor=True,
    )
    # quick cosine vs query embedding
    q_vec = scores[0]
    import torch
    sims = torch.nn.functional.cosine_similarity(q_vec.unsqueeze(0), scores[1:], dim=1)
    scored = []
    for c, s in zip(candidates, sims):
        c2 = dict(c)
        c2["rerank_score"] = float(s)
        scored.append(c2)
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]
