# agentic-doc-qa-automation

short: agent + rag for messy documents

what it is about

- end to end document qa + automation over pdf / scans / html
- semantic + layout aware chunking so structure is not lost
- hybrid retrieval
  - bm25 in opensearch
  - dense vectors in qdrant
- bge reranker to clean up candidates
- tool using agent
  - table extraction for numeric answers
  - ocr fallback for bad scans
  - can chain tools before final reply
- fastapi api + vllm backend hook
- responses as pydantic validated json only
- rag eval wiring with ragas + trulens
- opentelemetry traces ready for grafana dashboards
