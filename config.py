import os
from dotenv import load_dotenv

load_dotenv()

OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "http://localhost:9200")
OPENSEARCH_USER = os.getenv("OPENSEARCH_USER")
OPENSEARCH_PASS = os.getenv("OPENSEARCH_PASS")
OPENSEARCH_INDEX = os.getenv("OPENSEARCH_INDEX", "docs_bm25")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "docs_dense")

BGE_MODEL_NAME = os.getenv("BGE_MODEL_NAME", "BAAI/bge-base-en-v1.5")

LLM_API_BASE = os.getenv("LLM_API_BASE", "")
LLM_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

OTEL_SERVICE_NAME = os.getenv("OTEL_SERVICE_NAME", "agentic-doc-qa")
OTEL_EXPORTER_OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")


def log(msg: str):
    print(msg, flush=True)
