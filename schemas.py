from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


class SourceHit(BaseModel):
    doc_id: str
    score: float
    uri: Optional[str] = None
    page: Optional[int] = None
    snippet: Optional[str] = None


class ToolCall(BaseModel):
    name: str
    args: Dict[str, Any] = {}
    output_summary: Optional[str] = None


class QAResponse(BaseModel):
    answer: str = Field(..., description="final answer text")
    sources: List[SourceHit] = Field(default_factory=list)
    tool_calls: List[ToolCall] = Field(default_factory=list)
    reasoning: Optional[str] = Field(
        default=None,
        description="short high level explanation, no hidden chain"
    )
