# semantic + layout chunking sketch
# simple pdfplumber based blocks, can extend

from typing import List, Dict, Any
import pdfplumber


def chunk_pdf(path: str, max_chars: int = 900) -> List[Dict[str, Any]]:
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page_id, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if not text.strip():
                continue
            lines = [l.strip() for l in text.split("\n") if l.strip()]
            buf = ""
            for line in lines:
                if len(buf) + len(line) + 1 > max_chars:
                    if buf:
                        chunks.append(
                            {
                                "text": buf.strip(),
                                "page": page_id + 1,
                            }
                        )
                    buf = line + " "
                else:
                    buf += line + " "
            if buf.strip():
                chunks.append(
                    {
                        "text": buf.strip(),
                        "page": page_id + 1,
                    }
                )
    return chunks
