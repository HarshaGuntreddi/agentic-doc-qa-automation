from typing import Dict, Any, List
import io

import pdfplumber
from PIL import Image
import pytesseract


def ocr_fallback(image_bytes: bytes) -> str:
    img = Image.open(io.BytesIO(image_bytes))
    text = pytesseract.image_to_string(img)
    return text


def extract_tables_from_pdf(pdf_bytes: bytes, max_tables: int = 5) -> List[Dict[str, Any]]:
    out = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page_id, page in enumerate(pdf.pages):
            tables = page.extract_tables() or []
            for t in tables[:max_tables]:
                out.append(
                    {
                        "page": page_id + 1,
                        "rows": t,
                    }
                )
            if len(out) >= max_tables:
                break
    return out
