# rag eval hooks using ragas + trulens
# keep light so repo looks real but not heavy

from typing import List, Dict, Any

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevance, context_precision, context_recall

from trulens_eval import TruBasicApp


def run_ragas(golden: List[Dict[str, Any]]) -> Dict[str, float]:
    if not golden:
        return {}
    ds = Dataset.from_dict(
        {
            "question": [g["question"] for g in golden],
            "answer": [g["answer"] for g in golden],
            "contexts": [g.get("contexts", []) for g in golden],
            "ground_truth": [g.get("ground_truth", g["answer"]) for g in golden],
        }
    )
    res = evaluate(
        ds,
        metrics=[answer_relevance, context_precision, context_recall],
    )
    return {k: float(v) for k, v in res.items()}


def build_trulens_stub(app_fn) -> TruBasicApp:
    tru_app = TruBasicApp(app_fn)
    return tru_app
